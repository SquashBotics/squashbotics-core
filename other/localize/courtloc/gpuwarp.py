"""The crops' warps on the network's device (env LIVE_GPU_WARP=1): the same sampling as
Warper.warp_box (cv2.remap), done for all of a network call's crops at once.

Per crop and source frame, the CPU still projects the coarse grid (BOX_GRID px: a few hundred
points); the device upsamples it to every pixel and reads the source there. Only the source's
region the crop reads from is uploaded (a moving robot's frames move a few px between them).
The per-pixel work, 2-3 ms per frame pair on a Mac's CPU and 3-4x that on a Jetson's, becomes a
handful of device calls per network call, whatever the number of crops.

Matches cv2.remap to within a grey level (cv2 rounds the sample position to 1/32 px); the
valid masks match except where a crop reaches the edge of the lens's trusted field of view.
"""
import numpy as np
import torch
import torch.nn.functional as F


class WarpBatch:
    """Collects one network call's crops (all h x w), then builds them on the device.

    add_warp: a source frame sampled at a coarse grid of positions (as Warper.box_coarse);
    add_direct: a crop already as it is (camera still, the current frame, a CPU background)."""

    def __init__(self, h, w):
        self.h, self.w = h, w
        self.warps = []          # (src image, src mask or None, coarse uv (gh, gw, 2), fx (w,), fy (h,))
        self.direct = []         # (crop (h, w) uint8, mask (h, w) bool)

    def add_warp(self, img, mask, coarse, fx, fy):
        self.warps.append((img, mask, coarse, fx, fy))
        return ("w", len(self.warps) - 1)

    def add_direct(self, crop, mask=None):
        self.direct.append((crop, np.ones(crop.shape, bool) if mask is None else mask))
        return ("d", len(self.direct) - 1)

    def build(self, dev, jobs):
        """jobs: per crop ((4 refs: k-2, k, k+2, background), (refs whose masks to AND), the
        same number for every crop).
        Returns ((B, 4, h, w) uint8, (B, h, w) bool) on dev."""
        h, w = self.h, self.w
        nw = len(self.warps)
        if nw:
            img, msk = self._sample(dev)
        else:
            img = torch.zeros((0, h, w), dtype=torch.uint8, device=dev)
            msk = torch.zeros((0, h, w), dtype=torch.bool, device=dev)
        if self.direct:
            d_img = torch.from_numpy(np.stack([c for c, _ in self.direct])).to(dev)
            d_msk = torch.from_numpy(np.stack([m for _, m in self.direct])).to(dev)
            img, msk = torch.cat([img, d_img]), torch.cat([msk, d_msk])
        at = lambda r: r[1] if r[0] == "w" else nw + r[1]
        idx = torch.tensor([at(r) for refs, _ in jobs for r in refs], device=dev)
        x = img[idx].view(len(jobs), 4, h, w)
        mt = torch.tensor([[at(r) for r in ms] for _, ms in jobs], device=dev)
        m = msk[mt[:, 0]]
        for j in range(1, mt.shape[1]):
            m = m & msk[mt[:, j]]
        return x, m

    def images(self, dev, refs):
        """The crops refs name, as built: ((N, h, w) uint8, (N, h, w) bool) on dev."""
        nw = len(self.warps)
        parts_i, parts_m = [], []
        if nw:
            img, msk = self._sample(dev)
            parts_i.append(img), parts_m.append(msk)
        if self.direct:
            parts_i.append(torch.from_numpy(np.stack([c for c, _ in self.direct])).to(dev))
            parts_m.append(torch.from_numpy(np.stack([m for _, m in self.direct])).to(dev))
        img, msk = torch.cat(parts_i), torch.cat(parts_m)
        idx = torch.tensor([r[1] if r[0] == "w" else nw + r[1] for r in refs], device=dev)
        return img[idx], msk[idx]

    def _sample(self, dev):
        h, w = self.h, self.w
        n = len(self.warps)
        # Each source's region the crop reads: the coarse positions bound the fine ones (bilinear
        # interpolation stays between them), plus a pixel for the sampling's own neighbours.
        boxes = []
        for img, _, coarse, _, _ in self.warps:
            H, W = img.shape[:2]
            ok = coarse[..., 0] > -1e3
            if ok.any():
                u, v = coarse[..., 0][ok], coarse[..., 1][ok]
                x0 = int(np.clip(np.floor(u.min()) - 1, 0, W))
                x1 = int(np.clip(np.ceil(u.max()) + 2, x0, W))
                y0 = int(np.clip(np.floor(v.min()) - 1, 0, H))
                y1 = int(np.clip(np.ceil(v.max()) + 2, y0, H))
            else:
                x0 = x1 = y0 = y1 = 0
            boxes.append((x0, y0, x1, y1))
        sw = max(16, -(-max(b[2] - b[0] for b in boxes) // 16) * 16)
        sh = max(16, -(-max(b[3] - b[1] for b in boxes) // 16) * 16)
        gh = max(c.shape[0] for _, _, c, _, _ in self.warps)
        gw = max(c.shape[1] for _, _, c, _, _ in self.warps)
        buf = np.zeros((n, 2, sh, sw), np.uint8)            # (outside the frame: black, invalid)
        grid = np.empty((n, 2, gh, gw), np.float32)
        fxs = np.empty((n, w), np.float32)
        fys = np.empty((n, h), np.float32)
        for i, ((img, mask, coarse, fx, fy), (x0, y0, x1, y1)) in enumerate(zip(self.warps, boxes)):
            buf[i, 0, :y1 - y0, :x1 - x0] = img[y0:y1, x0:x1]
            buf[i, 1, :y1 - y0, :x1 - x0] = 1 if mask is None else mask[y0:y1, x0:x1]
            # Positions in the region, normalised (align_corners: -1, 1 = the first, last pixel
            # centres, as cv2's pixel coordinates); affine, so the same before or after upsampling.
            g = np.stack([(coarse[..., 0] - x0) * (2 / (sw - 1)) - 1,
                          (coarse[..., 1] - y0) * (2 / (sh - 1)) - 1])
            # cv2 upsamples the grid with BORDER_REPLICATE: pad by repeating the last row/column.
            grid[i] = np.pad(g, ((0, 0), (0, gh - g.shape[1]), (0, gw - g.shape[2])), mode="edge")
            fxs[i] = fx * (2 / (gw - 1)) - 1
            fys[i] = fy * (2 / (gh - 1)) - 1
        src = torch.from_numpy(buf).to(dev)
        coarse_t = torch.from_numpy(grid).to(dev)
        fx_t = torch.from_numpy(fxs).to(dev)
        fy_t = torch.from_numpy(fys).to(dev)
        at = torch.stack([fx_t[:, None, :].expand(n, h, w), fy_t[:, :, None].expand(n, h, w)], -1)
        fine = F.grid_sample(coarse_t, at, mode="bilinear", padding_mode="border", align_corners=True)
        fine = fine.permute(0, 2, 3, 1).contiguous()
        img = F.grid_sample(src[:, :1].float(), fine, mode="bilinear", padding_mode="zeros",
                            align_corners=True)
        msk = F.grid_sample(src[:, 1:].float(), fine, mode="nearest", padding_mode="zeros",
                            align_corners=True)
        return img[:, 0].round().clamp_(0, 255).to(torch.uint8), msk[:, 0] > 0.5


def valid_median(x, ok):
    """Per-pixel median of x (n, h, w) uint8 over the n where ok (n, h, w) bool, on x's device:
    as live._valid_median (an even count: the middle two's mean, rounded down; none: 0)."""
    xf = x.float().masked_fill(~ok, float("inf")).sort(0).values
    n = ok.sum(0, keepdim=True)
    lo = xf.gather(0, ((n - 1) // 2).clamp(min=0))
    hi = xf.gather(0, (n // 2).clamp(max=x.shape[0] - 1))
    out = torch.where(n > 0, torch.floor((lo + hi) / 2), torch.zeros_like(lo))
    return out[0].to(torch.uint8)

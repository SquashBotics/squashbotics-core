"""Ball heatmap network: a small U-Net over the 6-channel frame stack, predicting a per-pixel
logit that the ball's centre is there (in the middle frame)."""
import torch
from torch import nn

IN_CH = 6


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class BallUNet(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        w = [width, 2 * width, 4 * width, 8 * width]
        self.width = width
        self.e1, self.e2 = _block(IN_CH, w[0]), _block(w[0], w[1])
        self.e3, self.e4 = _block(w[1], w[2]), _block(w[2], w[3])
        self.d3, self.d2, self.d1 = _block(w[3] + w[2], w[2]), _block(w[2] + w[1], w[1]), _block(w[1] + w[0], w[0])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.head = nn.Conv2d(w[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)     # start by predicting "no ball" everywhere

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y = self.d3(torch.cat([self.up(x4), x3], 1))
        y = self.d2(torch.cat([self.up(y), x2], 1))
        y = self.d1(torch.cat([self.up(y), x1], 1))
        return self.head(y)                          # (N, 1, H, W); H and W divisible by 8


def fuse_for_inference(model):
    """An eval-mode copy with each BatchNorm folded into the conv before it (the same output,
    two fewer layers per block: fewer kernels per call, which is most of a small crop's cost on
    a GPU)."""
    import copy
    m = copy.deepcopy(model).eval()
    for name in ("e1", "e2", "e3", "e4", "d3", "d2", "d1"):
        seq = getattr(m, name)
        layers, i = [], 0
        while i < len(seq):
            l = seq[i]
            if isinstance(l, nn.Conv2d) and i + 1 < len(seq) and isinstance(seq[i + 1], nn.BatchNorm2d):
                bn = seq[i + 1]
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv = nn.Conv2d(l.in_channels, l.out_channels, l.kernel_size, padding=l.padding, bias=True)
                with torch.no_grad():
                    conv.weight.copy_(l.weight * scale[:, None, None, None])
                    base = l.bias if l.bias is not None else torch.zeros_like(bn.running_mean)
                    conv.bias.copy_((base - bn.running_mean) * scale + bn.bias)
                layers.append(conv)
                i += 2
            else:
                layers.append(l)
                i += 1
        setattr(m, name, nn.Sequential(*layers))
    return m


def focal_loss(logits, target, pos, mask, alpha=2.0, beta=4.0):
    """CenterNet focal loss: `pos` marks the one centre pixel per ball; other pixels are
    negatives down-weighted by (1 - target)^beta near the ball. Normalised by #balls."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos_l = -((1 - p) ** alpha) * torch.log(p) * pos
    neg_l = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos) * mask
    return (pos_l.sum() + neg_l.sum()) / pos.sum().clamp(min=1.0)

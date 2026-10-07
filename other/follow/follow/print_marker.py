"""A printable target: the ArUco marker (DICT_4X4_50, id 0) as a vector PDF on US Letter.

The cells are drawn as exact black squares (not a scaled image), so the print is sharp and the
marker comes out at exactly `side_in` inches when printed at 100% / actual size. The default,
6.5 in, is the largest that leaves a 1 in white margin all round on Letter: the detector needs
white around the marker's black border to find it.

    uv run python -m follow.print_marker            # -> follow_target_4x4_50_id0_letter.pdf
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from .marker import DICT, MARKER_ID

PAGE_W, PAGE_H = 612, 792          # US Letter, points (1/72 in)


def cells(marker_id=MARKER_ID):
    """(6, 6) array, 0 = black, 1 = white: the black border plus the 4x4 code."""
    px = 10
    img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), marker_id, 6 * px)
    return (img[px // 2::px, px // 2::px] > 127).astype(np.uint8)


def _text(x, y, size, s):
    s = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /F1 {size} Tf {x:.1f} {y:.1f} Td ({s}) Tj ET"


def letter_pdf(path, side_in=6.5, marker_id=MARKER_ID):
    side = side_in * 72
    cs = side / 6
    x0, top = (PAGE_W - side) / 2, PAGE_H - 72                 # 1 in from the top
    m = cells(marker_id)
    ops = ["0 g"]
    for r in range(6):
        for c in range(6):
            if m[r, c] == 0:
                e = 0.3                    # overlap neighbours slightly: no hairline seams in print
                ops.append(f"{x0 + c * cs - e:.3f} {top - (r + 1) * cs - e:.3f} {cs + 2 * e:.3f} {cs + 2 * e:.3f} re f")
    y = top - side - 40
    for size, line in ((14, f"SRB follow target: ArUco DICT_4X4_50, id {marker_id}"),
                       (11, f"Print at 100% / Actual size (no fit-to-page). The black square must measure "
                            f"{side_in:g} in ({side_in * 25.4:.0f} mm)."),
                       (11, "Keep the white border around it. Mount it flat, e.g. on cardboard; avoid glossy paper.")):
        ops.append(_text(72, y, size, line))
        y -= size + 8
    content = "\n".join(ops).encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    Path(path).write_bytes(bytes(out))
    return path


if __name__ == "__main__":
    print(letter_pdf(sys.argv[1] if len(sys.argv) > 1 else "follow_target_4x4_50_id0_letter.pdf"))

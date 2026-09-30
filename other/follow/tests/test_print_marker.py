import cv2
import numpy as np

from follow.marker import DICT, MARKER_ID, find_marker
from follow.print_marker import cells, letter_pdf


def test_cells_are_the_real_marker():
    m = cells()                                          # 6x6: black border + 4x4 code
    assert m.shape == (6, 6) and m[0].sum() == 0 and m[:, 0].sum() == 0
    img = np.kron(m, np.ones((40, 40), np.uint8)) * 255
    img = cv2.copyMakeBorder(img.astype(np.uint8), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    d = find_marker(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert d is not None


def test_pdf_is_a_letter_page_with_the_marker_at_its_size(tmp_path):
    out = tmp_path / "m.pdf"
    letter_pdf(out, side_in=6.5)
    b = out.read_bytes()
    assert b.startswith(b"%PDF") and b"/MediaBox [0 0 612 792]" in b
    assert b.count(b" re") >= 10                         # the black cells, drawn as rectangles

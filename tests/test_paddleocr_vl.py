"""PaddleOCR-VL: the NaViT vision tower's preprocessing (checked without a model) and the
model end to end (BLLM_TEST_POCR_DIR, a model directory; skips otherwise).

The tower keeps each image's aspect ratio, as HF's PaddleOCRVLImageProcessor does:
smart_resize to multiples of 28 within [min_pixels, max_pixels], then Pillow's 8-bit
bicubic. Both are re-implemented in C++ and held to the reference here — smart_resize to
the formula, the resize to PIL bit for bit (PIL runs in a subprocess, as cv2 does in
test_vision_preprocess.py).
"""

import gc
import math
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
bllm = pytest.importorskip("bllm", reason="bllm module not built/on PYTHONPATH")

if not bllm._HAVE_NATIVE:
    pytest.skip("native module not built", allow_module_level=True)

from bllm import _bllm_native as nat  # noqa: E402

POCR_DIR = os.environ.get("BLLM_TEST_POCR_DIR")


def smart_resize_ref(height, width, min_pixels=112896, max_pixels=1003520, factor=28):
    """HF's smart_resize (image_processing_paddleocr_vl.py), as written there."""
    if height < factor:
        width = round((width * factor) / height)
        height = factor
    if width < factor:
        height = round((height * factor) / width)
        width = factor
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


@pytest.mark.parametrize("h,w", [(19, 600), (30, 600), (42, 1260), (70, 70), (1148, 840),
                                 (2339, 1653), (4000, 300), (300, 4000), (14, 2700), (98, 266),
                                 (406, 1316)])
def test_smart_resize_matches_hf(h, w):
    assert tuple(nat.smart_resize(h, w)) == smart_resize_ref(h, w)


_PIL = """
import sys, numpy as np
from PIL import Image
src, dst, w, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
np.save(dst, np.asarray(Image.fromarray(np.load(src)).resize((w, h), Image.Resampling.BICUBIC)))
"""


@pytest.fixture(scope="module")
def pil_resize(tmp_path_factory):
    d = tmp_path_factory.mktemp("pil")
    if subprocess.run([sys.executable, "-c", "import PIL"], capture_output=True).returncode:
        pytest.skip("Pillow not importable")

    def run(img, w, h):
        src, dst = d / "src.npy", d / "dst.npy"
        np.save(src, img)
        subprocess.run([sys.executable, "-c", _PIL, str(src), str(dst), str(w), str(h)],
                       check=True, capture_output=True)
        return np.load(dst)
    return run


@pytest.mark.parametrize("src,dst", [((30, 600), (84, 1512)), ((1148, 840), (1148, 840)),
                                     ((2339, 1653), (1176, 840)), ((19, 600), (56, 1792)),
                                     ((97, 131), (336, 448)), ((5, 3), (28, 28))])
def test_resize_matches_pil_bicubic(pil_resize, src, dst):
    rng = np.random.default_rng(src[0] * 7919 + src[1])
    img = rng.integers(0, 256, size=(*src, 3), dtype=np.uint8)
    img[: src[0] // 2] = np.where(img[: src[0] // 2] > 127, 255, 0)   # text-like hard edges
    ref = pil_resize(img, dst[1], dst[0])
    ours = nat.resize_bicubic_pil(img, dst[1], dst[0])
    assert ours.shape == ref.shape
    diff = np.abs(ours.astype(int) - ref.astype(int))
    assert diff.max() == 0, f"{int((diff > 0).sum())} values differ, max {diff.max()}"


@pytest.fixture(scope="module")
def pocr():
    if not POCR_DIR:
        pytest.skip("set BLLM_TEST_POCR_DIR")
    session = bllm.load(POCR_DIR)
    session.set_sampling(temp=0.0)
    yield session
    del session
    gc.collect()


def _text_image(lines, scale=2):
    """A white page with black block glyphs: no font needed, still real document geometry."""
    h, w = 20 * len(lines) * scale, max(len(s) for s in lines) * 12 * scale + 16
    img = np.full((h, w, 3), 255, np.uint8)
    for r, s in enumerate(lines):
        for c, ch in enumerate(s):
            if ch != " ":
                y, x = (20 * r + 4) * scale, (12 * c + 2) * scale + 8
                img[y:y + 12 * scale, x:x + 8 * scale] = 0
    return img


def test_grid_keeps_the_aspect_ratio(pocr):
    img = _text_image(["xxxx xxxxxx xxx xxxxxxx xx xxxxx"])
    rows = pocr.encode_image(img)
    gh, gw = pocr.last_image_grid
    h, w = smart_resize_ref(img.shape[0], img.shape[1])
    assert (gh, gw) == (h // 28, w // 28)
    assert rows.shape == (gh * gw, 1024)
    assert gw > 4 * gh                              # a text line stays a line
    assert pocr.last_image_bucket >= gh * gw * 4


def test_reads_a_text_line(pocr, tmp_path):
    """End to end on a real crop when one is given (BLLM_TEST_POCR_IMAGE + its text)."""
    image = os.environ.get("BLLM_TEST_POCR_IMAGE")
    want = os.environ.get("BLLM_TEST_POCR_TEXT")
    if not (image and want):
        pytest.skip("set BLLM_TEST_POCR_IMAGE and BLLM_TEST_POCR_TEXT")
    pocr.reset()
    got = pocr.chat("OCR:", images=[image], max_new=256)
    assert want in got
    assert pocr.last_ttft_ms > 0 and pocr.last_ntok > 0

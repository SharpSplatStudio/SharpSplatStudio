"""Synthetic unit test for engine._develop_raw (large preview, curve-matched develop, no preview).

    .venv\\Scripts\\python.exe tools\\test_raw.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rawpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import engine  # noqa: E402


class FakeRaw:
    """Mimics the rawpy subset used by _develop_raw: a linear scene and a curved camera preview."""

    def __init__(self, preview_side: int | None):
        height, width = 1800, 2400
        y, x = np.mgrid[0:height, 0:width] / np.array([height, width])[:, None, None]
        self.lin = (np.stack([x, y, (x + y) / 2], -1) * 40000).astype(np.uint16)
        self.sizes = SimpleNamespace(width=width, height=height, flip=0)
        self.preview_side = preview_side

    def camera_curve(self, step: int) -> np.ndarray:  # per-channel gamma curve
        a = self.lin[::step, ::step] / 65535
        return np.rint(255 * a ** np.array([0.5, 0.4, 0.6])).astype(np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def extract_thumb(self):
        if self.preview_side is None:
            raise rawpy.LibRawNoThumbnailError()
        data = self.camera_curve(self.sizes.height // self.preview_side)
        return SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=data)

    def postprocess(self, gamma=None, user_flip=None, **_):
        assert user_flip == 0  # rotated afterwards, same as the preview
        self.sizes.flip = 0  # matches LibRaw: open_rgb must read flip before postprocess
        return self.lin if gamma == (1, 1) else (self.lin >> 8).astype(np.uint8)


large = FakeRaw(1800)
assert engine._develop_raw(large).size == (2400, 1800)  # full-size preview kept as-is

small = FakeRaw(300)
im = np.asarray(engine._develop_raw(small), np.float32)
assert im.shape == (1800, 2400, 3)
err = np.abs(im - small.camera_curve(1)).mean()
assert err < 2, err  # full resolution matched to preview tone curve

assert engine._develop_raw(FakeRaw(None)).size == (2400, 1800)  # no preview: LibRaw fallback

portrait = FakeRaw(300)
portrait.sizes.flip = 6
rawpy.imread = lambda _path: portrait
assert engine.open_rgb(Path("x.cr2")).size == (1800, 2400)  # portrait rotation preserved
print(f"TEST_RAW OK (curve-matched develop mean error: {err:.2f} / 255)")

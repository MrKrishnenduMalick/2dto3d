import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from smartdepth3d.config import SmartDepthConfig  # noqa: E402


def _tex(rng, h, w, sigma=1.5):
    t = cv2.GaussianBlur((rng.rand(h, w, 3) * 255).astype(np.float32), (0, 0), sigma)
    return np.clip((t - t.min()) / (t.max() - t.min()) * 255, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def scene():
    """Textured background with a textured near square: (frame, depth, square_texture, (y0,x0), size)."""
    rng = np.random.RandomState(1)
    h, w, n = 360, 640, 120
    frame = _tex(rng, h, w, 2.0)
    tex = _tex(rng, n, n)
    y0, x0 = 120, 260
    frame[y0:y0 + n, x0:x0 + n] = tex
    depth = np.full((h, w), 0.1, np.float32)
    depth[y0:y0 + n, x0:x0 + n] = 0.95
    return frame, depth, tex, (y0, x0), n


@pytest.fixture()
def cfg():
    c = SmartDepthConfig()
    c.disparity.reference_width = 0          # absolute px so numbers are easy to reason about
    return c


@pytest.fixture(scope="session")
def two_scene_video(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("v") / "two.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 12, (320, 180))
    for i in range(48):
        base = np.full((180, 320, 3), 25 if i < 24 else 230, np.uint8)       # hard luminance cut at frame 24
        cv2.circle(base, (80 + i * 3, 90), 35, (255, 255, 255) if i < 24 else (20, 20, 20), -1)
        cv2.putText(base, str(i), (10, 30), 0, 1, (128, 128, 128), 2)
        w.write(base)
    w.release()
    return p

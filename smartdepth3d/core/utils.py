import logging
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def media_kind(path: str) -> str:
    ext = Path(path).suffix.lower()
    return "image" if ext in IMAGE_EXTS else "video" if ext in VIDEO_EXTS else "unknown"


def get_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def resize_keep_aspect(frame: np.ndarray, max_dim: int) -> Tuple[np.ndarray, float]:
    """Optionally downscale while preserving aspect ratio.

    A non-positive max_dim disables resizing and preserves native dimensions.
    This is the default for research-quality video exports.
    """
    h, w = frame.shape[:2]
    if max_dim is None or int(max_dim) <= 0:
        return frame, 1.0
    scale = min(int(max_dim) / max(h, w), 1.0)
    if scale < 1.0:
        frame = cv2.resize(
            frame,
            (max(2, int(w * scale)), max(2, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return frame, scale


def normalize01(d: np.ndarray) -> np.ndarray:
    d = d.astype(np.float32)
    mn, mx = float(d.min()), float(d.max())
    if mx - mn < 1e-6:
        return np.zeros_like(d)
    return (d - mn) / (mx - mn)


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def read_image(path: str) -> np.ndarray:
    """BGR uint8; handles WebP/PNG-alpha via cv2 (falls back to PIL)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def ensure_readable_video(path: str, workdir: str = "outputs/_tmp") -> str:
    """Return a path OpenCV can open; transcode with ffmpeg if needed (e.g. HEVC .mov)."""
    cap = cv2.VideoCapture(str(path))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if ok:
        return str(path)
    if not have_ffmpeg():
        raise RuntimeError(f"OpenCV cannot decode {path} and ffmpeg is not installed")
    ensure_dir(workdir)
    out = str(Path(workdir) / (Path(path).stem + "_h264.mp4"))
    subprocess.run(["ffmpeg", "-y", "-i", str(path), "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-an", out], capture_output=True)
    if not Path(out).exists() or Path(out).stat().st_size < 1000:
        raise RuntimeError(f"Could not transcode {path}")
    return out


def setup_logging(level: str = "INFO"):
    logging.basicConfig(level=getattr(logging, level), format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

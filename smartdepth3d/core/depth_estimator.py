"""
Monocular depth estimation.
Backends (identical in ZIP A and ZIP B, kept verbatim in behaviour):
  Depth Anything V2 (transformers)  ->  MiDaS DPT-Large (torch.hub)  ->  pseudo (heuristic)
Output convention: float32 [H,W] in [0,1], HIGH = CLOSE (per-frame min-max).

The pseudo backend is NOT a depth estimator - it is a focus/centre/vertical prior
kept as a last-resort fallback and for tests. `is_real_model` tells the UI.
"""
import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class DepthEstimator:
    def __init__(self, model: str = "depth-anything-v2-small", device: str = "cpu",
                 half_precision: bool = True, backend: str = "auto"):
        self.model_name = model
        self.device = device
        self.half = half_precision
        self.model_type: Optional[str] = None
        if model == "pseudo" or backend == "pseudo":
            self.model_type = "pseudo"
        else:
            self._load(backend)

    @property
    def is_real_model(self) -> bool:
        return self.model_type in ("da2", "midas")

    def _load(self, backend):
        if backend in ("auto", "da2") and self._try_da2():
            return
        if backend in ("auto", "midas") and self._try_midas():
            return
        logger.warning("No depth network available - using pseudo-depth (heuristic, quality limited).")
        self.model_type = "pseudo"

    def _try_da2(self):
        try:
            from transformers import pipeline
            n = self.model_name
            size = "Large" if "large" in n else ("Base" if "base" in n else "Small")
            kw = {}
            if self.device == "cuda" and self.half:
                import torch
                kw["torch_dtype"] = torch.float16
            self.pipe = pipeline("depth-estimation", model=f"depth-anything/Depth-Anything-V2-{size}-hf",
                                 device=0 if self.device == "cuda" else -1, **kw)
            self.model_type = "da2"
            logger.info("Depth Anything V2 %s loaded", size)
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("DA2 unavailable: %s", e)
            return False

    def _try_midas(self):
        try:
            import torch
            self.midas = torch.hub.load("intel-isl/MiDaS", "DPT_Large", pretrained=True, trust_repo=True)
            self.midas.eval()
            if self.device != "cpu":
                self.midas = self.midas.to(self.device)
            self.midas_tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).dpt_transform
            self.model_type = "midas"
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning("MiDaS unavailable: %s", e)
            return False

    def estimate(self, bgr: np.ndarray) -> np.ndarray:
        if self.model_type == "da2":
            return self._da2(bgr)
        if self.model_type == "midas":
            return self._midas(bgr)
        return self._pseudo(bgr)

    @staticmethod
    def _mm(d):
        mn, mx = d.min(), d.max()
        return ((d - mn) / (mx - mn + 1e-8)).astype(np.float32)

    def _da2(self, bgr):
        from PIL import Image
        res = self.pipe(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        d = np.array(res["depth"], dtype=np.float32)
        h, w = bgr.shape[:2]
        if d.shape != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        return self._mm(d)

    def _midas(self, bgr):
        import torch
        t = self.midas_tf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.device != "cpu":
            t = t.to(self.device)
        with torch.no_grad():
            p = self.midas(t)
            p = torch.nn.functional.interpolate(p.unsqueeze(1), size=bgr.shape[:2], mode="bicubic",
                                                align_corners=False).squeeze()
        return self._mm(p.cpu().numpy().astype(np.float32))

    @staticmethod
    def _pseudo(bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        focus = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (51, 51), 0)
        yy, xx = np.mgrid[0:h, 0:w]
        center = (1 - np.sqrt(((xx - w // 2) / w) ** 2 + ((yy - h // 2) / h) ** 2)).astype(np.float32)
        vert = (np.linspace(1, 0, h).reshape(-1, 1) * np.ones((1, w))).astype(np.float32)
        d = 0.5 * focus + 0.3 * center + 0.2 * vert
        return DepthEstimator._mm(d)

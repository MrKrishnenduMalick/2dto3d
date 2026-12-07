"""
Depth refinement chain (unified ZIP A + ZIP B).

 raw -> [bilateral] -> [guided filter] -> [unsharp] -> [Gaussian cascade]   = "refined"
     -> min-max renormalise -> gamma                                        = "normalized"
     -> foreground boost                                                    = "foreground"
     -> temporal EMA (+clip)                                                = "final"

ZIP A mode  : bilateral(25,200,200) + Gaussians 101/61/31 + gamma 1.3 + fg 1.1   (default)
ZIP B mode  : bilateral(5,50,50) + guided + unsharp 0.8 + Gaussian 21            (preset)
ZIP B's Gaussian kernel settings were stored but never applied (dead sliders);
here every kernel in `gaussian_kernels` is applied.
"""
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from ..config import RefineCfg


def ema_update(prev, cur, alpha):
    """Temporal EMA step  y_t = alpha*y_(t-1) + (1-alpha)*x_t  (single definition; also used by the Research graph)."""
    return alpha * prev + (1.0 - alpha) * cur


class DepthRefiner:
    def __init__(self, cfg: RefineCfg):
        self.cfg = cfg
        self._prev: Optional[np.ndarray] = None
        self.last_input: Optional[np.ndarray] = None   # EMA input of the last frame (for the temporal graph)

    def reset(self):
        self._prev = None

    def process(self, depth: np.ndarray, return_stages: bool = False):
        c = self.cfg
        d = np.clip(depth.astype(np.float32), 0, 1)
        stages: Dict[str, np.ndarray] = {}

        if c.enabled:
            if c.bilateral:
                d8 = cv2.bilateralFilter((d * 255).astype(np.uint8), int(c.bilateral_d),
                                         float(c.bilateral_sigma_color), float(c.bilateral_sigma_space))
                d = d8.astype(np.float32) / 255.0
            if c.guided:
                d = self._guided(d, int(c.guided_radius), float(c.guided_eps))
            if c.sharpen_amount > 0:
                blur = cv2.GaussianBlur(d, (0, 0), float(c.sharpen_sigma))
                d = np.clip(d + c.sharpen_amount * (d - blur), 0, 1)
            for k in c.gaussian_kernels:
                d = cv2.GaussianBlur(d, (int(k), int(k)), 0)
        stages["refined"] = d.copy()

        mn, mx = float(d.min()), float(d.max())
        if mx - mn > 1e-6:
            d = (d - mn) / (mx - mn)
        d = np.power(np.clip(d, 0, 1), float(c.depth_gamma))
        stages["normalized"] = d.copy()

        if c.foreground_boost > 1.0:
            thr = float(np.percentile(d, c.foreground_percentile))
            mask = np.clip((d - thr) / (1.0 - thr + 1e-6), 0, 1).astype(np.float32)
            k = int(c.foreground_mask_blur)
            mask = cv2.GaussianBlur(mask, (k, k), 0)
            d = d + mask * (c.foreground_boost - 1.0) * d
        stages["foreground"] = np.clip(d, 0, 1)
        self.last_input = d.copy()

        if c.temporal_enabled:
            if self._prev is None or self._prev.shape != d.shape:
                self._prev = d.copy()
            else:
                d = ema_update(self._prev, d, c.temporal_alpha)
                self._prev = d.copy()
        d = np.clip(d, 0, 1).astype(np.float32)
        stages["final"] = d
        return (d, stages) if return_stages else d

    @staticmethod
    def _guided(d: np.ndarray, r: int, eps: float) -> np.ndarray:
        """Self-guided filter (He et al.) - smooth inside regions, keep edges."""
        x = d.astype(np.float64)
        k = 2 * r + 1
        mean = cv2.boxFilter(x, -1, (k, k))
        var = cv2.boxFilter(x * x, -1, (k, k)) - mean * mean
        a = var / (var + eps)
        b = mean - a * mean
        return np.clip(cv2.boxFilter(a, -1, (k, k)) * x + cv2.boxFilter(b, -1, (k, k)), 0, 1).astype(np.float32)

    @staticmethod
    def quality_check(depth: np.ndarray) -> dict:
        """smoothness: mean |dd/dx| in [0,1] units (ZIP A; <0.015 = no iso-contour 'wavy lines').
        edge_tightness: mean |Sobel_x| of the depth in 0-255 units.  ZIP B compared a
        [0,1] Sobel against thresholds meant for 0-255 data, so it always said
        'too soft'; the unit is fixed here and no pass/fail threshold is claimed."""
        d = depth.astype(np.float32)
        smooth = float(np.abs(np.diff(d.astype(np.float64), axis=1)).mean())
        edge = float(np.abs(cv2.Sobel(d * 255.0, cv2.CV_32F, 1, 0)).mean())
        status = "clean" if smooth < 0.015 else "slight contours" if smooth < 0.04 else "visible contour risk"
        return {"smoothness": round(smooth, 5), "edge_tightness_255": round(edge, 3), "status": status}

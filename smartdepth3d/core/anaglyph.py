"""Anaglyph compositor (identical in ZIP A / B; Dubois matrices unchanged). Input/Output BGR uint8."""
import cv2
import numpy as np

from ..config import AnaglyphCfg

DUBOIS_L = np.array([[0.4561, 0.4560, 0.1499], [-0.0434, -0.0898, -0.0128], [-0.0048, -0.0980, -0.0139]], np.float32)
DUBOIS_R = np.array([[-0.0551, -0.0551, -0.0117], [0.3745, 0.7346, 0.0100], [-0.0177, 0.0426, 1.2777]], np.float32)


class AnaglyphCreator:
    def __init__(self, cfg: AnaglyphCfg):
        self.cfg = cfg

    def create(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        c = self.cfg
        if c.saturation_boost != 1.0:
            left, right = self._sat(left, c.saturation_boost), self._sat(right, c.saturation_boost)
        fn = {"dubois": self._dubois, "optimized": self._optimized, "gray": self._gray,
              "color": self._color}.get(c.method, self._true)
        out = fn(left, right)
        if c.brightness_boost != 1.0:
            out = np.clip(out.astype(np.float32) * c.brightness_boost, 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def _dubois(l, r):
        h, w = l.shape[:2]
        lr = (l.astype(np.float32) / 255.0)[:, :, ::-1].reshape(-1, 3)
        rr = (r.astype(np.float32) / 255.0)[:, :, ::-1].reshape(-1, 3)
        out = np.clip(lr @ DUBOIS_L.T + rr @ DUBOIS_R.T, 0, 1).reshape(h, w, 3)
        return (out[:, :, ::-1] * 255).astype(np.uint8)

    @staticmethod
    def _optimized(l, r):
        lf, rf = l.astype(np.float32), r.astype(np.float32)
        out = np.zeros_like(lf)
        out[:, :, 2] = 0.299 * lf[:, :, 2] + 0.587 * lf[:, :, 1] + 0.114 * lf[:, :, 0]
        out[:, :, 1], out[:, :, 0] = rf[:, :, 1], rf[:, :, 0]
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _gray(l, r):
        lg, rg = cv2.cvtColor(l, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        out = np.zeros_like(l)
        out[:, :, 2], out[:, :, 1], out[:, :, 0] = lg, rg, rg
        return out

    @staticmethod
    def _color(l, r):
        out = np.zeros_like(l)
        out[:, :, 2], out[:, :, 1], out[:, :, 0] = l[:, :, 2], l[:, :, 1], r[:, :, 0]
        return out

    @staticmethod
    def _true(l, r):
        out = np.zeros_like(l)
        out[:, :, 2], out[:, :, 1], out[:, :, 0] = l[:, :, 2], r[:, :, 1], r[:, :, 0]
        return out

    @staticmethod
    def _sat(img, f):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * f, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

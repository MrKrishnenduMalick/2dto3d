"""
Signed non-linear disparity mapping - THE single implementation.

    d_c   = depth - c
    F(x)  = a * ln(1 + k x) / ln(1 + k)  +  (1 - a) * x^g
    s(d)  = sign(d_c) * (D / 2) * F(|d_c|) / F(m),     m = max(c, 1 - c)

s is the per-eye shift magnitude map (px).  Relative parallax between eyes is 2*s,
whose maximum is D.  With a = 0, g = 0.85 this is exactly the ZIP A mapping; with
a, k, g free it is the ZIP B "log + power" mapping (the two codebases computed it in
three separate places; they are now one function).
"""
import cv2
import numpy as np

from ..config import DisparityCfg


def _F(x, a, k, g):
    x = np.clip(x, 0.0, None)
    f_log = np.log1p(k * x) / (np.log1p(k) + 1e-8)
    f_pwr = np.power(x, g)
    return a * f_log + (1.0 - a) * f_pwr


def effective_D(c: DisparityCfg, width: int = None) -> float:
    """D in pixels of a frame `width` px wide. D is defined at c.reference_width, so a 640-px preview and a
    1280-px render have the same RELATIVE parallax. reference_width = 0 -> absolute px (legacy)."""
    if width is None or not c.reference_width:
        return float(c.max_disparity)
    return float(c.max_disparity) * width / float(c.reference_width)


def transfer_curve(depth, c: DisparityCfg, width: int = None) -> np.ndarray:
    """s(depth) for any depth array in [0,1] - NO spatial smoothing.
    Used by the pipeline AND by every Research graph (width=None -> D as configured)."""
    D = effective_D(c, width)
    d = np.asarray(depth, dtype=np.float32)
    dc = d - c.convergence
    m = max(c.convergence, 1.0 - c.convergence)
    f_max = _F(np.float32(m), c.log_weight, c.log_k, c.exponent)
    s = np.sign(dc) * _F(np.abs(dc), c.log_weight, c.log_k, c.exponent) * ((D / 2.0) / (f_max + 1e-8))
    return s.astype(np.float32)


def disparity_map(depth: np.ndarray, c: DisparityCfg) -> np.ndarray:
    """Per-eye shift map s (px), spatially smoothed by the configured Gaussian."""
    s = transfer_curve(depth, c, width=depth.shape[1])
    k = int(c.smooth_kernel)
    if k > 1:
        s = cv2.GaussianBlur(s, (k, k), 0)
    return s


def eye_shifts(s: np.ndarray, c: DisparityCfg):
    """(left_shift, right_shift). Left = +s(1+b), right = -s(1-b)."""
    b = float(c.eye_balance)
    return s * (1.0 + b), -s * (1.0 - b)

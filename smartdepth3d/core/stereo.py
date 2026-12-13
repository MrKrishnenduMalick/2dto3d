"""
Stereo view synthesis: forward splatting (soft / hard), backward warp (baseline),
hole detection, hole filling, edge crop.

Sign convention (physical, verified in tests/test_parallax.py):
  LEFT-eye image : pixel x -> x + s_L   (near objects, s>0, move RIGHT)
  RIGHT-eye image: pixel x -> x + s_R   (near objects move LEFT)
  => near content has crossed disparity (pops out of the screen with red-left/cyan-right glasses).
ZIP A's forward splat already followed this convention.  ZIP B's backward warp sampled
src(x + s) for the left eye, i.e. the OPPOSITE sign (inverted depth); the backward mode here
samples src(x - s).

Soft splat = ZIP A's 5-tap Gaussian horizontal splatting, vectorised with np.bincount
(the original np.add.at loop was ~10x slower), plus:
  * coverage-based hole detection (independent of depth weights)
  * optional z-weighted accumulation  w = exp(beta (d-1)).  ZIP A sorted pixels far->near and
    called it painter's order, but the accumulation is additive so the sort had no effect and
    far pixels bled through near ones.  `splat_weight="legacy"` restores A's w = 0.5+0.5d.
"""
from typing import Dict, Tuple

import cv2
import numpy as np

from ..config import SmartDepthConfig, StereoCfg
from .disparity import effective_D


def _gauss_taps(sigma: float, radius: int):
    o = np.arange(-radius, radius + 1)
    g = np.exp(-(o.astype(np.float64) ** 2) / (2 * sigma ** 2))
    return o, g / g.sum()


def splat_depth_weight(depth, sc: StereoCfg):
    """Per-source-pixel accumulation weight w(d). Single definition used by soft_splat and by the Research graphs."""
    d = np.asarray(depth, dtype=np.float64)
    if sc.splat_weight == "legacy":
        return 0.5 + 0.5 * d
    return np.exp(float(sc.splat_depth_sharpness) * (d - 1.0))


def soft_splat(frame: np.ndarray, depth: np.ndarray, shift: np.ndarray, sc: StereoCfg
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (image_uint8, coverage_float, hole_mask_bool). Holes are black in the image."""
    h, w = depth.shape
    n = h * w
    dst = np.rint(np.arange(w, dtype=np.float32)[None, :] + shift).astype(np.int64)
    row = (np.arange(h, dtype=np.int64) * w)[:, None]
    wz = splat_depth_weight(depth, sc)
    cols = [frame[:, :, c].astype(np.float64) for c in range(3)]
    acc = [np.zeros(n) for _ in range(3)]
    wsum = np.zeros(n)
    cov = np.zeros(n)
    offs, gw = _gauss_taps(float(sc.splat_sigma), int(sc.splat_radius))
    for off, g in zip(offs, gw):
        x = dst + off
        valid = (x >= 0) & (x < w)
        idx = (row + x)[valid]
        wv = (wz * g)[valid]
        wsum += np.bincount(idx, weights=wv, minlength=n)
        cov += np.bincount(idx, minlength=n) * g
        for c in range(3):
            acc[c] += np.bincount(idx, weights=wv * cols[c][valid], minlength=n)
    ok = wsum > 1e-30
    out = np.zeros((n, 3), np.float64)
    for c in range(3):
        out[ok, c] = acc[c][ok] / wsum[ok]
    img = np.clip(out, 0, 255).astype(np.uint8).reshape(h, w, 3)
    cov = cov.reshape(h, w).astype(np.float32)
    return img, cov, cov < float(sc.hole_threshold)


def hard_splat(frame: np.ndarray, depth: np.ndarray, shift: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-wins 1-px forward warp. Returns (image, hole_mask). (Hole mask is NOT eroded -
    ZIP A eroded it, which silently left isolated black pixels.)"""
    h, w = depth.shape
    order = np.argsort(depth.ravel(), kind="stable")          # far -> near, last write wins
    ys, xs = order // w, order % w
    dst = np.rint(xs + shift[ys, xs]).astype(np.int64)
    ok = (dst >= 0) & (dst < w)
    out = np.zeros_like(frame)
    hit = np.zeros((h, w), bool)
    out[ys[ok], dst[ok]] = frame[ys[ok], xs[ok]]
    hit[ys[ok], dst[ok]] = True
    return out, ~hit


def backward_warp(frame: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Baseline without occlusion handling: dst(x) = src(x - s(x)). No holes by construction."""
    h, w = shift.shape
    mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(frame, (mx - shift).astype(np.float32), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class StereoRenderer:
    def __init__(self, cfg: SmartDepthConfig):
        self.sc = cfg.stereo
        self.dc = cfg.disparity

    def _eye(self, frame, depth, shift) -> Dict[str, np.ndarray]:
        sc = self.sc
        h, w = depth.shape
        self.D = effective_D(self.dc, w)
        if sc.warp_mode == "soft":
            img, cov, holes = soft_splat(frame, depth, shift, sc)
        elif sc.warp_mode == "hard":
            img, holes = hard_splat(frame, depth, shift)
        else:
            img, holes = backward_warp(frame, shift), np.zeros((h, w), bool)
        pre = img.copy()
        pre[holes] = 0
        if sc.fill_holes and holes.any():
            flags = cv2.INPAINT_TELEA if sc.inpaint_method == "telea" else cv2.INPAINT_NS
            img = cv2.inpaint(img, holes.astype(np.uint8) * 255, int(sc.inpaint_radius), flags)
        frac = float(holes.mean())
        crop = int(self.D * sc.edge_crop_ratio)
        if crop > 0 and w - 2 * crop > 0:
            def cz(a, interp):
                return cv2.resize(a[:, crop:w - crop], (w, h), interpolation=interp)
            img = cz(img, cv2.INTER_LINEAR)
            pre = cz(pre, cv2.INTER_LINEAR)
            holes = cz(holes.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        return {"final": img, "pre": pre, "holes": holes, "hole_fraction": frac}

    def render(self, frame: np.ndarray, depth: np.ndarray, shift_l: np.ndarray, shift_r: np.ndarray):
        L = self._eye(frame, depth, shift_l)
        R = self._eye(frame, depth, shift_r)
        return L, R

    def crop_zoom(self, w: int) -> float:
        crop = int(effective_D(self.dc, w) * self.sc.edge_crop_ratio)
        return w / (w - 2 * crop) if crop > 0 and w - 2 * crop > 0 else 1.0

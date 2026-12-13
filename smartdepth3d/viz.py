"""Image helpers shared by Studio and Research (RGB uint8 outputs for Gradio)."""
from collections import OrderedDict

import cv2
import numpy as np


def bgr2rgb(a):
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def colorize_depth(d: np.ndarray) -> np.ndarray:
    """Inferno, fixed [0,1] scale (no per-image stretching, so stages stay comparable)."""
    return bgr2rgb(cv2.applyColorMap((np.clip(d, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))


def colorize_disparity(s: np.ndarray, limit: float) -> np.ndarray:
    """Diverging map, symmetric around 0 px, +-limit px. Red = near (positive), blue = far."""
    v = np.clip((s / max(limit, 1e-6) + 1) / 2, 0, 1)
    return bgr2rgb(cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET))


def label(img: np.ndarray, text: str, color=(15, 15, 20)) -> np.ndarray:
    o = img.copy()
    cv2.rectangle(o, (0, 0), (o.shape[1], 24), color, -1)
    cv2.putText(o, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return o


def side_by_side(*imgs_labels) -> np.ndarray:
    return np.hstack([label(i, t) for i, t in imgs_labels])


def hole_overlay(pre_bgr, holes):
    o = bgr2rgb(pre_bgr).copy()
    o[holes] = (255, 0, 255)
    return o


def stage_images(r) -> "OrderedDict[str, np.ndarray]":
    """The 13 pipeline stages, in processing order, as RGB images."""
    lim = max(float(np.abs(r.disparity).max()), 1.0)
    st = OrderedDict()
    st["1 Original"] = bgr2rgb(r.original)
    st["2 Raw depth"] = colorize_depth(r.depth_raw)
    if r.depth_refined is not None:
        st["3 Refined depth (filters)"] = colorize_depth(r.depth_refined)
        st["4 Normalized depth (+gamma)"] = colorize_depth(r.depth_normalized)
        st["5 Foreground-enhanced depth"] = colorize_depth(r.depth_foreground)
    st["5b Stabilised depth (final)"] = colorize_depth(r.depth_final)
    st["6 Disparity map (px, +near/-far)"] = colorize_disparity(r.disparity, lim)
    if r.left_pre is not None:
        st["7 Left view (splatted, holes black)"] = bgr2rgb(r.left_pre)
        st["8 Right view (splatted, holes black)"] = bgr2rgb(r.right_pre)
        st["9 Hole mask on left view (magenta)"] = hole_overlay(r.left_pre, r.holes_left)
    st["10 Final left"] = bgr2rgb(r.left)
    st["11 Final right"] = bgr2rgb(r.right)
    st["12 Anaglyph"] = bgr2rgb(r.anaglyph)
    return st

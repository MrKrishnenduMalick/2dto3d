"""
Reference matching (ZIP B heuristic, kept and made measurable).

A "fingerprint" is computed from a red/cyan ANAGLYPH image: R-channel minus mean(G,B).
It captures a mix of parallax AND scene colour, so it is only a rough proxy for depth feel.
  1. fingerprint_frames(ref)          -> strength / range / balance
  2. heuristic_overrides(fp)          -> ZIP B rules (disparity ~ 1.3*strength, convergence by balance, k by range)
  3. fit_strength(...)                -> closed-loop: re-render our output and scale max_disparity until OUR
                                         strength moves toward the reference's (strength only).
This is an approximation, NOT exact matching.
"""
from typing import Callable, Dict, List

import cv2
import numpy as np


def fingerprint(img_bgr: np.ndarray) -> Dict[str, float]:
    b, g, r = cv2.split(img_bgr)
    diff = r.astype(np.int32) - ((g.astype(np.int32) + b.astype(np.int32)) // 2)
    return {"strength": float(np.abs(diff).mean()), "range": float(diff.max() - diff.min()), "balance": float(diff.mean())}


def fingerprint_frames(frames: List[np.ndarray]) -> Dict[str, float]:
    fps = [fingerprint(f) for f in frames]
    return {k: float(np.mean([f[k] for f in fps])) for k in fps[0]}


def heuristic_overrides(fp: Dict[str, float], base: Dict) -> Dict:
    o = dict(base)
    o["disparity.max_disparity"] = int(np.clip(fp["strength"] * 1.3, 24, 56))
    conv = base.get("disparity.convergence", 0.40)
    if fp["balance"] > 5:
        conv = max(0.28, conv - 0.04)
    elif fp["balance"] < -5:
        conv = min(0.52, conv + 0.04)
    o["disparity.convergence"] = round(conv, 3)
    k = base.get("disparity.log_k", 2.5)
    if fp["range"] > 150:
        k = min(5.0, k + 0.5)
    elif fp["range"] < 80:
        k = max(1.0, k - 0.5)
    o["disparity.log_k"] = round(k, 2)
    return o


def fit_strength(render_fn: Callable[[Dict], np.ndarray], overrides: Dict, ref_fp: Dict, iters: int = 3,
                 damping: float = 0.7) -> Dict:
    """render_fn(overrides) -> anaglyph BGR. Returns {'overrides','history'}; history holds measured numbers."""
    o = dict(overrides)
    hist = []
    for i in range(iters):
        fp = fingerprint(render_fn(o))
        hist.append({"iter": i, "D": o["disparity.max_disparity"], "strength": round(fp["strength"], 3),
                     "target": round(ref_fp["strength"], 3)})
        ratio = ref_fp["strength"] / max(fp["strength"], 1e-3)
        o["disparity.max_disparity"] = float(np.clip(o["disparity.max_disparity"] * (1 + damping * (ratio - 1)), 12, 80))
    return {"overrides": o, "history": hist}

"""
Scene analysis. Every number returned is MEASURED from pixels / depth / the rendered result.

Image statistics + rule-based scene type come from ZIP B (skin-tone ratio, sky colour ratio,
texture, motion are cheap proxies - they are heuristics, not a learned classifier).
Added: depth-based analysis (foreground/background separation, depth distribution/complexity,
subject position) and render-based stereo-artifact risk indicators.
ZIP B's "depth_var" was a blur-difference statistic of the RGB image, not depth; it is called
`focus_variation` here.
"""
from typing import Dict, List, Optional

import cv2
import numpy as np


# ----------------------------------------------------------------- image stats
def _gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)


def image_profile(frames: List[np.ndarray]) -> Dict:
    if not frames:
        return {}
    g = [_gray(f) for f in frames]
    contrast = np.mean([x.std() for x in g])
    texture = np.mean([np.abs(cv2.Laplacian(x.astype(np.float32), cv2.CV_32F)).mean() for x in g])
    bright = np.mean([x.mean() for x in g])
    edge = np.mean([cv2.Canny(x, 50, 150).mean() for x in g])
    motion = np.mean([np.abs(g[i].astype(np.float32) - g[i - 1].astype(np.float32)).mean()
                      for i in range(1, len(g))]) if len(g) > 1 else 0.0
    focus_var = np.mean([np.abs(cv2.GaussianBlur(x.astype(np.float32), (5, 5), 0) -
                                cv2.GaussianBlur(x.astype(np.float32), (31, 31), 0)).std() for x in g])
    skin = np.mean([cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), np.array([0, 30, 60]),
                                np.array([25, 170, 255])).mean() / 255.0 for f in frames])

    def sky(f):
        top = cv2.cvtColor(f[:f.shape[0] // 3], cv2.COLOR_BGR2HSV)
        m = cv2.inRange(top, np.array([90, 30, 100]), np.array([140, 255, 255])) | \
            cv2.inRange(top, np.array([0, 0, 180]), np.array([180, 40, 255]))
        return m.mean() / 255.0
    sky_s = np.mean([sky(f) for f in frames])
    subj_y = np.mean([np.average(np.arange(x.shape[0]), weights=cv2.Canny(x, 50, 150).sum(axis=1) + 1e-6) / x.shape[0]
                      for x in g])
    p = dict(contrast=contrast, texture=texture, brightness=bright, edge_density=edge, motion=motion,
             focus_variation=focus_var, skin_ratio=skin, sky_ratio=sky_s, subject_y_edges=subj_y, n_frames=len(frames))
    p = {k: (round(float(v), 3) if k != "n_frames" else v) for k, v in p.items()}
    p["scene_type"] = classify(p)
    return p


def classify(p: Dict) -> str:
    """Rule-based (ZIP B thresholds, unchanged)."""
    if p["motion"] > 12:
        return "action"
    if p["texture"] > 15 and p["edge_density"] < 8:
        return "closeup"
    if p["skin_ratio"] > 0.08:
        return "portrait"
    if p["sky_ratio"] > 0.15 and p["skin_ratio"] < 0.05 and p["brightness"] > 100:
        return "landscape"
    if p["sky_ratio"] > 0.08:
        return "outdoor"
    if p["brightness"] < 90 and p["sky_ratio"] < 0.05:
        return "indoor"
    return "general"


# ----------------------------------------------------------------- depth stats
def depth_profile(depth: np.ndarray) -> Dict:
    """depth: [0,1], high = near."""
    d = np.clip(depth.astype(np.float32), 0, 1)
    h, w = d.shape
    d8 = (d * 255).astype(np.uint8)
    thr, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = d8 > thr
    hist, _ = np.histogram(d, bins=64, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum() / np.log2(64))
    gy, gx = np.gradient(d)
    out = {
        "otsu_threshold": round(float(thr) / 255, 3),
        "foreground_ratio": round(float(fg.mean()), 3),
        "fg_bg_separation": round(float(d[fg].mean() - d[~fg].mean()), 3) if fg.any() and (~fg).any() else 0.0,
        "depth_p5": round(float(np.percentile(d, 5)), 3),
        "depth_p50": round(float(np.percentile(d, 50)), 3),
        "depth_p95": round(float(np.percentile(d, 95)), 3),
        "depth_entropy_norm": round(entropy, 3),            # 0 = one depth, 1 = uniform spread
        "depth_gradient_mean": round(float(np.hypot(gx, gy).mean()), 5),
    }
    if fg.any():
        ys, xs = np.nonzero(fg)
        cx, cy = xs.mean() / w, ys.mean() / h
        out.update(subject_cx=round(float(cx), 3), subject_cy=round(float(cy), 3),
                   subject_position=("left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre") + "-" +
                                    ("top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"))
    return out


# ----------------------------------------------------------------- artifact risk
def artifact_risk(result) -> Dict:
    """Indicators computed from the actual render. Thresholds are rule-of-thumb heuristics."""
    h, w = result.depth_final.shape
    hole = float(np.mean([result.hole_fraction["left"], result.hole_fraction["right"]]))
    sl = result.shift_left if result.shift_left is not None else result.disparity
    gx = np.gradient(sl, axis=1)
    stretch = float((gx > 1.0).mean())          # dst spacing > 2 px -> holes
    fold = float((gx < -1.0).mean())            # dst order flips -> occlusion / overwrite
    rel = 2 * np.abs(result.disparity).max() * result.crop_zoom
    comfort = float(rel / (w / 30.0))           # 1/30-of-width rule of thumb (ZIP B comment)
    factors = {"hole_fraction": hole, "stretch_fraction": stretch, "fold_fraction": fold, "comfort_ratio": comfort}

    def lvl(v, a, b):
        return 0 if v < a else 1 if v < b else 2
    score = max(lvl(hole, 0.01, 0.03), lvl(stretch, 0.02, 0.06), lvl(comfort, 1.0, 1.5))
    return {"risk": ["low", "medium", "high"][score], **{k: round(v, 4) for k, v in factors.items()},
            "note": "thresholds are heuristic: hole 1%/3%, stretch 2%/6%, parallax 1.0/1.5 x (width/30)"}


def analyze(frames: List[np.ndarray], depths: Optional[List[np.ndarray]] = None, results=None) -> Dict:
    prof = {"image": image_profile(frames)}
    if depths:
        per = [depth_profile(d) for d in depths]
        prof["depth"] = {k: (round(float(np.mean([p[k] for p in per])), 3) if isinstance(per[0][k], float) else per[0][k])
                         for k in per[0] if k in per[-1]}
    if results:
        rs = results if isinstance(results, list) else [results]
        risks = [artifact_risk(r) for r in rs]
        worst = max(risks, key=lambda r: ["low", "medium", "high"].index(r["risk"]))
        prof["artifact_risk"] = worst
    return prof

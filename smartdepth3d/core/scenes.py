"""Scene-cut detection (from ZIP B, fixed): streaming, keeps the STRONGEST cuts when more than
`max_scenes` are found (ZIP B sub-sampled cut indices evenly and could drop real cuts)."""
from typing import Dict, List

import cv2
import numpy as np


def detect_scenes(path: str, threshold: float = 28.0, min_scene_frames: int = 12, max_scenes: int = 12,
                  thumbnails: bool = True) -> List[Dict]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    diffs, prev, idx = [], None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
        idx += 1
    cap.release()
    total = idx
    cand = sorted([(d, i) for i, d in enumerate(diffs) if i > 0 and d > threshold], reverse=True)
    cuts: List[int] = []
    for d, i in cand:
        if len(cuts) >= max_scenes - 1:
            break
        if i >= min_scene_frames and total - i >= min_scene_frames and all(abs(i - c) >= min_scene_frames for c in cuts):
            cuts.append(i)
    bounds = [0] + sorted(cuts) + [total]
    scenes = []
    cap = cv2.VideoCapture(path) if thumbnails else None
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        thumb = None
        if cap is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, (s + e) // 2)
            ok, f = cap.read()
            if ok:
                thumb = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2RGB)
        scenes.append({"id": k, "start_frame": s, "end_frame": e, "n_frames": e - s,
                       "start_sec": round(s / fps, 2), "end_sec": round(e / fps, 2),
                       "cut_strength": round(diffs[s], 2) if s > 0 else None,
                       "thumbnail": thumb, "label": f"Scene {k + 1}  ({s / fps:.1f}s - {e / fps:.1f}s)"})
    if cap is not None:
        cap.release()
    return scenes


def sample_scene_frames(path: str, scene: Dict, n: int = 3, max_dim: int = 640) -> List[np.ndarray]:
    from .utils import resize_keep_aspect
    cap = cv2.VideoCapture(path)
    out = []
    for r in np.linspace(0.15, 0.85, n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, scene["start_frame"] + int((scene["end_frame"] - scene["start_frame"] - 1) * r))
        ok, f = cap.read()
        if ok:
            out.append(resize_keep_aspect(f, max_dim)[0])
    cap.release()
    return out

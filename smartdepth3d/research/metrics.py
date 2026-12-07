"""Metrics - every value is computed from a real StageResult / sequence. Nothing is estimated or defaulted."""
from typing import Dict, List

import numpy as np

from ..core.refiner import DepthRefiner


def stage_metrics(r) -> Dict:
    w = r.depth_final.shape[1]
    s = r.disparity
    z = r.crop_zoom
    rel_near, rel_far = float(2 * s.max() * z), float(2 * s.min() * z)
    comfort = float(max(abs(rel_near), abs(rel_far)) / (w / 30.0))
    q_final = DepthRefiner.quality_check(r.depth_final)
    q_raw = DepthRefiner.quality_check(r.depth_raw)
    d = {
        "depth_backend": r.depth_backend,
        "depth_smoothness_raw": q_raw["smoothness"], "depth_smoothness_final": q_final["smoothness"],
        "depth_edge_tightness_final_255": q_final["edge_tightness_255"], "depth_contour_status": q_final["status"],
        "rel_parallax_near_px": round(rel_near, 2), "rel_parallax_far_px": round(rel_far, 2),
        "rel_parallax_range_px": round(rel_near - rel_far, 2),
        "rel_parallax_range_pct_width": round(100 * (rel_near - rel_far) / w, 2),
        "comfort_ratio_vs_w30": round(comfort, 3),
        "hole_fraction_left": round(r.hole_fraction["left"], 5), "hole_fraction_right": round(r.hole_fraction["right"], 5),
        "crop_zoom": round(z, 4), "config_fingerprint": r.config_fingerprint,
    }
    d.update({f"time_{k}_s": round(v, 4) for k, v in r.timings.items()})
    return d


def temporal_flicker(seq: List) -> Dict:
    """Mean |frame-to-frame change| of depth, raw vs final, over consecutive frames. Needs >= 2 frames."""
    if len(seq) < 2:
        return {"temporal": "n/a (needs >= 2 consecutive frames)"}
    raw = [np.abs(seq[i].depth_raw - seq[i - 1].depth_raw).mean() for i in range(1, len(seq))]
    fin = [np.abs(seq[i].depth_final - seq[i - 1].depth_final).mean() for i in range(1, len(seq))]
    dis = [np.abs(seq[i].disparity - seq[i - 1].disparity).mean() for i in range(1, len(seq))]
    return {"flicker_depth_raw": round(float(np.mean(raw)), 5), "flicker_depth_final": round(float(np.mean(fin)), 5),
            "flicker_disparity_px": round(float(np.mean(dis)), 4), "n_frames": len(seq)}


def flicker_series(seq: List):
    raw = [float(np.abs(seq[i].depth_raw - seq[i - 1].depth_raw).mean()) for i in range(1, len(seq))]
    fin = [float(np.abs(seq[i].depth_final - seq[i - 1].depth_final).mean()) for i in range(1, len(seq))]
    return raw, fin


def mae_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())

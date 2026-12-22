"""
Experiment / ablation runner. Every variant is the SAME SmartDepthPipeline with config overrides.
Depth is estimated ONCE per frame and shared by all variants (the network is not part of any ablation).
Nothing is simulated: metrics, images and timings are produced by the real pipeline run.
"""
import csv
import json
import os
import platform
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from ..config import SmartDepthConfig
from ..core.pipeline import SmartDepthPipeline
from ..presets import REFINE_MODES
from ..viz import colorize_depth, colorize_disparity, label
from .metrics import mae_between, stage_metrics, temporal_flicker

# name -> (description, overrides)
VARIANTS: "OrderedDict[str, tuple]" = OrderedDict([
    ("complete_smartdepth3d", ("Current configuration (reference run)", {})),
    ("naive_baseline", ("No refinement, no fg boost, no temporal, linear disparity, hard shift, no hole fill",
                        {"refine.enabled": False, "refine.foreground_boost": 1.0, "refine.temporal_enabled": False,
                         "disparity.log_weight": 0.0, "disparity.exponent": 1.0, "stereo.warp_mode": "hard",
                         "stereo.fill_holes": False})),
    ("no_depth_refinement", ("Filters off (bilateral/guided/unsharp/Gaussians); normalise+gamma kept", {"refine.enabled": False})),
    ("no_foreground_enhancement", ("foreground_boost = 1.0", {"refine.foreground_boost": 1.0})),
    ("no_temporal_stabilization", ("temporal EMA off", {"refine.temporal_enabled": False})),
    ("linear_disparity", ("a=0, g=1 (linear in depth)", {"disparity.log_weight": 0.0, "disparity.exponent": 1.0})),
    ("log_disparity", ("a=1 (pure log curve)", {"disparity.log_weight": 1.0})),
    ("hard_shifting", ("1-px nearest-wins forward warp", {"stereo.warp_mode": "hard"})),
    ("backward_warp", ("remap baseline without occlusion handling", {"stereo.warp_mode": "backward"})),
    ("soft_splat_legacy_weights", ("ZIP A weights 0.5+0.5d (no z-weighting)", {"stereo.splat_weight": "legacy"})),
    ("no_hole_filling", ("holes left black", {"stereo.fill_holes": False})),
    ("edge_preserving_refinement", ("ZIP B guided filter + unsharp depth", REFINE_MODES["edge-preserving (ZIP B: sharp boundaries)"])),
])


def variant_cfg(base: SmartDepthConfig, name: str) -> SmartDepthConfig:
    return base.with_overrides(VARIANTS[name][1])


def run_variant(base: SmartDepthConfig, name: str, frames: List[np.ndarray], raw_depths: List[np.ndarray]):
    cfg = variant_cfg(base, name)
    pipe = SmartDepthPipeline(cfg, None)
    seq = [pipe.run(f, raw_depth=d) for f, d in zip(frames, raw_depths)]
    last = seq[-1]
    m = stage_metrics(last)
    m.update(temporal_flicker(seq))
    ts = [r.timings for r in seq]
    m["time_pipeline_excl_depth_net_s"] = round(float(np.mean([t["total"] - t["depth_estimation"] for t in ts])), 4)
    return cfg, seq, m


def run_experiments(base: SmartDepthConfig, names: List[str], frames: List[np.ndarray], raw_depths: List[np.ndarray],
                    input_name: str, out_root: str = "experiments", depth_backend: str = "?",
                    progress: Optional[Callable] = None, save_images: bool = True) -> Dict:
    if not names:
        raise ValueError("Select at least one experiment variant.")
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown experiment variant(s): {unknown}")
    if "complete_smartdepth3d" not in names:
        raise ValueError("Include complete_smartdepth3d so every variant has the same explicit reference output.")
    if not frames or len(frames) != len(raw_depths):
        raise ValueError("Provide matching non-empty frame and raw-depth sequences.")
    # The complete configuration is always evaluated first and is the sole reference,
    # regardless of the order in which the UI selection was made.
    names = ["complete_smartdepth3d"] + [name for name in names if name != "complete_smartdepth3d"]
    ts = time.strftime("%Y%m%d_%H%M%S")
    root = Path(out_root) / f"{ts}_{Path(input_name).stem}"
    root.mkdir(parents=True, exist_ok=True)
    rows, thumbs, ref_out = [], [], None
    for i, name in enumerate(names):
        if progress:
            progress(i / max(len(names), 1), f"{name}")
        cfg, seq, m = run_variant(base, name, frames, raw_depths)
        r = seq[-1]
        if name == "complete_smartdepth3d":
            ref_out = r.anaglyph.copy()
        # Pixel MAE against the complete configuration is a difference measure,
        # not a ground-truth image-quality or depth-accuracy metric.
        m["pixel_mae_vs_complete_anaglyph"] = round(mae_between(r.anaglyph, ref_out), 3)
        d = root / name
        d.mkdir(exist_ok=True)
        with open(d / "config.json", "w") as f:
            json.dump({"variant": name, "description": VARIANTS[name][0], "overrides": VARIANTS[name][1],
                       "fingerprint": cfg.fingerprint(), "config": cfg.to_dict()}, f, indent=2)
        with open(d / "metrics.json", "w") as f:
            json.dump(m, f, indent=2)
        if save_images:
            lim = max(float(np.abs(r.disparity).max()), 1.0)
            cv2.imwrite(str(d / "input.png"), r.original)
            cv2.imwrite(str(d / "anaglyph.png"), r.anaglyph)
            cv2.imwrite(str(d / "left.png"), r.left)
            cv2.imwrite(str(d / "right.png"), r.right)
            cv2.imwrite(str(d / "left_pre_fill.png"), r.left_pre)
            cv2.imwrite(str(d / "depth_final.png"), cv2.cvtColor(colorize_depth(r.depth_final), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / "disparity.png"), cv2.cvtColor(colorize_disparity(r.disparity, lim), cv2.COLOR_RGB2BGR))
            np.savez_compressed(d / "stages.npz", depth_raw=r.depth_raw, depth_refined=r.depth_refined,
                                depth_normalized=r.depth_normalized, depth_foreground=r.depth_foreground,
                                depth_final=r.depth_final, disparity=r.disparity)
        thumbs.append(label(cv2.resize(r.anaglyph, (320, int(320 * r.anaglyph.shape[0] / r.anaglyph.shape[1]))), name[:38]))
        rows.append({"variant": name, "description": VARIANTS[name][0], **m})
    # summary files
    keys = list(rows[0].keys()) if rows else []
    with open(root / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    with open(root / "summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    h = max(t.shape[0] for t in thumbs) if thumbs else 0
    cols = 3
    grid_rows = []
    for k in range(0, len(thumbs), cols):
        chunk = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs[k:k + cols]]
        while len(chunk) < cols:
            chunk.append(np.zeros_like(chunk[0]))
        grid_rows.append(np.hstack(chunk))
    grid = np.vstack(grid_rows) if grid_rows else None
    if grid is not None:
        cv2.imwrite(str(root / "comparison_grid.png"), grid)
    meta = {"timestamp": ts, "input": input_name, "n_frames": len(frames), "frame_size": list(frames[0].shape[:2][::-1]),
            "depth_backend": depth_backend, "base_fingerprint": base.fingerprint(), "base_config": base.to_dict(),
            "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
            "reference_variant": "complete_smartdepth3d",
            "comparison_metric": "pixel MAE between generated anaglyphs; not ground-truth accuracy or perceptual quality",
            "note": "temporal metrics are only meaningful when frames are consecutive"}
    with open(root / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    return {"root": str(root), "rows": rows, "grid": cv2.cvtColor(grid, cv2.COLOR_BGR2RGB) if grid is not None else None}


def parameter_sweep(base: SmartDepthConfig, path: str, values: List[float], frame: np.ndarray, raw_depth: np.ndarray):
    rows = []
    for v in values:
        cfg = base.with_overrides({path: v})
        r = SmartDepthPipeline(cfg, None).run(frame, raw_depth=raw_depth)
        m = stage_metrics(r)
        rows.append({"param": path, "value": v, **{k: m[k] for k in (
            "rel_parallax_range_px", "comfort_ratio_vs_w30", "hole_fraction_left", "hole_fraction_right",
            "depth_smoothness_final", "time_total_s")}})
    return rows


def zip_experiment(root: str) -> str:
    out = str(root) + ".zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in Path(root).rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(Path(root).parent))
    return out

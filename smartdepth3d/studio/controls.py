"""Studio control definitions. Every control maps to a config path -> same engine parameters (no private copies)."""
from typing import Dict, List

from ..config import CHOICES, PARAM_SPECS, SmartDepthConfig
from ..presets import kernels_to_level

SLIDER_GROUPS = {
    "Depth & disparity": ["disparity.max_disparity", "disparity.convergence", "disparity.exponent",
                          "disparity.log_weight", "disparity.log_k", "disparity.eye_balance", "disparity.smooth_kernel"],
    "Depth refinement": ["refine.depth_gamma", "refine.foreground_boost", "refine.temporal_alpha"],
    "Stereo synthesis": ["stereo.edge_crop_ratio", "stereo.splat_sigma", "stereo.inpaint_radius"],
    "Advanced stereo (splatting)": ["disparity.reference_width", "stereo.splat_radius", "stereo.splat_depth_sharpness", "stereo.hole_threshold"],
    "Advanced depth filters": ["refine.foreground_percentile", "refine.bilateral_d", "refine.bilateral_sigma_color",
                               "refine.bilateral_sigma_space", "refine.sharpen_amount", "refine.guided_radius", "refine.guided_eps"],
    "Anaglyph": ["anaglyph.brightness_boost", "anaglyph.saturation_boost"],
}
CHECKS = ["refine.temporal_enabled", "stereo.fill_holes", "refine.enabled", "refine.bilateral", "refine.guided"]
DROPS = ["stereo.warp_mode", "stereo.splat_weight", "anaglyph.method"]
LABELS = {"refine.temporal_enabled": "Temporal stabilisation on", "stereo.fill_holes": "Fill holes (inpaint)",
          "refine.enabled": "Depth filters on", "refine.bilateral": "Bilateral filter on", "refine.guided": "Guided filter on",
          "stereo.warp_mode": "Warp mode", "stereo.splat_weight": "Splat weight", "anaglyph.method": "Anaglyph type"}

ALL_PATHS: List[str] = [p for g in SLIDER_GROUPS.values() for p in g] + CHECKS + DROPS


def parse_kernels(txt) -> List[int]:
    if isinstance(txt, (list, tuple)):
        return [int(k) for k in txt]
    return [int(t) for t in str(txt).replace(";", ",").split(",") if t.strip().isdigit()]


def cfg_values(cfg: SmartDepthConfig) -> List:
    """Values in ALL_PATHS order, then blur level, then the Gaussian kernel list as text."""
    lvl = kernels_to_level(cfg.refine.gaussian_kernels)
    if lvl is None:   # custom kernels (e.g. from calibration) -> nearest level on the first kernel
        ks = cfg.refine.gaussian_kernels
        from ..presets import BLUR_LEVELS
        lvl = 0 if not ks else min(BLUR_LEVELS, key=lambda l: abs((BLUR_LEVELS[l][0] if BLUR_LEVELS[l] else 0) - ks[0]))
    return [cfg.get(p) for p in ALL_PATHS] + [lvl, ", ".join(str(k) for k in cfg.refine.gaussian_kernels)]


def values_to_cfg(base: SmartDepthConfig, vals: List) -> SmartDepthConfig:
    cfg = base.clone()
    for p, v in zip(ALL_PATHS, vals[:len(ALL_PATHS)]):
        spec = PARAM_SPECS.get(p)
        if spec and isinstance(cfg.get(p), int) and not isinstance(cfg.get(p), bool):
            v = int(round(v))
        cfg.set(p, v)
    cfg.refine.gaussian_kernels = parse_kernels(vals[len(ALL_PATHS) + 1])
    cfg.validate()
    return cfg

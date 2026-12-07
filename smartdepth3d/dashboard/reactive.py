"""
Parameter -> equation / graph / image dependency map  (the reactive core).

Single declaration of "which config paths feed which graph". The dashboard redraws ONLY graphs whose dependency set
intersects the changed parameters, and re-runs the pipeline ONLY when an image-affecting path changed.
tests/test_dashboard.py verifies these declarations EMPIRICALLY (perturb every parameter, re-render every graph,
and require: undeclared => unchanged, and image flag <=> output really changes), so the map cannot silently rot.

The 9 graph ids map 1:1 to the 9 original Research graphs (research/graphs.py GRAPHS).
"""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Set, Tuple

from ..config import PARAM_SPECS, SmartDepthConfig

GRAPH_IDS: List[str] = ["depth_disparity", "exponent", "convergence", "gaussian", "splat",
                        "depth_hist", "disp_hist", "foreground", "temporal"]

TITLES: Dict[str, str] = {
    "depth_disparity": "1  Depth -> disparity",
    "exponent": "2  Disparity exponent comparison",
    "convergence": "3  Convergence adjustment",
    "gaussian": "4  Gaussian / bilateral kernels",
    "splat": "5  Forward-splat weights",
    "depth_hist": "6  Depth histogram",
    "disp_hist": "7  Disparity histogram",
    "foreground": "8  Foreground enhancement",
    "temporal": "9  Temporal EMA",
}

_DISP6 = {"disparity.max_disparity", "disparity.convergence", "disparity.exponent", "disparity.log_weight",
          "disparity.log_k", "disparity.reference_width"}
_FILTERS = {"refine.enabled", "refine.bilateral", "refine.bilateral_d", "refine.bilateral_sigma_color",
            "refine.bilateral_sigma_space", "refine.guided", "refine.guided_radius", "refine.guided_eps",
            "refine.sharpen_amount", "refine.sharpen_sigma", "refine.gaussian_kernels"}
_DEPTH_STAGES = _FILTERS | {"refine.depth_gamma", "refine.foreground_boost", "refine.foreground_percentile",
                            "refine.foreground_mask_blur"}          # everything up to (not incl.) temporal EMA
_TEMPORAL = {"refine.temporal_enabled", "refine.temporal_alpha"}

# data kinds: "analytical" (formula only) | "frame" (processed image) | "video" (consecutive processed frames)
#             | "synthetic" (analytical demonstration on a synthetic signal)
DEPS: Dict[str, Dict[str, Set[str]]] = {
    "depth_disparity": {"analytical": _DISP6},
    "exponent": {"analytical": _DISP6},
    "convergence": {"analytical": _DISP6},
    "gaussian": {"analytical": _FILTERS | {"stereo.splat_sigma", "stereo.splat_radius"}},
    "splat": {"analytical": {"stereo.warp_mode", "stereo.splat_sigma", "stereo.splat_radius", "stereo.splat_weight",
                             "stereo.splat_depth_sharpness", "stereo.hole_threshold"}},
    "depth_hist": {"frame": _DEPTH_STAGES},
    "disp_hist": {"frame": _DEPTH_STAGES | _DISP6 | {"disparity.smooth_kernel", "stereo.edge_crop_ratio"}},
    "foreground": {"frame": _DEPTH_STAGES},
    "temporal": {"synthetic": set(_TEMPORAL), "video": _TEMPORAL | (_DEPTH_STAGES - {"refine.bilateral_sigma_space"})},
}

# Anaglyph matrix panel (10th visual, requested separately from the 9 graphs)
MATRIX_DEPS = {"anaglyph.method", "anaglyph.brightness_boost", "anaglyph.saturation_boost"}

DEPTH_AFFECTS = {"depth.model"}
IMAGE_PREFIXES = ("refine.", "disparity.", "stereo.", "anaglyph.")


def data_kind(gid: str, has_frame: bool, has_video: bool) -> str:
    kinds = DEPS[gid]
    if "analytical" in kinds:
        return "analytical"
    if gid == "temporal":
        return "video" if has_video else "synthetic"
    return "frame" if has_frame else "none"


def graph_deps(gid: str, kind: str) -> Set[str]:
    return DEPS[gid].get(kind, set()) if kind != "none" else set()


def affects_image(path: str) -> bool:
    return path.startswith(IMAGE_PREFIXES) or path in DEPTH_AFFECTS


def needs_depth_inference(path: str) -> bool:
    return path in DEPTH_AFFECTS


@dataclass
class ChangeSet:
    changed: List[Tuple[str, object, object]] = field(default_factory=list)
    graphs: List[str] = field(default_factory=list)
    matrix: bool = False
    image: bool = False
    depth_inference: bool = False

    @property
    def paths(self) -> Set[str]:
        return {p for p, _, _ in self.changed}

    def __bool__(self):
        return bool(self.changed)


ALL_PATHS: List[str] = [f"{sec}.{k}" for sec in ("depth", "refine", "disparity", "stereo", "anaglyph")
                        for k in vars(getattr(SmartDepthConfig(), sec))]


def diff_configs(old: SmartDepthConfig, new: SmartDepthConfig) -> List[Tuple[str, object, object]]:
    out = []
    for p in ALL_PATHS:
        a, b = old.get(p), new.get(p)
        if a != b:
            out.append((p, a, b))
    return out


def classify_change(old: SmartDepthConfig, new: SmartDepthConfig, has_frame: bool, has_video: bool) -> ChangeSet:
    ch = diff_configs(old, new)
    cs = ChangeSet(changed=ch)
    paths = cs.paths
    for gid in GRAPH_IDS:
        if paths & graph_deps(gid, data_kind(gid, has_frame, has_video)):
            cs.graphs.append(gid)
    cs.matrix = bool(paths & MATRIX_DEPS)
    cs.image = any(affects_image(p) for p in paths)
    cs.depth_inference = any(needs_depth_inference(p) for p in paths)
    return cs


def param_effects(path: str) -> Dict:
    """What a parameter feeds (derived from DEPS, so it can never disagree with the update logic)."""
    gs = [g for g in GRAPH_IDS if any(path in d for d in DEPS[g].values())]
    spec = PARAM_SPECS.get(path, {})
    return {"path": path, "label": spec.get("label", path), "graphs": gs,
            "equation": bool(gs) or path in MATRIX_DEPS, "matrix": path in MATRIX_DEPS, "image": affects_image(path)}


def effects_table() -> List[Dict]:
    return [param_effects(p) for p in ALL_PATHS]

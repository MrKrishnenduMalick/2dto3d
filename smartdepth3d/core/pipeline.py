"""
SmartDepthPipeline - THE processing engine. Studio, Research, CLI, video and experiments all call this.

  frame -> depth estimate -> refine -> normalise -> foreground -> temporal
        -> disparity map -> per-eye shifts -> splat / hole detect / fill / crop -> anaglyph

Order is dictated by data dependencies: normalisation needs the filtered depth, the foreground
mask needs normalised depth, temporal EMA must see the final per-frame depth (state), disparity
needs the final depth, hole detection needs the splat coverage, crop must follow inpainting.
"""
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..config import SmartDepthConfig
from .anaglyph import AnaglyphCreator
from .depth_estimator import DepthEstimator
from .disparity import disparity_map, eye_shifts
from .refiner import DepthRefiner
from .stereo import StereoRenderer


@dataclass
class StageResult:
    original: np.ndarray
    depth_raw: np.ndarray
    depth_refined: Optional[np.ndarray] = None
    depth_normalized: Optional[np.ndarray] = None
    depth_foreground: Optional[np.ndarray] = None
    depth_final: Optional[np.ndarray] = None
    disparity: Optional[np.ndarray] = None          # per-eye shift magnitude s (px)
    shift_left: Optional[np.ndarray] = None
    shift_right: Optional[np.ndarray] = None
    left_pre: Optional[np.ndarray] = None           # before hole filling (holes black)
    right_pre: Optional[np.ndarray] = None
    holes_left: Optional[np.ndarray] = None
    holes_right: Optional[np.ndarray] = None
    left: Optional[np.ndarray] = None
    right: Optional[np.ndarray] = None
    anaglyph: Optional[np.ndarray] = None
    hole_fraction: Dict[str, float] = field(default_factory=dict)
    crop_zoom: float = 1.0
    timings: Dict[str, float] = field(default_factory=dict)
    config_fingerprint: str = ""
    config: Optional[dict] = None
    depth_backend: str = ""


class SmartDepthPipeline:
    def __init__(self, cfg: SmartDepthConfig, estimator: Optional[DepthEstimator] = None):
        self.cfg = cfg
        self.estimator = estimator
        self.refiner = DepthRefiner(cfg.refine)
        self.anaglyph = AnaglyphCreator(cfg.anaglyph)
        self.stereo = StereoRenderer(cfg)

    def set_config(self, cfg: SmartDepthConfig):
        """Live parameter update. Temporal state is preserved."""
        self.cfg = cfg
        self.refiner.cfg = cfg.refine
        self.anaglyph = AnaglyphCreator(cfg.anaglyph)
        self.stereo = StereoRenderer(cfg)

    def reset(self):
        self.refiner.reset()

    def estimate_depth(self, frame: np.ndarray) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("pipeline has no depth estimator; pass raw_depth=")
        return self.estimator.estimate(frame)

    def run(self, frame: np.ndarray, raw_depth: Optional[np.ndarray] = None, keep_stages: bool = True) -> StageResult:
        T: Dict[str, float] = {}
        t0 = time.perf_counter()
        if raw_depth is None:
            raw_depth = self.estimate_depth(frame)
        T["depth_estimation"] = time.perf_counter() - t0

        t = time.perf_counter()
        depth, st = self.refiner.process(raw_depth, return_stages=True)
        T["refinement"] = time.perf_counter() - t

        t = time.perf_counter()
        s = disparity_map(depth, self.cfg.disparity)
        sl, sr = eye_shifts(s, self.cfg.disparity)
        T["disparity"] = time.perf_counter() - t

        t = time.perf_counter()
        L, R = self.stereo.render(frame, depth, sl, sr)
        T["stereo_render"] = time.perf_counter() - t

        t = time.perf_counter()
        ana = self.anaglyph.create(L["final"], R["final"])
        T["anaglyph"] = time.perf_counter() - t
        T["total"] = time.perf_counter() - t0

        res = StageResult(
            original=frame, depth_raw=raw_depth, depth_final=depth, anaglyph=ana,
            left=L["final"], right=R["final"], disparity=s,
            hole_fraction={"left": L["hole_fraction"], "right": R["hole_fraction"]},
            crop_zoom=self.stereo.crop_zoom(frame.shape[1]), timings=T,
            config_fingerprint=self.cfg.fingerprint(),
            depth_backend=getattr(self.estimator, "model_type", "external"),
        )
        if keep_stages:
            res.depth_refined, res.depth_normalized, res.depth_foreground = st["refined"], st["normalized"], st["foreground"]
            res.shift_left, res.shift_right = sl, sr
            res.left_pre, res.right_pre = L["pre"], R["pre"]
            res.holes_left, res.holes_right = L["holes"], R["holes"]
            res.config = self.cfg.to_dict()
        return res

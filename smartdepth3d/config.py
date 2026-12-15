"""
SmartDepth3D central configuration.

ONE source of truth for every tunable number:

* ``SmartDepthConfig``  - typed, nested dataclasses (what the engine reads)
* ``PARAM_SPECS``       - ranges / labels (what Studio sliders, validation and
                          Research parameter tables read)
* legacy loader         - reads the flat ``config.yaml`` of ZIP A / ZIP B

Nothing else in the code base may hard-code these values.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
@dataclass
class DepthCfg:
    model: str = "depth-anything-v2-small"   # small | base | large | pseudo
    half_precision: bool = True              # fp16 on CUDA only


@dataclass
class RefineCfg:
    """Depth refinement -> normalization -> foreground boost -> temporal EMA."""
    enabled: bool = True                     # False = skip filters (normalise + gamma only)
    # edge-preserving denoise
    bilateral: bool = True
    bilateral_d: int = 25
    bilateral_sigma_color: float = 200.0
    bilateral_sigma_space: float = 200.0
    # ZIP B: self-guided filter + unsharp mask (edge-preserving mode)
    guided: bool = False
    guided_radius: int = 8
    guided_eps: float = 0.02
    sharpen_amount: float = 0.0              # 0 = off ; ZIP B used 0.8
    sharpen_sigma: float = 2.0
    # ZIP A: cascade of Gaussians (empty list = off)
    gaussian_kernels: List[int] = field(default_factory=lambda: [101, 61, 31])
    depth_gamma: float = 1.3
    foreground_boost: float = 1.1            # 1.0 = off
    foreground_percentile: float = 75.0
    foreground_mask_blur: int = 41
    temporal_enabled: bool = True
    temporal_alpha: float = 0.82             # weight of previous frame


@dataclass
class DisparityCfg:
    """s(d) = sign(d-c) * (D/2) * F(|d-c|) / F(m),  m = max(c, 1-c)
       F(x)  = a * ln(1+k x)/ln(1+k) + (1-a) * x^g
       a=0, g=0.85  reproduces ZIP A exactly."""
    max_disparity: float = 36.0              # D  (max relative parallax between eyes, px)
    convergence: float = 0.48                # c
    exponent: float = 0.85                   # g
    log_weight: float = 0.0                  # a  (ZIP B "alpha")
    log_k: float = 2.5                       # k
    smooth_kernel: int = 7                   # Gaussian on the disparity map (0/1 = off)
    eye_balance: float = 0.0                 # b in [-.5,.5]; L = s(1+b), R = -s(1-b)
    reference_width: int = 1280              # D is defined at this frame width and scales with width/reference_width
                                             # (0 = off: D in absolute px, legacy ZIP A/B behaviour)


@dataclass
class StereoCfg:
    warp_mode: str = "soft"                  # soft | hard | backward
    splat_sigma: float = 1.8
    splat_radius: int = 2                    # taps = 2r+1
    splat_weight: str = "zweighted"          # zweighted | legacy (ZIP A 0.5+0.5d)
    splat_depth_sharpness: float = 8.0       # beta in w = exp(beta (d-1))
    hole_threshold: float = 0.01
    fill_holes: bool = True
    inpaint_method: str = "telea"            # telea | ns
    inpaint_radius: int = 4
    edge_crop_ratio: float = 0.5             # crop = int(D * ratio) px each side, then resize


@dataclass
class AnaglyphCfg:
    method: str = "dubois"                   # dubois | optimized | gray | color | true
    brightness_boost: float = 1.05
    saturation_boost: float = 1.0


@dataclass
class VideoCfg:
    max_dimension: int = 0  # 0 = preserve the source frame dimensions
    output_codec: str = "mp4v"
    output_fps: Optional[float] = None
    output_suffix: str = "_3d_anaglyph"
    scene_threshold: float = 28.0
    min_scene_frames: int = 12
    max_scenes: int = 12
    transition_frames: int = 12              # linear parameter ramp after a scene cut
    preserve_audio: bool = True


@dataclass
class OutputCfg:
    output_dir: str = "outputs"
    save_depth_map: bool = False
    save_left_right: bool = False


@dataclass
class SmartDepthConfig:
    depth: DepthCfg = field(default_factory=DepthCfg)
    refine: RefineCfg = field(default_factory=RefineCfg)
    disparity: DisparityCfg = field(default_factory=DisparityCfg)
    stereo: StereoCfg = field(default_factory=StereoCfg)
    anaglyph: AnaglyphCfg = field(default_factory=AnaglyphCfg)
    video: VideoCfg = field(default_factory=VideoCfg)
    output: OutputCfg = field(default_factory=OutputCfg)
    device: str = "auto"

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SmartDepthConfig":
        cfg = cls()
        for sec in fields(cls):
            if sec.name == "device":
                if "device" in d:
                    cfg.device = str(d["device"])
                continue
            sub = getattr(cfg, sec.name)
            for k, v in (d.get(sec.name) or {}).items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
                else:
                    logger.warning("Unknown config key ignored: %s.%s", sec.name, k)
        cfg.validate()
        return cfg

    def clone(self) -> "SmartDepthConfig":
        return copy.deepcopy(self)

    # ---- path access -------------------------------------------------------
    def get(self, path: str) -> Any:
        if path == "device":
            return self.device
        sec, key = path.split(".")
        return getattr(getattr(self, sec), key)

    def set(self, path: str, value: Any) -> None:
        if path == "device":
            self.device = value
            return
        sec, key = path.split(".")
        sub = getattr(self, sec)
        if not hasattr(sub, key):
            raise KeyError(path)
        setattr(sub, key, value)

    def with_overrides(self, overrides: Optional[Dict[str, Any]] = None, **kw) -> "SmartDepthConfig":
        out = self.clone()
        for k, v in {**(overrides or {}), **{k.replace("__", "."): v for k, v in kw.items()}}.items():
            out.set(k, v)
        out.validate()
        return out

    # ---- validation --------------------------------------------------------
    def validate(self) -> List[str]:
        """Clamp to PARAM_SPECS ranges and fix kernel parity. Returns list of fixes."""
        notes: List[str] = []
        for path, spec in PARAM_SPECS.items():
            try:
                v = self.get(path)
            except Exception:
                continue
            if isinstance(v, bool) or v is None or spec.get("min") is None:
                continue
            lo, hi = spec["min"], spec["max"]
            if v < lo or v > hi:
                nv = min(max(v, lo), hi)
                notes.append(f"{path}: {v} -> {nv} (range {lo}..{hi})")
                self.set(path, type(v)(nv) if isinstance(v, int) else nv)
        self.refine.gaussian_kernels = [_odd(int(k)) for k in self.refine.gaussian_kernels if int(k) > 1]
        self.refine.foreground_mask_blur = _odd(int(self.refine.foreground_mask_blur))
        sk = int(self.disparity.smooth_kernel)
        self.disparity.smooth_kernel = 0 if sk <= 1 else _odd(sk)
        if self.stereo.warp_mode not in ("soft", "hard", "backward"):
            notes.append(f"stereo.warp_mode {self.stereo.warp_mode!r} -> 'soft'")
            self.stereo.warp_mode = "soft"
        if self.stereo.splat_weight not in ("zweighted", "legacy"):
            self.stereo.splat_weight = "zweighted"
        for n in notes:
            logger.warning("config clamp: %s", n)
        return notes

    def fingerprint(self) -> str:
        """Short hash of the full configuration - shown in both modes as proof
        that they run the same parameters."""
        s = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha1(s.encode()).hexdigest()[:10]

    # ---- files ---------------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "SmartDepthConfig":
        if path is None:
            path = str(DEFAULT_CONFIG_PATH)
        if not Path(path).exists():
            logger.warning("Config %s not found - using defaults", path)
            return cls()
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        if "depth_postprocess" in raw or ("stereo" in raw and "max_disparity" in raw.get("stereo", {})):
            return cls.from_legacy(raw)
        return cls.from_dict(raw)

    @classmethod
    def from_legacy(cls, raw: Dict[str, Any]) -> "SmartDepthConfig":
        """Read the flat config.yaml used by ZIP A / ZIP B.
        Dropped (never read by any code): target.*, depth.input_size,
        performance.progress_bar."""
        cfg = cls()
        cfg.disparity.reference_width = 0   # legacy files specify absolute pixels
        st, dp, ad = raw.get("stereo", {}), raw.get("depth_postprocess", {}), raw.get("adaptive_disparity", {})
        cfg.depth.model = raw.get("depth", {}).get("model", cfg.depth.model)
        cfg.depth.half_precision = raw.get("depth", {}).get("half_precision", True)
        m = {"max_disparity": "max_disparity", "convergence": "convergence"}
        for k in m:
            if k in st:
                setattr(cfg.disparity, k, st[k])
        for k, tgt in (("warp_mode", "warp_mode"), ("soft_warp_sigma", "splat_sigma"),
                       ("inpaint_method", "inpaint_method"), ("inpaint_radius", "inpaint_radius"),
                       ("edge_crop_ratio", "edge_crop_ratio")):
            if k in st:
                setattr(cfg.stereo, tgt, st[k])
        for k, tgt in (("bilateral_d", "bilateral_d"), ("bilateral_sigma_color", "bilateral_sigma_color"),
                       ("bilateral_sigma_space", "bilateral_sigma_space"), ("contrast_gamma", "depth_gamma"),
                       ("foreground_boost", "foreground_boost"), ("temporal_alpha", "temporal_alpha"),
                       ("temporal_enabled", "temporal_enabled")):
            if k in dp:
                setattr(cfg.refine, tgt, dp[k])
        ks = [dp.get(f"gaussian_blur_{i}") for i in (1, 2, 3)]
        if all(ks):
            cfg.refine.gaussian_kernels = ks
        if ad:  # ZIP B
            cfg.disparity.log_weight = ad.get("alpha", cfg.disparity.log_weight)
            cfg.disparity.log_k = ad.get("log_k", cfg.disparity.log_k)
            cfg.disparity.exponent = ad.get("gamma", cfg.disparity.exponent)
            cfg.disparity.max_disparity = ad.get("max_disparity", cfg.disparity.max_disparity)
            cfg.disparity.convergence = ad.get("convergence", cfg.disparity.convergence)
        cfg.anaglyph.method = raw.get("anaglyph", {}).get("method", "dubois")
        cfg.anaglyph.brightness_boost = raw.get("anaglyph", {}).get("brightness_boost", 1.05)
        cfg.anaglyph.saturation_boost = raw.get("anaglyph", {}).get("saturation_boost", 1.0)
        v = raw.get("video", {})
        for k in ("max_dimension", "output_codec", "output_fps", "output_suffix"):
            if k in v:
                setattr(cfg.video, k, v[k])
        o = raw.get("output", {})
        for k in ("output_dir", "save_depth_map", "save_left_right"):
            if k in o:
                setattr(cfg.output, k, o[k])
        cfg.device = raw.get("performance", {}).get("device", "auto")
        cfg.validate()
        return cfg


def _odd(n: int) -> int:
    n = int(n)
    return n if n % 2 == 1 else n + 1


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

# --------------------------------------------------------------------------
# Parameter specs (ranges / labels / help) - used by validation + UIs
# --------------------------------------------------------------------------
def _s(label, lo, hi, step, help=""):
    return dict(label=label, min=lo, max=hi, step=step, help=help)


PARAM_SPECS: Dict[str, Dict[str, Any]] = {
    "disparity.max_disparity": _s("Disparity strength D (px)", 4, 120, 1, "Maximum parallax between the two eyes in pixels."),
    "disparity.convergence": _s("Convergence c", 0.05, 0.95, 0.01, "Depth value that lands on the screen plane (zero disparity)."),
    "disparity.exponent": _s("Disparity exponent g", 0.3, 2.0, 0.01, "Power-law exponent of F(x)."),
    "disparity.log_weight": _s("Log/Power blend a", 0.0, 1.0, 0.05, "0 = pure power law (ZIP A), 1 = pure log."),
    "disparity.log_k": _s("Log steepness k", 0.1, 8.0, 0.1, "Higher = stronger foreground pop, compressed background."),
    "disparity.smooth_kernel": _s("Disparity smoothing (px kernel)", 0, 31, 2, "Gaussian on the disparity map. 0 = off."),
    "disparity.eye_balance": _s("Stereo balance b", -0.5, 0.5, 0.05, "Shift the parallax between eyes (0 = symmetric)."),
    "disparity.reference_width": _s("Disparity reference width (px, 0=off)", 0, 8192, 16, "D is specified at this width; preview and render stay identical in relative terms."),
    "refine.depth_gamma": _s("Depth contrast gamma", 0.4, 2.5, 0.05, "Applied after renormalisation."),
    "refine.foreground_boost": _s("Foreground enhancement", 1.0, 1.6, 0.02, "1.0 = off."),
    "refine.foreground_percentile": _s("Foreground percentile", 50, 95, 1),
    "refine.temporal_alpha": _s("Temporal stability alpha", 0.0, 0.98, 0.01, "EMA weight of the previous frame."),
    "refine.bilateral_d": _s("Bilateral diameter", 1, 51, 2),
    "refine.sharpen_amount": _s("Depth edge sharpen", 0.0, 2.0, 0.1),
    "refine.sharpen_sigma": _s("Unsharp sigma", 0.5, 8.0, 0.5),
    "refine.bilateral_sigma_color": _s("Bilateral sigma (range)", 1, 400, 1, "Depth-difference width (0-255). Large = weak edge preservation."),
    "refine.bilateral_sigma_space": _s("Bilateral sigma (space)", 1, 400, 1),
    "refine.guided_radius": _s("Guided filter radius", 1, 40, 1),
    "refine.guided_eps": _s("Guided filter eps", 0.001, 0.2, 0.001),
    "refine.foreground_mask_blur": _s("Foreground mask blur (px)", 3, 151, 2),
    "stereo.splat_sigma": _s("Splat sigma (px)", 0.3, 4.0, 0.1),
    "stereo.splat_depth_sharpness": _s("Splat depth sharpness beta", 0.0, 24.0, 0.5),
    "stereo.inpaint_radius": _s("Inpaint radius", 1, 15, 1),
    "stereo.splat_radius": _s("Splat radius (taps = 2r+1)", 1, 5, 1),
    "stereo.hole_threshold": _s("Hole threshold tau", 0.0005, 0.5, 0.0005, "Coverage below this = hole (inpainted)."),
    "stereo.edge_crop_ratio": _s("Edge crop ratio", 0.0, 1.0, 0.05, "crop = D * ratio px per side, then rescale."),
    "anaglyph.brightness_boost": _s("Brightness", 0.6, 1.6, 0.05),
    "anaglyph.saturation_boost": _s("Saturation", 0.0, 2.0, 0.05),
    "video.max_dimension": _s("Max frame dimension (px, 0 = original)", 0, 8192, 16),
    "video.transition_frames": _s("Scene transition frames", 0, 120, 1),
}

CHOICES = {
    "stereo.warp_mode": ["soft", "hard", "backward"],
    "stereo.splat_weight": ["zweighted", "legacy"],
    "stereo.inpaint_method": ["telea", "ns"],
    "anaglyph.method": ["dubois", "optimized", "gray", "color", "true"],
    "depth.model": ["depth-anything-v2-small", "depth-anything-v2-base",
                    "depth-anything-v2-large", "pseudo"],
}


def load_config(path: Optional[str] = None) -> SmartDepthConfig:
    return SmartDepthConfig.load(path)

"""
Presets - ONE table each, expressed as config overrides (path -> value).

STUDIO_PRESETS  : creative "looks" (ZIP B studio.py PRESETS)
SCENE_BASELINES : starting point per detected scene type (ZIP B adaptive_disparity.SCENE_PARAMS)
BLUR_LEVELS     : depth-smoothing level -> Gaussian cascade (ZIP B main.BLUR_LEVELS; ZIP B's studio.py used a
                  different, incompatible mapping; level 4 is ZIP A's tuned 101/61/31)
REFINE_MODES    : "smooth" (ZIP A) vs "edge_preserving" (ZIP B)
"""
from typing import Dict, List, Optional

BLUR_LEVELS: Dict[int, List[int]] = {
    0: [], 1: [41, 21, 11], 2: [61, 41, 21], 3: [81, 51, 31], 4: [101, 61, 31], 5: [121, 81, 51], 6: [151, 101, 61],
}


def level_to_kernels(level: int) -> List[int]:
    return list(BLUR_LEVELS[max(0, min(6, int(level)))])


def kernels_to_level(kernels) -> Optional[int]:
    for k, v in BLUR_LEVELS.items():
        if list(kernels) == v:
            return k
    return None


def _p(disp, conv, logk, gamma, alpha, blur, method, bright) -> Dict:
    return {"disparity.max_disparity": disp, "disparity.convergence": conv, "disparity.log_k": logk,
            "disparity.exponent": gamma, "disparity.log_weight": alpha,
            "refine.gaussian_kernels": level_to_kernels(blur),
            "anaglyph.method": method, "anaglyph.brightness_boost": bright}


STUDIO_PRESETS: Dict[str, Dict] = {
    "Research default (v3-tuned)": {},      # = config.yaml
    "Auto-balanced": _p(42, 0.42, 2.5, 0.82, 0.60, 2, "dubois", 1.05),
    "Portrait": _p(38, 0.43, 3.0, 0.78, 0.68, 2, "dubois", 1.08),
    "Landscape": _p(46, 0.37, 2.0, 0.85, 0.52, 3, "dubois", 1.05),
    "Indoor": _p(40, 0.41, 2.5, 0.80, 0.62, 2, "dubois", 1.10),
    "Action": _p(38, 0.40, 2.2, 0.82, 0.58, 2, "dubois", 1.05),
    "Dramatic": _p(54, 0.34, 4.0, 0.72, 0.75, 3, "dubois", 1.10),
    "Subtle": _p(26, 0.46, 1.8, 0.88, 0.45, 2, "dubois", 1.05),
    "Classic B&W": _p(42, 0.42, 2.5, 0.82, 0.60, 2, "gray", 1.15),
    "Max pop-out": _p(62, 0.30, 5.0, 0.68, 0.80, 3, "dubois", 1.12),
}

SCENE_BASELINES: Dict[str, Dict] = {  # alpha, log_k, gamma, max_disparity, convergence
    "closeup":   dict(alpha=0.70, log_k=2.0, gamma=0.80, max_disparity=28, convergence=0.42, note="Very gentle, close subjects"),
    "portrait":  dict(alpha=0.65, log_k=2.0, gamma=0.80, max_disparity=25, convergence=0.40, note="Face forward, comfortable"),
    "indoor":    dict(alpha=0.60, log_k=2.0, gamma=0.82, max_disparity=28, convergence=0.40, note="Medium pop, natural"),
    "outdoor":   dict(alpha=0.55, log_k=2.0, gamma=0.85, max_disparity=25, convergence=0.38, note="Balanced outdoor feel"),
    "landscape": dict(alpha=0.50, log_k=1.8, gamma=0.88, max_disparity=28, convergence=0.35, note="Wide scene, cinematic depth"),
    "action":    dict(alpha=0.55, log_k=2.0, gamma=0.82, max_disparity=28, convergence=0.38, note="Stable, no motion sickness"),
    "general":   dict(alpha=0.60, log_k=2.0, gamma=0.82, max_disparity=28, convergence=0.40, note="Safe universal default"),
}

REFINE_MODES: Dict[str, Dict] = {
    "smooth (ZIP A: CGI-smooth depth)": {
        "refine.bilateral": True, "refine.bilateral_d": 25, "refine.bilateral_sigma_color": 200.0,
        "refine.bilateral_sigma_space": 200.0, "refine.guided": False, "refine.sharpen_amount": 0.0,
        "refine.gaussian_kernels": [101, 61, 31], "refine.foreground_boost": 1.1},
    "edge-preserving (ZIP B: sharp boundaries)": {
        "refine.bilateral": True, "refine.bilateral_d": 5, "refine.bilateral_sigma_color": 50.0,
        "refine.bilateral_sigma_space": 50.0, "refine.guided": True, "refine.guided_radius": 8,
        "refine.guided_eps": 0.02, "refine.sharpen_amount": 0.8, "refine.sharpen_sigma": 2.0,
        "refine.gaussian_kernels": [21], "refine.foreground_boost": 1.0},
}

SCENE_TYPES: List[str] = list(SCENE_BASELINES.keys())


def baseline_overrides(scene: str) -> Dict:
    p = SCENE_BASELINES.get(scene, SCENE_BASELINES["general"])
    return {"disparity.log_weight": p["alpha"], "disparity.log_k": p["log_k"], "disparity.exponent": p["gamma"],
            "disparity.max_disparity": p["max_disparity"], "disparity.convergence": p["convergence"]}

"""
SmartCalibrator - recommends parameters for a scene. Output is a dict of config overrides plus a list of
human-readable `notes` that say exactly which measurement moved which parameter.

These are HAND-TUNED RULES (ZIP B), not a learned model. The user can always override every value.
Fixes vs ZIP B: (1) the texture-based Gaussian kernels it computed were never applied by its smoother - now they are;
(2) the final clip(30,50) on max_disparity discarded the 25-28 px scene baselines - bounds are now [20,56];
(3) subject position uses the depth map when one is available.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..presets import baseline_overrides
from . import analyzer
from .reference import heuristic_overrides


@dataclass
class CalibrationResult:
    overrides: Dict
    scene_type: str
    profile: Dict
    notes: List[str] = field(default_factory=list)

    def report(self) -> str:
        o = self.overrides
        lines = [f"scene type  : {self.scene_type}  (rule-based, heuristic)"]
        img = self.profile.get("image", {})
        lines.append("image stats : " + ", ".join(f"{k}={img[k]}" for k in ("contrast", "texture", "brightness", "motion") if k in img))
        if "depth" in self.profile:
            d = self.profile["depth"]
            lines.append("depth stats : " + ", ".join(f"{k}={d[k]}" for k in
                         ("foreground_ratio", "fg_bg_separation", "depth_entropy_norm", "subject_position") if k in d))
        lines.append("recommended : " + ", ".join(f"{k.split('.')[-1]}={v}" for k, v in o.items()))
        lines += ["  - " + n for n in self.notes]
        return "\n".join(lines)


class SmartCalibrator:
    def __init__(self, estimator=None):
        self.estimator = estimator

    def calibrate(self, frames: List[np.ndarray], scene_type: Optional[str] = None,
                  reference_fp: Optional[Dict] = None, depths: Optional[List[np.ndarray]] = None) -> CalibrationResult:
        if depths is None and self.estimator is not None:
            depths = [self.estimator.estimate(f) for f in frames[:3]]
        prof = analyzer.analyze(frames, depths)
        img = prof["image"]
        scene = scene_type or img["scene_type"]
        o = baseline_overrides(scene)
        notes = [f"baseline '{scene}': D={o['disparity.max_disparity']} c={o['disparity.convergence']} k={o['disparity.log_k']}"]

        # --- fine tune (ZIP B rules)
        c = float(np.clip((img["contrast"] - 40) / 40, -0.15, 0.15))
        t = float(np.clip((img["texture"] - 8) / 20, -0.15, 0.0))
        m = float(np.clip((img["motion"] - 5) / 20, -0.15, 0.0))
        D = int(np.clip(int(o["disparity.max_disparity"] * (1 + c + t + m)), 20, 56))
        notes.append(f"max_disparity {o['disparity.max_disparity']}->{D}: contrast {c:+.2f}, texture {t:+.2f}, motion {m:+.2f}")
        o["disparity.max_disparity"] = D

        subj_y = prof["depth"]["subject_cy"] if "depth" in prof and "subject_cy" in prof["depth"] else img["subject_y_edges"]
        src = "depth" if "depth" in prof and "subject_cy" in prof["depth"] else "edges"
        conv = float(np.clip(o["disparity.convergence"] - (subj_y - 0.5) * 0.12, 0.28, 0.52))
        notes.append(f"convergence {o['disparity.convergence']}->{conv:.3f}: subject y={subj_y:.2f} ({src})")
        o["disparity.convergence"] = round(conv, 3)

        dv = float(np.clip((img["focus_variation"] - 10) / 20, -0.5, 0.5))
        k = round(float(np.clip(o["disparity.log_k"] + dv, 1.0, 6.0)), 2)
        notes.append(f"log_k {o['disparity.log_k']}->{k}: focus variation {img['focus_variation']}")
        o["disparity.log_k"] = k

        if img["brightness"] > 150:
            o["disparity.exponent"] = round(o["disparity.exponent"] * 0.95, 3)
            notes.append("exponent x0.95: bright scene")
        elif img["brightness"] < 70:
            o["disparity.exponent"] = round(o["disparity.exponent"] * 1.05, 3)
            notes.append("exponent x1.05: dark scene")

        # --- smoothing kernels from texture / motion (ZIP B formula)
        tn = float(np.clip((img["texture"] - 2) / 18, 0, 1))
        mn = float(np.clip(img["motion"] / 20, 0, 0.3))
        ks = [int((a + tn * b) * (1 - mn * 0.15)) | 1 for a, b in ((81, 100), (41, 60), (21, 30))]
        o["refine.gaussian_kernels"] = ks
        notes.append(f"gaussian kernels {ks}: texture {img['texture']}, motion {img['motion']}")

        if reference_fp:
            o = heuristic_overrides(reference_fp, o)
            notes.append(f"reference heuristic applied: strength={reference_fp['strength']:.1f} "
                         f"range={reference_fp['range']:.0f} balance={reference_fp['balance']:.1f}")
        return CalibrationResult(o, scene, prof, notes)

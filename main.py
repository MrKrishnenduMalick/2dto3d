#!/usr/bin/env python3
"""
SmartDepth3D command line (headless) - same engine as Studio/Research.

  python main.py photo.jpg                       # config.yaml as-is (reproducible)
  python main.py clip.mp4 --auto                 # SmartCalibrator picks parameters
  python main.py clip.mp4 --per-scene            # detect scenes, calibrate each, ramp between them
  python main.py clip.mp4 --preset Portrait --disparity 40 --blur 4
  python main.py clip.mp4 --reference real3d.mp4 # heuristic reference matching
Merged flags of ZIP A (--disparity --method --convergence --warp --depth-model --device --save-depth)
and ZIP B (--scene --reference --preset --blur --log-k --gamma --alpha --no-auto/--auto --report).
NOTE: ZIP B auto-calibrated by default; here the default is config.yaml as-is (reproducible research runs).
"""
import argparse
import sys
from pathlib import Path

import cv2

from smartdepth3d.app_state import AppState
from smartdepth3d.config import load_config
from smartdepth3d.core.utils import media_kind, setup_logging
from smartdepth3d.presets import SCENE_TYPES, STUDIO_PRESETS, level_to_kernels
from smartdepth3d.studio.calibrator import SmartCalibrator
from smartdepth3d.studio.reference import fingerprint_frames
from smartdepth3d.core.utils import read_image


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("-o", "--output")
    p.add_argument("-c", "--config", default=None)
    p.add_argument("--auto", action="store_true", help="SmartCalibrator on the input")
    p.add_argument("--per-scene", action="store_true", help="video: detect scenes and calibrate each one")
    p.add_argument("--scene", choices=SCENE_TYPES, help="force scene type for calibration")
    p.add_argument("--reference", help="red/cyan anaglyph image/video (heuristic matching)")
    p.add_argument("--preset", choices=list(STUDIO_PRESETS))
    p.add_argument("--disparity", type=float)
    p.add_argument("--convergence", type=float)
    p.add_argument("--exponent", "--gamma", dest="exponent", type=float)
    p.add_argument("--alpha", type=float, help="log/power blend")
    p.add_argument("--log-k", type=float)
    p.add_argument("--blur", type=int, choices=range(0, 7), help="Gaussian cascade level 0-6 (4 = v3-tuned)")
    p.add_argument("--method", choices=["dubois", "optimized", "gray", "color", "true"])
    p.add_argument("--warp", choices=["soft", "hard", "backward"])
    p.add_argument("--depth-model", dest="depth_model",
                   choices=["depth-anything-v2-small", "depth-anything-v2-base", "depth-anything-v2-large", "pseudo"])
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--save-depth", action="store_true")
    p.add_argument("--save-lr", action="store_true", help="also write left/right images (image input)")
    p.add_argument("--report", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main():
    a = parse()
    setup_logging("DEBUG" if a.verbose else "INFO")
    cfg = load_config(a.config)
    ov = dict(STUDIO_PRESETS[a.preset]) if a.preset else {}
    st = AppState(cfg)
    if a.depth_model:
        cfg.depth.model = a.depth_model
    if a.device:
        cfg.device = a.device
    if not Path(a.input).exists():
        print("not found:", a.input)
        return 1
    print(st.load_model(cfg.depth.model))
    st.load_media(a.input)
    cfg = cfg.with_overrides(ov)
    st.cfg = cfg
    if a.auto or a.per_scene or a.reference:
        ref_fp = None
        if a.reference:
            r = a.reference
            fr = [read_image(r)] if media_kind(r) == "image" else None
            if fr is None:
                cap = cv2.VideoCapture(r)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fr = []
                for i in range(8):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * n / 8))
                    ok, f = cap.read()
                    if ok:
                        fr.append(f)
            ref_fp = fingerprint_frames(fr)
        cal = SmartCalibrator(st.estimator)
        frames = st.media.frames if st.media.kind == "video" else st.media.frames * 3
        res = cal.calibrate(frames[:8], a.scene, ref_fp)
        cfg = cfg.with_overrides(res.overrides)
        st.cfg = cfg
        print(res.report())
        if a.per_scene and st.media.kind == "video":
            for s in st.media.scenes:
                st.scene_overrides[s["id"]] = cal.calibrate(st.media.scene_frames[s["id"]], a.scene, ref_fp).overrides
                print(f"scene {s['id'] + 1}: {s['start_sec']}s-{s['end_sec']}s -> D={st.scene_overrides[s['id']]['disparity.max_disparity']}")
    manual = {"disparity.max_disparity": a.disparity, "disparity.convergence": a.convergence,
              "disparity.exponent": a.exponent, "disparity.log_weight": a.alpha, "disparity.log_k": a.log_k,
              "anaglyph.method": a.method, "stereo.warp_mode": a.warp}
    manual = {k: v for k, v in manual.items() if v is not None}
    if a.blur is not None:
        manual["refine.gaussian_kernels"] = level_to_kernels(a.blur)
    cfg = cfg.with_overrides(manual)           # manual flags always win ...
    for ovs in st.scene_overrides.values():    # ... also over per-scene calibration
        for k in manual:
            ovs.pop(k, None)
    if a.save_depth:
        cfg.output.save_depth_map = True
    if a.save_lr:
        cfg.output.save_left_right = True
    st.cfg = cfg
    print(f"config fingerprint {cfg.fingerprint()}  D={cfg.disparity.max_disparity} c={cfg.disparity.convergence}")
    out = st.render(a.per_scene)
    if a.output and out["files"]:
        import shutil
        shutil.move(out["files"][0], a.output)
        if len(out["files"]) > 1 and out["files"][1].endswith(".config.json"):
            shutil.move(out["files"][1], a.output + ".config.json")
            out["files"][1] = a.output + ".config.json"
        out["files"][0] = a.output
    print(out["summary"])
    for f in out["files"]:
        print(" ->", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())

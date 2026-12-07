"""One engine: no second implementation may exist, and both UIs must reach it."""
import ast
import re
from pathlib import Path

import numpy as np
import pytest

from smartdepth3d.app_state import AppState
from smartdepth3d.config import SmartDepthConfig

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "smartdepth3d"


def sources():
    return {p: p.read_text() for p in list(PKG.rglob("*.py")) + [ROOT / "app.py", ROOT / "main.py"]}


def test_single_implementation_of_each_core_function():
    defs = {}
    for p, s in sources().items():
        for n in ast.walk(ast.parse(s)):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                defs.setdefault(n.name, []).append(p.name)
    for core in ("SmartDepthPipeline", "DepthRefiner", "StereoRenderer", "AnaglyphCreator", "DepthEstimator", "soft_splat",
                 "disparity_map", "transfer_curve", "process_video", "detect_scenes"):
        assert len(defs[core]) == 1, (core, defs[core])


def test_ui_modules_never_reimplement_math():
    """Studio/Research UIs may only call the engine: no splat / filter / disparity primitives in them."""
    banned = ["cv2.remap", "cv2.bilateralFilter", "np.bincount", "cv2.inpaint", "np.log1p", "cv2.boxFilter"]
    for name in ("studio/ui.py", "research/ui.py", "research/graphs.py", "research/surface.py", "app.py", "main.py"):
        s = (ROOT / name if name.endswith(("app.py", "main.py")) else PKG / name).read_text()
        for b in banned:
            assert b not in s, (name, b)


def test_every_core_parameter_is_read_by_the_engine():
    """No dead config fields (ZIP B had dead sliders)."""
    cfg = SmartDepthConfig()
    core_src = "".join(p.read_text() for p in (PKG / "core").glob("*.py"))
    ignore = {"video.output_codec"}
    for sec in ("depth", "refine", "disparity", "stereo", "anaglyph", "video"):
        for k in vars(getattr(cfg, sec)):
            if f"{sec}.{k}" in ignore:
                continue
            if sec == "video" and k in ("scene_threshold", "min_scene_frames", "max_scenes"):
                continue      # read by app_state.load_media -> detect_scenes
            assert re.search(rf"\b{k}\b", core_src + (PKG / "app_state.py").read_text()), f"{sec}.{k} is never read"


def test_studio_and_research_share_state_and_engine(two_scene_video, tmp_path):
    import app
    st = AppState(SmartDepthConfig(), 320)
    st.load_model("pseudo")
    st.load_media(two_scene_video)
    demo = app.build_app(st)
    assert demo is not None
    # a Studio-side change is what Research (and export) will execute
    st.cfg = st.cfg.with_overrides({"disparity.max_disparity": 51})
    r_studio = st.preview(0, st.cfg)
    r_research = st.run_frame(st.media.frames[0], st.cfg)
    assert np.array_equal(r_studio.anaglyph, r_research.anaglyph)
    assert r_research.config["disparity"]["max_disparity"] == 51
    # exported video carries the same fingerprint
    st.cfg.output.output_dir = str(tmp_path)
    out = st.render(False)
    assert st.cfg.fingerprint() in out["summary"]


def test_video_frame_equals_preview_pipeline(two_scene_video, tmp_path):
    """Video path and preview path call the same pipeline: with temporal off, frame 0 is identical."""
    import cv2
    from smartdepth3d.core.depth_estimator import DepthEstimator
    from smartdepth3d.core.pipeline import SmartDepthPipeline
    from smartdepth3d.core.video import process_video
    cfg = SmartDepthConfig()
    cfg.refine.temporal_enabled = False
    cfg.video.preserve_audio = False
    cfg.video.output_codec = "mp4v"
    est = DepthEstimator("pseudo")
    out = str(tmp_path / "v.mp4")
    process_video(two_scene_video, out, cfg, est, max_frames=2)
    cap = cv2.VideoCapture(two_scene_video)
    f0 = cap.read()[1]
    ref = SmartDepthPipeline(cfg, est).run(f0, keep_stages=False).anaglyph
    got = cv2.VideoCapture(out).read()[1]
    assert np.abs(ref.astype(int) - got.astype(int)).mean() < 6      # codec loss only

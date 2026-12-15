import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from smartdepth3d.config import SmartDepthConfig
from smartdepth3d.core.depth_estimator import DepthEstimator
from smartdepth3d.core.scenes import detect_scenes
from smartdepth3d.core.utils import have_ffmpeg, resize_keep_aspect
from smartdepth3d.core.video import blend_configs, process_video


def test_scene_detection_finds_cut(two_scene_video):
    sc = detect_scenes(two_scene_video, min_scene_frames=5)
    assert len(sc) == 2 and sc[1]["start_frame"] == 24 and sc[1]["cut_strength"] > 28


def test_scene_detection_keeps_strongest_cuts(tmp_path):
    p = str(tmp_path / "m.mp4")
    w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 90))
    levels = [20, 120, 60, 200, 20, 255]            # cut strengths 100, 60, 140, 180, 235
    for lv in levels:
        for _ in range(10):
            w.write(np.full((90, 160, 3), lv, np.uint8))
    w.release()
    sc = detect_scenes(p, threshold=28, min_scene_frames=5, max_scenes=3)
    assert len(sc) == 3
    assert sorted(s["start_frame"] for s in sc[1:]) == [40, 50]      # the two strongest cuts survive


def test_blend_configs_interpolates_numeric_only():
    a, b = SmartDepthConfig(), SmartDepthConfig()
    a.disparity.max_disparity, b.disparity.max_disparity = 20, 60
    a.anaglyph.method, b.anaglyph.method = "dubois", "gray"
    m = blend_configs(a, b, 0.5)
    assert m.disparity.max_disparity == pytest.approx(40) and m.anaglyph.method == "gray"


def test_video_roundtrip_scenes_overrides_fps_and_audio(two_scene_video, tmp_path):
    src = str(tmp_path / "audio.mp4")
    if have_ffmpeg():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", two_scene_video, "-f", "lavfi", "-i", "sine=duration=4",
                        "-shortest", "-c:v", "copy", "-c:a", "aac", src])
    else:
        src = two_scene_video
    cfg = SmartDepthConfig()
    cfg.video.min_scene_frames, cfg.video.transition_frames = 5, 4
    sc = detect_scenes(src, min_scene_frames=5)
    out = str(tmp_path / "o.mp4")
    calls = []
    res = process_video(src, out, cfg, DepthEstimator("pseudo"), scenes=sc,
                        scene_overrides={1: {"disparity.max_disparity": 70}}, progress=lambda d, t, m: calls.append(d))
    assert res.frames == 48 and not res.cancelled and calls
    cap = cv2.VideoCapture(out)
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 12) < 0.5 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 48
    meta = json.loads(Path(out + ".config.json").read_text())
    assert meta["scene_overrides"] == {"1": {"disparity.max_disparity": 70}} and len(meta["scenes"]) == 2
    if have_ffmpeg():
        assert res.audio_muxed
        assert "Audio" in subprocess.run(["ffmpeg", "-i", out], capture_output=True, text=True).stderr


def test_scene_override_changes_those_frames_only(two_scene_video, tmp_path):
    cfg = SmartDepthConfig()
    cfg.video.min_scene_frames, cfg.video.transition_frames, cfg.video.preserve_audio = 5, 0, False
    cfg.video.output_codec = "mp4v"
    sc = detect_scenes(two_scene_video, min_scene_frames=5)
    est = DepthEstimator("pseudo")
    a, b = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    process_video(two_scene_video, a, cfg, est, scenes=sc)
    process_video(two_scene_video, b, cfg, est, scenes=sc, scene_overrides={1: {"disparity.max_disparity": 70}})

    def frames(p):
        c = cv2.VideoCapture(p)
        return [c.read()[1].astype(int) for _ in range(48)]
    fa, fb = frames(a), frames(b)
    d = [np.abs(x - y).mean() for x, y in zip(fa, fb)]
    assert max(d[:24]) < 0.5 and min(d[26:]) > 0.3, (max(d[:24]), min(d[26:]))


def test_cancel_stops_and_removes_partial(two_scene_video, tmp_path):
    n = {"i": 0}

    def cancel():
        n["i"] += 1
        return n["i"] > 5
    out = str(tmp_path / "c.mp4")
    res = process_video(two_scene_video, out, SmartDepthConfig(), DepthEstimator("pseudo"), cancel=cancel)
    assert res.cancelled and res.path is None and not Path(out).exists() and not Path(out + ".tmp.mp4").exists()


def test_streaming_memory_is_flat(two_scene_video, tmp_path):
    import tracemalloc
    cfg = SmartDepthConfig()
    cfg.video.preserve_audio = False
    tracemalloc.start()
    process_video(two_scene_video, str(tmp_path / "m.mp4"), cfg, DepthEstimator("pseudo"), max_frames=12)
    _, p12 = tracemalloc.get_traced_memory(); tracemalloc.reset_peak()
    process_video(two_scene_video, str(tmp_path / "m2.mp4"), cfg, DepthEstimator("pseudo"), max_frames=48)
    _, p48 = tracemalloc.get_traced_memory(); tracemalloc.stop()
    assert p48 < p12 * 1.5          # 4x more frames, ~same peak -> frames are not accumulated



def test_resize_keep_aspect_preserves_native_resolution_by_default():
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    preserved, scale = resize_keep_aspect(frame, 0)
    assert preserved.shape == frame.shape
    assert scale == 1.0


def test_resize_keep_aspect_still_honors_explicit_dimension_limit():
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    resized, scale = resize_keep_aspect(frame, 1280)
    assert max(resized.shape[:2]) <= 1280
    assert scale == pytest.approx(0.5)

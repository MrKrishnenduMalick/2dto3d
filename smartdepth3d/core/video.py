"""
Streaming video conversion through SmartDepthPipeline.

* one frame in RAM at a time (no whole-video buffering)
* temporal EMA state reset at every scene cut
* per-scene parameter overrides with a linear ramp (video.transition_frames) after each cut
* cancellation (threading.Event or callable), progress callback
* FPS preserved; audio re-muxed from the source with ffmpeg when available
"""
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from ..config import SmartDepthConfig
from .pipeline import SmartDepthPipeline
from .utils import ensure_dir, have_ffmpeg, resize_keep_aspect

logger = logging.getLogger(__name__)


def blend_configs(a: SmartDepthConfig, b: SmartDepthConfig, t: float) -> SmartDepthConfig:
    """Numeric parameters interpolate a->b (t in 0..1); categorical/bool values switch to b."""
    out = b.clone()
    for sec in ("refine", "disparity", "stereo", "anaglyph"):
        sa, sb, so = getattr(a, sec), getattr(b, sec), getattr(out, sec)
        for k, vb in sb.__dict__.items():
            va = getattr(sa, k)
            if isinstance(vb, bool) or isinstance(vb, str) or vb is None:
                continue
            if isinstance(vb, (int, float)) and isinstance(va, (int, float)):
                v = va + (vb - va) * t
                setattr(so, k, int(round(v)) if isinstance(vb, int) else float(v))
            elif isinstance(vb, list) and isinstance(va, list) and len(va) == len(vb):
                setattr(so, k, [int(round(x + (y - x) * t)) for x, y in zip(va, vb)])
    out.validate()
    return out


@dataclass
class VideoResult:
    path: Optional[str]
    frames: int
    fps: float
    size: tuple
    audio_muxed: bool
    cancelled: bool
    seconds: float


def _has_audio(path: str) -> bool:
    if not have_ffmpeg():
        return False
    r = subprocess.run(["ffmpeg", "-i", path], capture_output=True, text=True)
    return "Audio:" in r.stderr


def process_video(input_path: str, output_path: str, cfg: SmartDepthConfig, estimator,
                  scenes: Optional[List[Dict]] = None, scene_overrides: Optional[Dict[int, Dict]] = None,
                  progress: Optional[Callable[[int, int, str], None]] = None, cancel=None,
                  max_frames: Optional[int] = None, depth_output: Optional[str] = None) -> VideoResult:
    import time
    t0 = time.time()
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    out_fps = cfg.video.output_fps or fps
    ok, first = cap.read()
    if not ok:
        raise RuntimeError("Empty video")
    first = resize_keep_aspect(first, cfg.video.max_dimension)[0]
    H, W = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    ensure_dir(Path(output_path).parent)
    tmp = str(output_path) + ".tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*cfg.video.output_codec)
    writer = cv2.VideoWriter(tmp, fourcc, out_fps, (W, H))
    dwriter = cv2.VideoWriter(depth_output, fourcc, out_fps, (W, H)) if depth_output else None
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer (codec {cfg.video.output_codec})")

    pipe = SmartDepthPipeline(cfg, estimator)
    overrides = scene_overrides or {}
    bounds = [(s["id"], s["start_frame"], s["end_frame"]) for s in (scenes or [])]
    scene_cfg: Dict[int, SmartDepthConfig] = {sid: cfg.with_overrides(overrides.get(sid)) for sid, _, _ in bounds}
    cur_scene, prev_eff, since_cut = None, cfg, 10 ** 9
    idx, cancelled = 0, False

    while True:
        if cancel is not None and (cancel.is_set() if hasattr(cancel, "is_set") else cancel()):
            cancelled = True
            break
        if max_frames and idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize_keep_aspect(frame, cfg.video.max_dimension)[0][:H, :W]
        sid = next((i for i, s, e in bounds if s <= idx < e), None)
        if bounds:
            if sid != cur_scene:
                if cur_scene is not None:
                    pipe.reset()                       # temporal state must not leak across a cut
                    since_cut = 0
                cur_scene = sid
            base = scene_cfg.get(sid, cfg)
            tf = cfg.video.transition_frames
            if since_cut < tf and idx > 0:
                eff = blend_configs(prev_eff, base, (since_cut + 1) / (tf + 1))
            else:
                eff = base
            since_cut += 1
            pipe.set_config(eff)
            prev_eff = eff
        res = pipe.run(frame, keep_stages=False)
        writer.write(res.anaglyph)
        if dwriter is not None:
            dwriter.write(cv2.applyColorMap((res.depth_final * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
        idx += 1
        if progress and (idx % 3 == 0 or idx == total):
            progress(idx, total, f"frame {idx}/{total or '?'}")
    cap.release()
    writer.release()
    if dwriter is not None:
        dwriter.release()
    if cancelled:
        if os.path.exists(tmp):
            os.remove(tmp)
        return VideoResult(None, idx, out_fps, (W, H), False, True, time.time() - t0)

    audio = False
    if have_ffmpeg() and cfg.video.preserve_audio:
        audio = _has_audio(str(input_path))
        cmd = ["ffmpeg", "-y", "-i", tmp, "-i", str(input_path), "-map", "0:v:0", "-map", "1:a:0?",
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-shortest", str(output_path)]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode == 0 and os.path.getsize(output_path) > 1000:
            os.remove(tmp)
        else:
            logger.warning("ffmpeg mux failed, keeping video-only file")
            os.replace(tmp, output_path)
            audio = False
    else:
        os.replace(tmp, output_path)
    cfg_path = str(output_path) + ".config.json"
    import json
    with open(cfg_path, "w") as f:
        json.dump({"config": cfg.to_dict(), "fingerprint": cfg.fingerprint(),
                   "scene_overrides": {str(k): v for k, v in overrides.items()},
                   "scenes": [{k: v for k, v in s.items() if k != "thumbnail"} for s in (scenes or [])]}, f, indent=2)
    return VideoResult(str(output_path), idx, out_fps, (W, H), audio, False, time.time() - t0)

"""
Shared application state - the ONLY place Studio and Research meet.
Both modes hold the same `AppState`: same config object, same depth estimator, same loaded media,
same SmartDepthPipeline class. (Single-user local app: one global state.)
"""
import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from .config import SmartDepthConfig, load_config
from .core.depth_estimator import DepthEstimator
from .core.pipeline import SmartDepthPipeline, StageResult
from .core.scenes import detect_scenes, sample_scene_frames
from .core.utils import (ensure_dir, ensure_readable_video, get_device, media_kind, read_image,
                         resize_keep_aspect)
from .core.video import process_video

logger = logging.getLogger(__name__)


@dataclass
class Media:
    kind: str
    path: str
    name: str
    fps: float = 0.0
    n_frames: int = 1
    size: tuple = (0, 0)
    frames: List[np.ndarray] = field(default_factory=list)       # preview frames (BGR)
    frame_ids: List[int] = field(default_factory=list)
    scenes: List[Dict] = field(default_factory=list)
    scene_frames: Dict[int, List[np.ndarray]] = field(default_factory=dict)


class AppState:
    def __init__(self, cfg: Optional[SmartDepthConfig] = None, preview_max_dim: int = 640):
        self.cfg = cfg or load_config()
        self.preview_max_dim = preview_max_dim
        self.estimator: Optional[DepthEstimator] = None
        self.media: Optional[Media] = None
        self.scene_overrides: Dict[int, Dict] = {}
        self._depth_cache: Dict[str, np.ndarray] = {}
        self.last_result: Optional[StageResult] = None
        self.last_seq: Optional[List[StageResult]] = None
        self.cancel_flag = False

    # ------------------------------------------------------------------ model
    def load_model(self, name: Optional[str] = None) -> str:
        name = name or self.cfg.depth.model
        self.cfg.depth.model = name
        dev = get_device(self.cfg.device)
        self.estimator = DepthEstimator(name, dev, self.cfg.depth.half_precision)
        self._depth_cache.clear()
        t = self.estimator.model_type
        note = "" if self.estimator.is_real_model else "  [WARNING: heuristic pseudo-depth, NOT a depth network]"
        return f"requested '{name}' -> backend '{t}' on {dev}{note}"

    def ensure_estimator(self):
        if self.estimator is None:
            self.load_model()
        return self.estimator

    def raw_depth(self, frame: np.ndarray) -> np.ndarray:
        """Depth only depends on (frame, model) -> cache so sliders never re-run the network."""
        est = self.ensure_estimator()
        key = est.model_type + hashlib.md5(frame.tobytes()).hexdigest()
        if key not in self._depth_cache:
            if len(self._depth_cache) > 64:
                self._depth_cache.pop(next(iter(self._depth_cache)))
            self._depth_cache[key] = est.estimate(frame)
        return self._depth_cache[key]

    # ------------------------------------------------------------------ media
    def load_media(self, path: str) -> Media:
        kind = media_kind(path)
        if kind == "unknown":
            raise ValueError(f"Unsupported file type: {Path(path).suffix}")
        self.scene_overrides = {}
        if kind == "image":
            img = resize_keep_aspect(read_image(path), self.preview_max_dim)[0]
            full = read_image(path)
            self.media = Media("image", path, Path(path).name, 0, 1, (full.shape[1], full.shape[0]), [img], [0])
            return self.media
        vpath = ensure_readable_video(path)
        cap = cv2.VideoCapture(vpath)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        size = (int(cap.get(3)), int(cap.get(4)))
        frames, ids = [], []
        for i in range(12):
            fid = int(i * total / 12)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, f = cap.read()
            if ok:
                frames.append(resize_keep_aspect(f, self.preview_max_dim)[0])
                ids.append(fid)
        cap.release()
        if not frames:
            raise RuntimeError("No decodable frames")
        v = self.cfg.video
        scenes = detect_scenes(vpath, v.scene_threshold, v.min_scene_frames, v.max_scenes)
        sf = {s["id"]: sample_scene_frames(vpath, s, 3, self.preview_max_dim) for s in scenes}
        self.media = Media("video", vpath, Path(path).name, fps, total, size, frames, ids, scenes, sf)
        return self.media

    # ------------------------------------------------------------------ run
    def effective_cfg(self, scene_id: Optional[int] = None, cfg: Optional[SmartDepthConfig] = None) -> SmartDepthConfig:
        base = cfg or self.cfg
        if scene_id is not None and scene_id in self.scene_overrides:
            return base.with_overrides(self.scene_overrides[scene_id])
        return base

    def run_frame(self, frame: np.ndarray, cfg: Optional[SmartDepthConfig] = None) -> StageResult:
        """Stateless single-frame run (fresh temporal state) through the ONE engine."""
        cfg = cfg or self.cfg
        pipe = SmartDepthPipeline(cfg, self.ensure_estimator())
        res = pipe.run(frame, raw_depth=self.raw_depth(frame))
        self.last_result = res
        return res

    def preview(self, idx: int = 0, cfg: Optional[SmartDepthConfig] = None) -> StageResult:
        m = self.media
        if m is None:
            raise RuntimeError("Load an image or video first")
        return self.run_frame(m.frames[max(0, min(int(idx), len(m.frames) - 1))], cfg)

    def load_clip(self, start_frame: int = 0, n: int = 8) -> List[np.ndarray]:
        """n CONSECUTIVE frames of the loaded video (needed for temporal analysis). Image -> 1 frame."""
        m = self.media
        if m is None:
            raise RuntimeError("Load media first")
        if m.kind == "image":
            return [m.frames[0]]
        cap = cv2.VideoCapture(m.path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start_frame)))
        out = []
        for _ in range(int(n)):
            ok, f = cap.read()
            if not ok:
                break
            out.append(resize_keep_aspect(f, self.preview_max_dim)[0])
        cap.release()
        return out

    def run_sequence(self, frames: List[np.ndarray], cfg: Optional[SmartDepthConfig] = None) -> List[StageResult]:
        """Sequential run WITH temporal state (for temporal-stability analysis)."""
        cfg = cfg or self.cfg
        pipe = SmartDepthPipeline(cfg, self.ensure_estimator())
        out = [pipe.run(f, raw_depth=self.raw_depth(f)) for f in frames]
        self.last_seq = out
        return out

    # ------------------------------------------------------------------ export
    def render(self, use_scenes: bool, progress: Optional[Callable] = None, cancel=None) -> Dict:
        m = self.media
        if m is None:
            raise RuntimeError("Load media first")
        cfg = self.cfg
        out_dir = ensure_dir(cfg.output.output_dir)
        stem = Path(m.name).stem
        files: List[str] = []
        if m.kind == "image":
            img = read_image(m.path)
            img = resize_keep_aspect(img, cfg.video.max_dimension)[0]
            pipe = SmartDepthPipeline(cfg, self.ensure_estimator())
            r = pipe.run(img, keep_stages=False)
            p = str(out_dir / f"{stem}{cfg.video.output_suffix}.png")
            cv2.imwrite(p, r.anaglyph)
            files.append(p)
            if cfg.output.save_left_right:
                for tag, im in (("left", r.left), ("right", r.right)):
                    q = str(out_dir / f"{stem}_{tag}.png")
                    cv2.imwrite(q, im)
                    files.append(q)
            if cfg.output.save_depth_map:
                q = str(out_dir / f"{stem}_depth.png")
                cv2.imwrite(q, cv2.applyColorMap((r.depth_final * 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
                files.append(q)
            import json
            with open(p + ".config.json", "w") as f:
                json.dump({"config": cfg.to_dict(), "fingerprint": cfg.fingerprint(), "timings": r.timings}, f, indent=2)
            files.append(p + ".config.json")
            return {"files": files, "summary": f"image rendered in {r.timings['total']:.1f}s | config {cfg.fingerprint()}"}
        suffix = "_3d_scenes" if use_scenes else cfg.video.output_suffix
        p = str(out_dir / f"{stem}{suffix}.mp4")
        dpath = str(out_dir / f"{stem}_depth.mp4") if cfg.output.save_depth_map else None
        vr = process_video(m.path, p, cfg, self.ensure_estimator(),
                           scenes=m.scenes if use_scenes else None,
                           scene_overrides=self.scene_overrides if use_scenes else None,
                           progress=progress, cancel=cancel, depth_output=dpath)
        if vr.cancelled:
            return {"files": [], "summary": f"cancelled after {vr.frames} frames"}
        files = [vr.path, vr.path + ".config.json"] + ([dpath] if dpath else [])
        return {"files": files, "summary": f"{vr.frames} frames @ {vr.fps:.2f} fps, {vr.size[0]}x{vr.size[1]}, "
                                           f"audio {'kept' if vr.audio_muxed else 'none'}, {vr.seconds:.0f}s | config {cfg.fingerprint()}"}

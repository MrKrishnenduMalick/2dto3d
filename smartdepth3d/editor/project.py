"""Non-destructive, serializable timeline/project model for SmartDepth3D.

Times are seconds on the project timeline. Source in/out points are seconds in
media. This module deliberately contains no UI or codec assumptions, so both
Windows and Colab frontends can use the same edit decisions.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class ProjectError(ValueError):
    """Raised when an edit would make the project invalid."""


def _id() -> str:
    return uuid.uuid4().hex[:12]


def _finite_nonnegative(value: float, label: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ProjectError(f"{label} must be a finite, non-negative number")
    return value


@dataclass
class Clip:
    media_path: str
    timeline_start: float = 0.0
    source_in: float = 0.0
    source_out: float | None = None
    track_id: str = "video-1"
    kind: str = "video"
    id: str = field(default_factory=_id)
    name: str = ""
    effects: list[dict[str, Any]] = field(default_factory=list)
    keyframes: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    volume: float = 1.0
    muted: bool = False
    speed: float = 1.0
    opacity: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.timeline_start = _finite_nonnegative(self.timeline_start, "timeline_start")
        self.source_in = _finite_nonnegative(self.source_in, "source_in")
        if self.source_out is not None:
            self.source_out = _finite_nonnegative(self.source_out, "source_out")
            if self.source_out <= self.source_in:
                raise ProjectError("source_out must be greater than source_in")
        if not self.media_path:
            raise ProjectError("media_path cannot be empty")
        if self.kind not in {"video", "audio", "image", "title"}:
            raise ProjectError(f"Unsupported clip kind: {self.kind}")
        if not math.isfinite(float(self.speed)) or self.speed <= 0:
            raise ProjectError("speed must be greater than zero")
        if not 0 <= float(self.opacity) <= 1:
            raise ProjectError("opacity must be between 0 and 1")
        if float(self.volume) < 0 or not math.isfinite(float(self.volume)):
            raise ProjectError("volume must be finite and non-negative")

    @property
    def source_duration(self) -> float | None:
        return None if self.source_out is None else self.source_out - self.source_in

    @property
    def duration(self) -> float | None:
        d = self.source_duration
        return None if d is None else d / self.speed

    @property
    def timeline_end(self) -> float | None:
        d = self.duration
        return None if d is None else self.timeline_start + d

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Clip":
        return cls(**data)


@dataclass
class Track:
    name: str
    kind: str = "video"
    id: str = field(default_factory=_id)
    muted: bool = False
    solo: bool = False
    locked: bool = False
    visible: bool = True
    clips: list[Clip] = field(default_factory=list)

    def __post_init__(self):
        if self.kind not in {"video", "audio", "overlay"}:
            raise ProjectError(f"Unsupported track kind: {self.kind}")
        for clip in self.clips:
            clip.track_id = self.id

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Track":
        d = dict(data)
        d["clips"] = [Clip.from_dict(c) for c in d.get("clips", [])]
        return cls(**d)


class TimelineProject:
    """Mutable timeline with snapshot undo/redo and atomic project persistence."""
    def __init__(self, name: str = "Untitled", width: int = 1920, height: int = 1080,
                 fps: float = 30.0, tracks: list[Track] | None = None):
        if width <= 0 or height <= 0 or fps <= 0:
            raise ProjectError("Project dimensions and frame rate must be positive")
        self.name, self.width, self.height, self.fps = name, int(width), int(height), float(fps)
        self.tracks = tracks or [Track("Video 1", "video", id="video-1"), Track("Overlay 1", "overlay", id="overlay-1"), Track("Audio 1", "audio", id="audio-1")]
        self.settings: dict[str, Any] = {}
        self.research: dict[str, Any] = {}
        self._undo: list[dict[str, Any]] = []
        self._redo: list[dict[str, Any]] = []
        self._path: str | None = None
        self._validate()

    def _snapshot(self) -> dict[str, Any]:
        return self.to_dict()

    def _record(self):
        self._undo.append(self._snapshot())
        if len(self._undo) > 100:
            self._undo.pop(0)
        self._redo.clear()

    def _validate(self):
        ids = [t.id for t in self.tracks]
        if len(ids) != len(set(ids)):
            raise ProjectError("Track IDs must be unique")
        clip_ids = []
        for track in self.tracks:
            for clip in track.clips:
                if clip.track_id != track.id:
                    clip.track_id = track.id
                clip_ids.append(clip.id)
        if len(clip_ids) != len(set(clip_ids)):
            raise ProjectError("Clip IDs must be unique")

    def get_track(self, track_id: str) -> Track:
        for track in self.tracks:
            if track.id == track_id:
                return track
        raise ProjectError(f"Track not found: {track_id}")

    def find_clip(self, clip_id: str) -> tuple[Track, Clip]:
        for track in self.tracks:
            for clip in track.clips:
                if clip.id == clip_id:
                    return track, clip
        raise ProjectError(f"Clip not found: {clip_id}")

    def add_track(self, name: str, kind: str = "video") -> Track:
        self._record()
        track = Track(name, kind)
        self.tracks.append(track)
        return track

    def add_clip(self, clip: Clip) -> Clip:
        track = self.get_track(clip.track_id)
        if track.locked:
            raise ProjectError("Cannot edit a locked track")
        if track.kind == "audio" and clip.kind != "audio":
            raise ProjectError("Only audio clips can be placed on an audio track")
        if track.kind in {"video", "overlay"} and clip.kind == "audio":
            raise ProjectError("Audio clips must be placed on an audio track")
        self._record()
        track.clips.append(clip)
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))
        self._validate()
        return clip

    def insert_clip(self, clip: Clip) -> Clip:
        """Insert a clip at its timeline_start and shift later clips on that track."""
        track = self.get_track(clip.track_id)
        if track.locked:
            raise ProjectError("Cannot insert into a locked track")
        if clip.duration is None:
            raise ProjectError("Inserted clips must have a known duration")
        if track.kind == "audio" and clip.kind != "audio":
            raise ProjectError("Only audio clips can be placed on an audio track")
        if track.kind in {"video", "overlay"} and clip.kind == "audio":
            raise ProjectError("Audio clips must be placed on an audio track")
        start, duration = clip.timeline_start, clip.duration
        if any(c.timeline_start < start < (c.timeline_end or c.timeline_start) for c in track.clips):
            raise ProjectError("Insertion point falls inside an existing clip; split it first")
        self._record()
        for existing in track.clips:
            if existing.timeline_start >= start:
                existing.timeline_start += duration
        track.clips.append(clip)
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))
        self._validate()
        return clip

    def move_clip(self, clip_id: str, start: float, track_id: str | None = None):
        start = _finite_nonnegative(start, "start")
        old_track, clip = self.find_clip(clip_id)
        target = self.get_track(track_id) if track_id else old_track
        if old_track.locked or target.locked:
            raise ProjectError("Cannot move clips to or from a locked track")
        if target.kind == "audio" and clip.kind != "audio":
            raise ProjectError("Only audio clips can be placed on an audio track")
        if target.kind in {"video", "overlay"} and clip.kind == "audio":
            raise ProjectError("Audio clips must be placed on an audio track")
        self._record()
        old_track.clips.remove(clip)
        clip.timeline_start, clip.track_id = start, target.id
        target.clips.append(clip)
        target.clips.sort(key=lambda c: (c.timeline_start, c.id))

    def trim_clip(self, clip_id: str, *, source_in: float | None = None,
                  source_out: float | None = None, timeline_start: float | None = None):
        track, clip = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot trim a clip on a locked track")
        new_in = clip.source_in if source_in is None else _finite_nonnegative(source_in, "source_in")
        new_out = clip.source_out if source_out is None else _finite_nonnegative(source_out, "source_out")
        if new_out is not None and new_out <= new_in:
            raise ProjectError("Trimmed source_out must be greater than source_in")
        start = clip.timeline_start if timeline_start is None else _finite_nonnegative(timeline_start, "timeline_start")
        self._record()
        clip.source_in, clip.source_out, clip.timeline_start = new_in, new_out, start

    def split_clip(self, clip_id: str, at_timeline: float) -> tuple[Clip, Clip]:
        track, clip = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot split a clip on a locked track")
        if clip.duration is None:
            raise ProjectError("Set source_out before splitting a clip with unknown duration")
        at = float(at_timeline)
        if not clip.timeline_start < at < clip.timeline_end:
            raise ProjectError("Split point must be inside the clip")
        self._record()
        source_split = clip.source_in + (at - clip.timeline_start) * clip.speed
        right = copy.deepcopy(clip)
        right.id = _id()
        right.name = (clip.name or Path(clip.media_path).name) + " (split)"
        right.source_in, right.timeline_start = source_split, at
        clip.source_out = source_split
        track.clips.append(right)
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))
        return clip, right

    def replace_clip(self, clip_id: str, replacement: Clip) -> Clip:
        """Replace a clip's media/settings while preserving its timeline position and ID."""
        track, current = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot replace a clip on a locked track")
        if replacement.kind == "audio" and track.kind != "audio":
            raise ProjectError("Audio clips must be placed on an audio track")
        if replacement.kind != "audio" and track.kind == "audio":
            raise ProjectError("Only audio clips can be placed on an audio tracks")
        self._record()
        replacement.id = current.id
        replacement.track_id = track.id
        replacement.timeline_start = current.timeline_start
        track.clips[track.clips.index(current)] = replacement
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))
        self._validate()
        return replacement

    def duplicate_clip(self, clip_id: str, offset: float | None = None) -> Clip:
        track, clip = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot duplicate a clip on a locked track")
        self._record()
        duplicate = copy.deepcopy(clip)
        duplicate.id = _id()
        duplicate.timeline_start = clip.timeline_end if offset is None and clip.timeline_end is not None else clip.timeline_start + float(offset or 0)
        duplicate.name = (clip.name or Path(clip.media_path).name) + " copy"
        track.clips.append(duplicate)
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))
        return duplicate

    def delete_clip(self, clip_id: str):
        track, clip = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot delete a clip on a locked track")
        self._record()
        track.clips.remove(clip)

    def ripple_delete(self, clip_id: str):
        """Delete a clip and close the gap on its track, preserving later clip order."""
        track, clip = self.find_clip(clip_id)
        if track.locked:
            raise ProjectError("Cannot ripple-delete from a locked track")
        if clip.duration is None:
            raise ProjectError("Cannot ripple-delete a clip with unknown duration")
        self._record()
        start, duration = clip.timeline_start, clip.duration
        track.clips.remove(clip)
        for later in track.clips:
            if later.timeline_start >= start + duration - 1e-9:
                later.timeline_start = max(0.0, later.timeline_start - duration)
        track.clips.sort(key=lambda c: (c.timeline_start, c.id))

    def set_track_state(self, track_id: str, **changes):
        track = self.get_track(track_id)
        allowed = {"muted", "solo", "locked", "visible"}
        if not changes or set(changes) - allowed:
            raise ProjectError("Track state accepts muted, solo, locked, visible")
        self._record()
        for key, value in changes.items():
            setattr(track, key, bool(value))

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        return True

    def _restore(self, data: dict[str, Any]):
        restored = self.from_dict(data)
        self.name, self.width, self.height, self.fps = restored.name, restored.width, restored.height, restored.fps
        self.tracks, self.settings, self.research = restored.tracks, restored.settings, restored.research

    def duration(self) -> float:
        ends = [c.timeline_end for t in self.tracks for c in t.clips if c.timeline_end is not None]
        return max(ends, default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, "name": self.name, "width": self.width,
                "height": self.height, "fps": self.fps, "tracks": [t.to_dict() for t in self.tracks],
                "settings": copy.deepcopy(self.settings), "research": copy.deepcopy(self.research)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimelineProject":
        if data.get("schema_version", 1) != SCHEMA_VERSION:
            raise ProjectError(f"Unsupported project schema: {data.get('schema_version')}")
        obj = cls(data.get("name", "Untitled"), data.get("width", 1920), data.get("height", 1080),
                  data.get("fps", 30), [Track.from_dict(t) for t in data.get("tracks", [])])
        obj.settings = copy.deepcopy(data.get("settings", {}))
        obj.research = copy.deepcopy(data.get("research", {}))
        return obj

    def save(self, path: str | Path, *, include_media: bool = False):
        """Save project JSON; optionally copy referenced media beside it for portability."""
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if include_media:
            media_dir = path.parent / f"{path.stem}_media"
            media_dir.mkdir(parents=True, exist_ok=True)
            updates = []
            for track in self.tracks:
                for clip in track.clips:
                    if clip.kind == "title":
                        continue
                    source = Path(clip.media_path).expanduser().resolve()
                    if not source.is_file():
                        raise ProjectError(f"Cannot package missing media: {source}")
                    target = source if source.parent == media_dir.resolve() else media_dir / f"{clip.id}_{source.name}"
                    if source != target.resolve():
                        shutil.copy2(source, target)
                    audio_target = None
                    if clip.metadata.get("audio_source_path"):
                        audio_source = Path(clip.metadata["audio_source_path"]).expanduser().resolve()
                        if audio_source.is_file():
                            audio_target = (audio_source if audio_source.parent == media_dir.resolve()
                                            else media_dir / f"{clip.id}_audio_{audio_source.name}")
                            if audio_source != audio_target.resolve():
                                shutil.copy2(audio_source, audio_target)
                    updates.append((clip, target, audio_target))
            # Mutate references only after every referenced source has been copied.
            for clip, target, audio_target in updates:
                clip.media_path = str(target)
                if audio_target is not None:
                    clip.metadata["audio_source_path"] = str(audio_target)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
        self._path = str(path)
        return str(path)

    @classmethod
    def open(cls, path: str | Path) -> "TimelineProject":
        path = Path(path).expanduser().resolve()
        obj = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        obj._path = str(path)
        return obj

    def autosave(self, path: str | Path | None = None) -> str:
        """Write a crash-recovery snapshot without changing the primary project path."""
        target = Path(path or (self._path + ".autosave" if self._path else "smartdepth3d_recovery.sd3d.autosave"))
        target = target.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(target)
        return str(target)

    @classmethod
    def recover(cls, path: str | Path) -> "TimelineProject":
        """Load a recovery snapshot explicitly; never overwrite the primary project."""
        return cls.from_dict(json.loads(Path(path).expanduser().resolve().read_text(encoding="utf-8")))

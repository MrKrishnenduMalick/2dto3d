import json
from pathlib import Path
import pytest
from smartdepth3d.editor import Clip, TimelineProject, ProjectError


def project():
    return TimelineProject("Test", fps=25)


def test_add_split_trim_and_duration():
    p = project()
    c = p.add_clip(Clip("scene.mp4", 2, 1, 11, "video-1", name="Scene"))
    assert p.duration() == 12
    left, right = p.split_clip(c.id, 6)
    assert left.source_out == 5
    assert right.source_in == 5 and right.timeline_start == 6
    assert p.duration() == 12
    p.trim_clip(right.id, source_out=8)
    assert right.duration == 3
    assert p.duration() == 9


def test_undo_redo_move_duplicate_delete():
    p = project()
    c = p.add_clip(Clip("a.mp4", 0, 0, 5, "video-1"))
    d = p.duplicate_clip(c.id)
    assert d.timeline_start == 5
    p.move_clip(d.id, 8)
    assert d.timeline_start == 8
    assert p.undo() and p.find_clip(d.id)[1].timeline_start == 5
    assert p.redo() and p.find_clip(d.id)[1].timeline_start == 8
    p.delete_clip(d.id)
    with pytest.raises(ProjectError):
        p.find_clip(d.id)


def test_save_open_and_invalid_split(tmp_path):
    p = project()
    c = p.add_clip(Clip("a.mp4", 0, 2, 6, "video-1"))
    p.settings["depth_model"] = "depth-anything-v2-small"
    path = p.save(tmp_path / "project.sd3d")
    q = TimelineProject.open(path)
    assert q.to_dict() == p.to_dict()
    with pytest.raises(ProjectError):
        q.split_clip(c.id, 10)


def test_locked_track_rejects_edits():
    p = project()
    c = p.add_clip(Clip("a.mp4", 0, 0, 3, "video-1"))
    p.set_track_state("video-1", locked=True)
    with pytest.raises(ProjectError):
        p.delete_clip(c.id)


def test_ripple_delete_closes_gap_only_on_target_track():
    p = TimelineProject()
    a = Clip("a.mp4", 0, 0, 2, "video-1")
    b = Clip("b.mp4", 2, 0, 3, "video-1")
    c = Clip("c.mp4", 5, 0, 1, "video-1")
    audio = Clip("a.wav", 5, 0, 1, "audio-1", "audio")
    for clip in (a, b, c, audio): p.add_clip(clip)
    p.ripple_delete(b.id)
    assert [(x.media_path, x.timeline_start) for x in p.get_track("video-1").clips] == [("a.mp4", 0), ("c.mp4", 2)]
    assert p.get_track("audio-1").clips[0].timeline_start == 5
    assert p.undo()
    assert p.find_clip(b.id)[1].timeline_start == 2


def test_insert_clip_shifts_later_clips_on_same_track():
    p = TimelineProject()
    a = Clip("a.mp4", 0, 0, 2, "video-1")
    b = Clip("b.mp4", 2, 0, 3, "video-1")
    audio = Clip("a.wav", 2, 0, 3, "audio-1", "audio")
    p.add_clip(a); p.add_clip(b); p.add_clip(audio)
    inserted = Clip("insert.mp4", 2, 0, 1, "video-1")
    p.insert_clip(inserted)
    assert [(c.media_path, c.timeline_start) for c in p.get_track("video-1").clips] == [
        ("a.mp4", 0), ("insert.mp4", 2), ("b.mp4", 3)]
    assert p.get_track("audio-1").clips[0].timeline_start == 2


def test_replace_clip_preserves_timeline_identity_and_undo():
    p = TimelineProject()
    original = Clip("old.mp4", 4, 1, 6, "video-1", name="old")
    p.add_clip(original)
    replacement = Clip("new.mp4", 0, 0, 3, "video-1", name="new")
    result = p.replace_clip(original.id, replacement)
    assert result.id == original.id
    assert result.timeline_start == 4
    assert result.media_path == "new.mp4"
    assert p.undo()
    restored = p.find_clip(original.id)[1]
    assert restored.media_path == "old.mp4" and restored.timeline_start == 4


def test_save_with_media_packages_assets_for_portable_reopen(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"test media bytes")
    p = TimelineProject("Portable")
    clip = Clip(str(source), 0, 0, 1, "video-1")
    p.add_clip(clip)
    project_path = p.save(tmp_path / "portable.sd3d", include_media=True)
    assert Path(project_path).is_file()
    assert Path(clip.media_path).is_file()
    reopened = TimelineProject.open(project_path)
    restored = reopened.find_clip(clip.id)[1]
    assert Path(restored.media_path).is_file()
    assert Path(restored.media_path).read_bytes() == b"test media bytes"
    packaged_path = restored.media_path
    reopened.save(project_path, include_media=True)
    assert reopened.find_clip(clip.id)[1].media_path == packaged_path


def test_failed_media_package_does_not_rewrite_earlier_clip_paths(tmp_path):
    source = tmp_path / "good.mp4"
    source.write_bytes(b"good")
    p = TimelineProject("Atomic package")
    first = Clip(str(source), 0, 0, 1, "video-1")
    second = Clip(str(tmp_path / "missing.mp4"), 1, 0, 1, "video-1")
    p.add_clip(first)
    p.add_clip(second)
    with pytest.raises(ProjectError):
        p.save(tmp_path / "atomic.sd3d", include_media=True)
    assert first.media_path == str(source)


def test_project_roundtrip_preserves_track_states_and_research_settings(tmp_path):
    p = TimelineProject("State roundtrip")
    extra = p.add_track("Music", "audio")
    p.set_track_state(extra.id, muted=True, solo=True, locked=True, visible=False)
    p.research["active_frame"] = 17
    p.settings["depth_model"] = "depth-anything-v2-small"
    path = p.save(tmp_path / "state.sd3d")
    q = TimelineProject.open(path)
    restored = q.get_track(extra.id)
    assert (restored.muted, restored.solo, restored.locked, restored.visible) == (True, True, True, False)
    assert q.research["active_frame"] == 17
    assert q.settings["depth_model"] == "depth-anything-v2-small"


def test_saved_smartdepth_config_roundtrips_with_project(tmp_path):
    from smartdepth3d.config import SmartDepthConfig
    cfg = SmartDepthConfig().with_overrides({"disparity.max_disparity": 57,
                                             "disparity.convergence": 0.63})
    p = TimelineProject("Research settings")
    p.settings["smartdepth3d_config"] = cfg.to_dict()
    p.research["config_fingerprint"] = cfg.fingerprint()
    q = TimelineProject.open(p.save(tmp_path / "research_settings.sd3d"))
    restored = SmartDepthConfig.from_dict(q.settings["smartdepth3d_config"])
    assert restored.fingerprint() == cfg.fingerprint()
    assert q.research["config_fingerprint"] == cfg.fingerprint()

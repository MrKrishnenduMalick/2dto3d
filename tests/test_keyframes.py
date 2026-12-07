import pytest
from smartdepth3d.editor import Clip
from smartdepth3d.editor.keyframes import set_keyframe, evaluate_keyframes
from smartdepth3d.editor.project import ProjectError


def test_linear_keyframe_interpolation_and_replace():
    c = Clip('x.mp4', source_out=10)
    set_keyframe(c, 'opacity', 0, 0)
    set_keyframe(c, 'opacity', 10, 1)
    assert evaluate_keyframes(c, 'opacity', 5) == pytest.approx(.5)
    set_keyframe(c, 'opacity', 10, .8)
    assert len(c.keyframes['opacity']) == 2
    assert evaluate_keyframes(c, 'opacity', 10) == pytest.approx(.8)


def test_hold_and_ease_interpolation():
    c = Clip('x.mp4', source_out=10)
    set_keyframe(c, 'volume', 0, 2, 'hold')
    set_keyframe(c, 'volume', 10, 4)
    assert evaluate_keyframes(c, 'volume', 5) == 2
    c.keyframes['volume'][0]['interpolation'] = 'ease_in'
    assert evaluate_keyframes(c, 'volume', 5) == 2.5


def test_invalid_keyframe_rejected():
    c = Clip('x.mp4', source_out=2)
    with pytest.raises(ProjectError):
        set_keyframe(c, 'not-a-property', 0, 1)
    with pytest.raises(ProjectError):
        set_keyframe(c, 'opacity', 3, 1)


def test_ffmpeg_keyframe_expression_and_project_autosave(tmp_path):
    from smartdepth3d.editor import Clip, TimelineProject
    from smartdepth3d.editor.render import _expr_keyframes
    from smartdepth3d.editor.keyframes import set_keyframe
    c = Clip("media.mp4", source_out=4)
    set_keyframe(c, "opacity", 0, 0.0)
    set_keyframe(c, "opacity", 2, 1.0)
    expr = _expr_keyframes(c, "opacity", 1.0)
    assert "if(lt(t,2.0)" in expr and "0.0" in expr and "1.0" in expr
    p = TimelineProject()
    p.add_clip(c)
    recovery = tmp_path / "recover.sd3d.autosave"
    p.autosave(recovery)
    restored = TimelineProject.recover(recovery)
    assert restored.tracks[0].clips[0].keyframes == c.keyframes

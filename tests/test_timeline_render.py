import shutil
import subprocess
import pytest
from smartdepth3d.editor import Clip, TimelineProject
from smartdepth3d.editor.render import render_timeline


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_complete_timeline_export(tmp_path):
    source = tmp_path / "source.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "testsrc=size=320x240:rate=10:duration=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Export test", 320, 240, 10)
    project.add_clip(Clip(str(source), 0, 0, 1, "video-1", name="test clip"))
    output = render_timeline(project, tmp_path / "timeline.mp4", preset="ultrafast")
    assert (tmp_path / "timeline.mp4").is_file()
    assert (tmp_path / "timeline.mp4").stat().st_size > 1000
    assert (tmp_path / "timeline.mp4.project.json").is_file()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_timeline_export_accepts_stereo_frame_processor(tmp_path):
    import cv2
    import numpy as np
    source = tmp_path / "source_stereo.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=red:s=320x240:r=10:d=0.5", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Stereo callback", 320, 240, 10)
    project.add_clip(Clip(str(source), 0, 0, .5, "video-1", name="source"))
    seen = {"n": 0}
    def process(frame):
        seen["n"] += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = tmp_path / "stereo_timeline.mp4"
    render_timeline(project, output, preset="ultrafast", stereo_processor=process)
    assert seen["n"] > 0
    assert __import__("pathlib").Path(output).is_file() and __import__("pathlib").Path(output).stat().st_size > 1000

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_title_overlay_exports_without_fake_media_input(tmp_path):
    source = tmp_path / "title_background.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=blue:s=320x240:r=10:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Title", 320, 240, 10)
    project.add_clip(Clip(str(source), 0, 0, 1, "video-1", name="background"))
    title = Clip("title://text", 0, 0, 1, "overlay-1", "title", name="Hello",
                 metadata={"text": "Hello SmartDepth3D", "font_size": 24})
    project.add_clip(title)
    output = render_timeline(project, tmp_path / "with_title.mp4", preset="ultrafast")
    assert output.endswith("with_title.mp4")
    assert (tmp_path / "with_title.mp4").stat().st_size > 1000

@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_keyframed_opacity_expression_renders(tmp_path):
    from smartdepth3d.editor.keyframes import set_keyframe
    source = tmp_path / "keyframe_source.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=red:s=320x240:r=10:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Keyframes", 320, 240, 10)
    clip = Clip(str(source), 0, 0, 1, "video-1", name="keyframed")
    set_keyframe(clip, "opacity", 0, 0.2)
    set_keyframe(clip, "opacity", 1, 1.0)
    project.add_clip(clip)
    out = render_timeline(project, tmp_path / "keyframed.mp4", preset="ultrafast")
    assert (tmp_path / "keyframed.mp4").stat().st_size > 1000

@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools not installed")
def test_video_clip_embedded_audio_is_mixed(tmp_path):
    source = tmp_path / "video_with_audio.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=green:s=320x240:r=10:d=1", "-f", "lavfi", "-i",
                           "sine=frequency=440:duration=1", "-shortest", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)], capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Embedded audio", 320, 240, 10)
    project.add_clip(Clip(str(source), 0, 0, 1, "video-1", name="AV clip"))
    output = render_timeline(project, tmp_path / "embedded_audio.mp4", preset="ultrafast")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", output],
                           capture_output=True, text=True)
    assert probe.returncode == 0 and probe.stdout.strip()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_overlapping_crossfade_clips_render(tmp_path):
    red, blue = tmp_path / "red.mp4", tmp_path / "blue.mp4"
    for color, path in (("red", red), ("blue", blue)):
        made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                               f"color=c={color}:s=320x240:r=10:d=1", "-pix_fmt", "yuv420p", str(path)],
                              capture_output=True)
        if made.returncode:
            pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Crossfade", 320, 240, 10)
    project.add_clip(Clip(str(red), 0, 0, 1, "video-1", effects=[{"type": "crossfade_out", "value": .5}]))
    project.add_clip(Clip(str(blue), .5, 0, 1, "video-1", effects=[{"type": "crossfade_in", "value": .5}]))
    output = render_timeline(project, tmp_path / "crossfade.mp4", preset="ultrafast")
    assert __import__("pathlib").Path(output).is_file() and __import__("pathlib").Path(output).stat().st_size > 1000


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_transform_keyframes_render_position_scale_and_rotation(tmp_path):
    from smartdepth3d.editor.keyframes import set_keyframe
    source = tmp_path / "transform_source.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=yellow:s=160x120:r=10:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Transform keyframes", 320, 240, 10)
    clip = Clip(str(source), 0, 0, 1, "video-1")
    for prop, first, last in (("position_x", 0, 40), ("position_y", 0, 20),
                              ("scale_x", 1, .8), ("scale_y", 1, .8), ("rotation", 0, 12)):
        set_keyframe(clip, prop, 0, first)
        set_keyframe(clip, prop, 1, last)
    project.add_clip(clip)
    output = render_timeline(project, tmp_path / "transform_keyframes.mp4", preset="ultrafast")
    assert __import__("pathlib").Path(output).is_file()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools not installed")
def test_audio_clip_fades_render_with_audio_stream(tmp_path):
    audio = tmp_path / "fade_source.wav"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(audio)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Audio fades", 320, 240, 10)
    clip = Clip(str(audio), 0, 0, 1, "audio-1", "audio",
                effects=[{"type": "audio_fade_in", "value": .2}, {"type": "audio_fade_out", "value": .2}])
    project.add_clip(clip)
    output = render_timeline(project, tmp_path / "audio_fades.mp4", preset="ultrafast")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", output],
                           capture_output=True, text=True)
    assert probe.returncode == 0 and probe.stdout.strip()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_video_track_mute_and_solo_affect_composite(tmp_path):
    red, blue = tmp_path / "track_red.mp4", tmp_path / "track_blue.mp4"
    for color, path in (("red", red), ("blue", blue)):
        made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                               f"color=c={color}:s=64x64:r=5:d=1", "-pix_fmt", "yuv420p", str(path)],
                              capture_output=True)
        if made.returncode:
            pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Track states", 64, 64, 5)
    top = project.add_track("Video 2", "video")
    project.add_clip(Clip(str(red), 0, 0, 1, "video-1"))
    project.add_clip(Clip(str(blue), 0, 0, 1, top.id))
    project.set_track_state(top.id, visible=False)
    output = render_timeline(project, tmp_path / "hidden_track.mp4", preset="ultrafast")
    frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", output,
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    pixels = __import__("numpy").frombuffer(frame, dtype=__import__("numpy").uint8).reshape(-1, 3)
    assert pixels[:, 0].mean() > pixels[:, 2].mean()
    project.set_track_state(top.id, visible=True)
    project.set_track_state("video-1", solo=True)
    output = render_timeline(project, tmp_path / "solo_track.mp4", preset="ultrafast")
    frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", output,
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    pixels = __import__("numpy").frombuffer(frame, dtype=__import__("numpy").uint8).reshape(-1, 3)
    assert pixels[:, 0].mean() > pixels[:, 2].mean()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_clip_start_offset_is_respected_during_export(tmp_path):
    source = tmp_path / "late_clip.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=blue:s=64x64:r=5:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Late clip", 64, 64, 5)
    project.add_clip(Clip(str(source), 1, 0, 1, "video-1"))
    output = render_timeline(project, tmp_path / "late_clip_export.mp4", preset="ultrafast")
    frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.2", "-i", output,
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    pixels = __import__("numpy").frombuffer(frame, dtype=__import__("numpy").uint8).reshape(-1, 3)
    assert pixels[:, 2].mean() > pixels[:, 0].mean()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools not installed")
def test_muting_video_clip_keeps_picture_but_suppresses_embedded_audio(tmp_path):
    source = tmp_path / "muted_av.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=green:s=64x64:r=5:d=1", "-f", "lavfi", "-i",
                           "sine=frequency=440:duration=1", "-shortest", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", str(source)], capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Muted AV", 64, 64, 5)
    project.add_clip(Clip(str(source), 0, 0, 1, "video-1", muted=True))
    output = render_timeline(project, tmp_path / "muted_av_output.mp4", preset="ultrafast")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", output],
                           capture_output=True, text=True)
    assert not probe.stdout.strip()
    frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", output,
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    pixels = __import__("numpy").frombuffer(frame, dtype=__import__("numpy").uint8).reshape(-1, 3)
    assert pixels[:, 1].mean() > pixels[:, 0].mean()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools not installed")
def test_solo_audio_track_keeps_video_picture_and_audio(tmp_path):
    video, audio = tmp_path / "solo_picture.mp4", tmp_path / "solo_sound.wav"
    for args in (["-f", "lavfi", "-i", "color=c=red:s=64x64:r=5:d=1", "-pix_fmt", "yuv420p", str(video)],
                 ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(audio)]):
        made = subprocess.run(["ffmpeg", "-y", *args], capture_output=True)
        if made.returncode:
            pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Audio solo", 64, 64, 5)
    project.add_clip(Clip(str(video), 0, 0, 1, "video-1"))
    music = project.add_clip(Clip(str(audio), 0, 0, 1, "audio-1", "audio"))
    project.set_track_state("audio-1", solo=True)
    output = render_timeline(project, tmp_path / "audio_solo_output.mp4", preset="ultrafast")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=index", "-of", "csv=p=0", output],
                           capture_output=True, text=True)
    assert probe.stdout.strip()
    frame = subprocess.run(["ffmpeg", "-v", "error", "-ss", "0.5", "-i", output,
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    pixels = __import__("numpy").frombuffer(frame, dtype=__import__("numpy").uint8).reshape(-1, 3)
    assert pixels[:, 0].mean() > pixels[:, 1].mean()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_title_overlay_supports_position_and_opacity_keyframes(tmp_path):
    from smartdepth3d.editor.keyframes import set_keyframe
    source = tmp_path / "animated_title_bg.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=black:s=320x240:r=10:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("Animated title", 320, 240, 10)
    project.add_clip(Clip(str(source), 0, 0, 1, "video-1"))
    title = Clip("title://text", 0, 0, 1, "overlay-1", "title",
                 metadata={"text": "Animated", "font_size": 28})
    set_keyframe(title, "opacity", 0, 0)
    set_keyframe(title, "opacity", 1, 1)
    set_keyframe(title, "position_x", 0, 20)
    set_keyframe(title, "position_x", 1, 100)
    project.add_clip(title)
    output = render_timeline(project, tmp_path / "animated_title.mp4", preset="ultrafast")
    assert __import__("pathlib").Path(output).is_file()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_stereo_processor_receives_clip_local_time_for_3d_keyframes(tmp_path):
    import cv2
    import numpy as np
    from smartdepth3d.editor.keyframes import set_keyframe
    source = tmp_path / "keyframed_stereo.mp4"
    made = subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                           "color=c=red:s=64x64:r=5:d=1", "-pix_fmt", "yuv420p", str(source)],
                          capture_output=True)
    if made.returncode:
        pytest.skip("FFmpeg test source could not be generated")
    project = TimelineProject("3D keyframes", 64, 64, 5)
    clip = Clip(str(source), 0, 0, 1, "video-1")
    set_keyframe(clip, "disparity", 0, 20)
    set_keyframe(clip, "disparity", 1, 60)
    project.add_clip(clip)
    seen = []
    def processor(frame):
        return frame
    def process_clip(frame, active_clip, local_time):
        seen.append((active_clip.id, local_time))
        return frame
    processor.process_clip = process_clip
    output = render_timeline(project, tmp_path / "3d_keyframes.mp4", preset="ultrafast",
                             stereo_processor=processor)
    assert __import__("pathlib").Path(output).is_file()
    assert seen and seen[0][0] == clip.id and seen[-1][1] > seen[0][1]

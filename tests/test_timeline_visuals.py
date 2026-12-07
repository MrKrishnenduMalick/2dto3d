import shutil
import subprocess

import numpy as np
import pytest
from scipy.io import wavfile

from smartdepth3d.editor.project import Clip, TimelineProject
from smartdepth3d.editor.ui import _audio_waveform, _timeline_figure


def test_visual_timeline_shows_tracks_and_clip_timing():
    project = TimelineProject(name="Visual test")
    project.add_clip(Clip("video.mp4", 2.0, 0.5, 4.5, "video-1", "video", name="Scene A"))
    project.add_clip(Clip("music.wav", 0.0, 0.0, 8.0, "audio-1", "audio", name="Music"))
    fig = _timeline_figure(project)
    assert len(fig.data) == 2
    assert list(fig.data[0].x) == [8.0]
    assert list(fig.data[0].base) == [0.0]
    assert list(fig.data[1].x) == [4.0]
    assert list(fig.data[1].base) == [2.0]
    assert fig.layout.xaxis.title.text == "Timeline time (seconds)"


def test_audio_waveform_decodes_real_audio(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not installed")
    path = tmp_path / "tone.wav"
    rate = 22050
    samples = (0.4 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate) * 32767).astype(np.int16)
    wavfile.write(path, rate, samples)
    project = TimelineProject()
    clip = Clip(str(path), 0, 0, 1, "audio-1", "audio", name="Tone")
    project.add_clip(clip)
    fig = _audio_waveform(project, clip.id)
    assert len(fig.data) == 1
    assert len(fig.data[0].x) > 10
    assert float(np.max(fig.data[0].y)) > 0.2


def test_audio_preview_creates_playable_file(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not installed")
    source = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=1", "-c:a", "pcm_s16le", str(source)], check=True)
    project = TimelineProject()
    clip = Clip(str(source), 0, 0, 1, "audio-1", "audio", name="Tone", speed=1.25, volume=0.5)
    project.add_clip(clip)
    from smartdepth3d.editor.ui import _audio_preview
    preview = _audio_preview(project, clip.id)
    assert preview.endswith(".mp3")
    assert __import__('pathlib').Path(preview).stat().st_size > 1000


def test_selected_clip_playback_renders_real_video_proxy(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg not installed")
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=160x90:rate=15:duration=1", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", str(source)], check=True)
    project = TimelineProject()
    clip = Clip(str(source), 0, 0, 1, "video-1", "video", name="Test clip", speed=1.5)
    project.add_clip(clip)
    from smartdepth3d.editor.ui import build_timeline_editor
    # Exercise the same rendering operation through a small extracted helper contract.
    from smartdepth3d.editor.ui import _render_clip_playback
    output = _render_clip_playback(project, clip.id)
    assert output and __import__('pathlib').Path(output).is_file()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", output],
                           capture_output=True, text=True, check=True)
    assert 0.55 < float(probe.stdout.strip()) < 0.85

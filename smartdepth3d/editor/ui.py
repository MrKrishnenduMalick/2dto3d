"""Gradio timeline panel backed by the shared TimelineProject model."""
from pathlib import Path
import json
import shutil
import subprocess
import cv2
import gradio as gr
import plotly.graph_objects as go

from .project import Clip, TimelineProject, ProjectError
from .render import render_timeline
from .keyframes import set_keyframe


def _summary(project: TimelineProject):
    return {"project": project.name, "duration_seconds": round(project.duration(), 3),
            "fps": project.fps,
            "tracks": [{"id": t.id, "name": t.name, "kind": t.kind, "muted": t.muted,
                        "solo": t.solo, "locked": t.locked, "visible": t.visible,
                        "clips": [{"id": c.id, "name": c.name or Path(c.media_path).name,
                                   "start": c.timeline_start, "duration": c.duration,
                                   "source_in": c.source_in, "source_out": c.source_out,
                                   "kind": c.kind, "effects": c.effects}
                                  for c in t.clips]} for t in project.tracks]}



def _timeline_figure(project: TimelineProject):
    """Build a visual, time-scaled overview of every timeline track and clip."""
    fig = go.Figure()
    tracks = list(reversed(project.tracks))
    palette = {"video": "#2563eb", "audio": "#16a34a", "overlay": "#9333ea", "title": "#d97706"}
    for track in tracks:
        for clip in track.clips:
            duration = clip.duration or 0
            if duration <= 0:
                continue
            kind = "title" if clip.kind == "title" else track.kind
            label = clip.name or Path(clip.media_path).name
            fig.add_trace(go.Bar(
                x=[duration], y=[track.name], base=[clip.timeline_start], orientation="h",
                name=label, marker={"color": palette.get(kind, "#64748b")},
                customdata=[[clip.id, clip.source_in, clip.source_out, clip.speed]],
                hovertemplate=("<b>%{fullData.name}</b><br>Track: %{y}"
                               "<br>Start: %{base:.2f}s<br>Duration: %{x:.2f}s"
                               "<br>Source in: %{customdata[1]:.2f}s"
                               "<br>Source out: %{customdata[2]}s"
                               "<br>Speed: %{customdata[3]:.2f}x<extra></extra>")))
    fig.update_layout(
        title=f"{project.name} · {project.duration():.2f}s",
        barmode="overlay", height=max(260, 90 + 62 * len(tracks)),
        xaxis={"title": "Timeline time (seconds)", "rangemode": "tozero", "showgrid": True},
        yaxis={"title": "Tracks", "categoryorder": "array", "categoryarray": [t.name for t in tracks]},
        legend={"orientation": "h", "y": -0.22}, margin={"l": 90, "r": 25, "t": 55, "b": 65},
        template="plotly_white", showlegend=False)
    return fig


def _audio_preview(project: TimelineProject, clip_id: str):
    """Create a playable preview of the selected audio clip or embedded video audio."""
    import tempfile
    _track, clip = project.find_clip(clip_id)
    if clip.kind not in {"audio", "video"}:
        raise ProjectError("Select an audio clip or a video clip with embedded audio")
    if clip.muted or clip.volume <= 0:
        raise ProjectError("The selected clip is muted or has zero volume")
    source = clip.metadata.get("audio_source_path", clip.media_path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ProjectError("FFmpeg is required for audio preview")
    handle = tempfile.NamedTemporaryFile(prefix="smartdepth3d_audio_", suffix=".mp3", delete=False)
    output = handle.name
    handle.close()
    command = [ffmpeg, "-y", "-v", "error", "-ss", str(clip.source_in), "-i", source]
    if clip.source_out is not None:
        command += ["-t", str(clip.source_out - clip.source_in)]
    command += ["-vn", "-af", f"{_preview_atempo(clip.speed)},volume={clip.volume}", "-codec:a", "libmp3lame", output]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode or not Path(output).is_file() or Path(output).stat().st_size < 128:
        Path(output).unlink(missing_ok=True)
        raise ProjectError(result.stderr[-1200:] or "Could not create audio preview")
    return output


def _preview_atempo(speed: float) -> str:
    factors = []
    remaining = float(speed)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={factor:.8g}" for factor in factors)


def _render_clip_playback(project: TimelineProject, clip_id: str):
    """Render a selected video source range into a playable review proxy."""
    import tempfile
    _track, clip = project.find_clip(clip_id)
    if clip.kind != "video":
        raise ProjectError("Select a video clip to create a video playback preview")
    if clip.source_out is None:
        raise ProjectError("Set a source-out point before previewing this clip")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ProjectError("FFmpeg is required for clip playback preview")
    handle = tempfile.NamedTemporaryFile(prefix="smartdepth3d_clip_", suffix=".mp4", delete=False)
    output = handle.name
    handle.close()
    filters = f"setpts=PTS/{clip.speed}"
    command = [ffmpeg, "-y", "-v", "error", "-ss", str(clip.source_in), "-i", clip.media_path,
               "-t", str(clip.source_out - clip.source_in), "-vf", filters,
               "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "27", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", output]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    if result.returncode or not Path(output).is_file() or Path(output).stat().st_size < 512:
        Path(output).unlink(missing_ok=True)
        raise ProjectError(result.stderr[-1200:] or "Could not render clip playback preview")
    return output


def _audio_waveform(project: TimelineProject, clip_id: str):
    """Decode a selected audio clip to a compact peak-envelope plot using FFmpeg."""
    import tempfile
    import numpy as np
    from scipy.io import wavfile
    _track, clip = project.find_clip(clip_id)
    if clip.kind not in {"audio", "video"}:
        raise ProjectError("Select an audio clip or a video clip with embedded audio")
    source = clip.metadata.get("audio_source_path", clip.media_path)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ProjectError("FFmpeg is required to generate an audio waveform")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        command = [ffmpeg, "-y", "-v", "error", "-ss", str(clip.source_in), "-i", source]
        if clip.source_out is not None:
            command += ["-t", str(clip.source_out - clip.source_in)]
        command += ["-vn", "-ac", "1", "-ar", "11025", wav_path]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise ProjectError(result.stderr[-1200:] or "FFmpeg could not decode audio")
        rate, samples = wavfile.read(wav_path)
        samples = np.asarray(samples, dtype=np.float32)
        if samples.size == 0:
            raise ProjectError("The selected media contains no audio samples")
        if np.max(np.abs(samples)) > 1.5:
            samples /= 32768.0
        buckets = min(2400, samples.size)
        edges = np.linspace(0, samples.size, buckets + 1, dtype=int)
        peaks = np.array([np.max(np.abs(samples[edges[i]:edges[i+1]])) if edges[i+1] > edges[i] else 0
                          for i in range(buckets)])
        times = (np.arange(buckets) + 0.5) * (samples.size / buckets) / rate
        fig = go.Figure(go.Scatter(x=times, y=peaks, mode="lines", fill="tozeroy",
                                   line={"width": 1}, name="Audio amplitude"))
        fig.update_layout(title=f"Waveform · {clip.name or Path(source).name}",
                          xaxis_title="Source time (seconds)", yaxis_title="Peak amplitude",
                          height=230, margin={"l": 45, "r": 20, "t": 45, "b": 40},
                          template="plotly_white", showlegend=False)
        return fig
    finally:
        Path(wav_path).unlink(missing_ok=True)


def build_timeline_editor(app_state=None):
    initial_project = TimelineProject()
    if app_state is not None:
        initial_project.settings["smartdepth3d_config"] = app_state.cfg.to_dict()
        initial_project.research["config_fingerprint"] = app_state.cfg.fingerprint()
    project_state = gr.State(initial_project)

    def save_recovery_snapshot(project):
        if app_state is not None and "smartdepth3d_config" not in project.settings:
            project.settings["smartdepth3d_config"] = app_state.cfg.to_dict()
            project.research["config_fingerprint"] = app_state.cfg.fingerprint()
        return project.autosave()

    selected_media = gr.State(None)
    with gr.Column():
        gr.Markdown("### Timeline project\nNon-destructive clip edits are stored in a `.sd3d` project file. This timeline model is shared by the desktop and notebook frontends.")
        with gr.Row():
            media = gr.File(label="Import video or audio", file_types=["video", "audio"], scale=3)
            track = gr.Dropdown(choices=[("Video 1", "video-1"), ("Overlay 1", "overlay-1"), ("Audio 1", "audio-1")], value="video-1", label="Target track")
            start = gr.Number(value=0, label="Timeline start (s)")
            insert_mode = gr.Checkbox(value=False, label="Insert (shift later clips)")
            add = gr.Button("Add clip", variant="primary")
        with gr.Row():
            new_track_name = gr.Textbox(value="Video 2", label="New track name")
            new_track_kind = gr.Dropdown(choices=["video", "overlay", "audio"], value="video", label="Track type")
            add_track_btn = gr.Button("Add track")
            state_track = gr.Dropdown(choices=["video-1", "overlay-1", "audio-1"], value="video-1", label="Track to configure")
            state_muted = gr.Checkbox(label="Muted")
            state_solo = gr.Checkbox(label="Solo")
            state_locked = gr.Checkbox(label="Locked")
            state_visible = gr.Checkbox(value=True, label="Visible")
            apply_track_state = gr.Button("Apply track settings")
        with gr.Row():
            clip_picker = gr.Dropdown(choices=[], label="Choose timeline clip")
            refresh_clips_btn = gr.Button("Refresh clip list")
            clip_id = gr.Textbox(label="Selected clip ID", placeholder="Selected clip ID")
            load_clip_btn = gr.Button("Load clip settings")
            split_at = gr.Number(value=1, label="Split at timeline time (s)")
            split = gr.Button("Split")
            duplicate = gr.Button("Duplicate")
            delete = gr.Button("Delete")
            ripple_delete = gr.Button("Ripple delete")
            replace = gr.Button("Replace media from import")
        with gr.Row():
            clip_preview_time = gr.Number(value=0, label="Clip preview time (seconds from clip start)")
            clip_preview_btn = gr.Button("Preview selected clip")
        clip_preview = gr.Image(label="Selected frame preview", height=300)
        clip_play_btn = gr.Button("Play selected clip segment")
        clip_player = gr.Video(label="Selected clip playback", height=300)
        with gr.Row():
            trim_in = gr.Number(value=0, label="Source in (s)")
            trim_out = gr.Number(value=1, label="Source out (s)")
            trim_start = gr.Number(value=0, label="Timeline start (s)")
            trim = gr.Button("Apply trim")
        with gr.Row():
            new_start = gr.Number(value=0, label="Move to (s)")
            move = gr.Button("Move clip")
            undo = gr.Button("Undo")
            redo = gr.Button("Redo")
        with gr.Row():
            clip_speed = gr.Number(value=1.0, label="Playback speed (0.25–4x)")
            clip_volume = gr.Number(value=1.0, label="Clip volume (0–4x)")
            clip_opacity = gr.Slider(0, 1, value=1, step=0.05, label="Clip opacity")
            clip_muted = gr.Checkbox(value=False, label="Mute clip audio")
            apply_clip_props = gr.Button("Apply clip properties")
        with gr.Row():
            effect_type = gr.Dropdown(choices=["brightness", "contrast", "saturation", "blur", "sharpen", "hflip", "vflip", "fade_in", "fade_out", "crossfade_in", "crossfade_out", "audio_fade_in", "audio_fade_out"], value="crossfade_in", label="Clip effect / transition")
            effect_value = gr.Number(value=0.5, label="Effect amount / seconds")
            effect_add = gr.Button("Apply effect")
        with gr.Row():
            key_property = gr.Dropdown(choices=["opacity", "volume", "brightness", "contrast", "saturation", "disparity", "convergence", "position_x", "position_y", "scale_x", "scale_y", "rotation"], value="opacity", label="Keyframe property")
            key_time = gr.Number(value=0, label="Clip time (s)")
            key_value = gr.Number(value=1, label="Value")
            key_interp = gr.Dropdown(choices=["linear", "hold", "ease_in", "ease_out", "ease_in_out"], value="linear", label="Interpolation")
            key_add = gr.Button("Add keyframe")
        with gr.Row():
            title_text = gr.Textbox(label="Title text")
            title_duration = gr.Number(value=3, label="Title duration (s)")
            title_size = gr.Number(value=48, label="Font size")
            title_add = gr.Button("Add title overlay")
        with gr.Row():
            save_path = gr.Textbox(value="smartdepth3d_project.sd3d", label="Project file path")
            package_media = gr.Checkbox(value=True, label="Copy media beside project (portable project)")
            save = gr.Button("Save project")
            open_path = gr.Textbox(label="Open project path")
            open_btn = gr.Button("Open project")
            recovery_path = gr.Textbox(value="smartdepth3d_recovery.sd3d.autosave", label="Recovery snapshot")
            recover_btn = gr.Button("Recover autosave")
        with gr.Row():
            preview_btn = gr.Button("Render quick timeline preview")
            preview_video = gr.Video(label="Timeline preview")
        with gr.Row():
            export_path = gr.Textbox(value="smartdepth3d_export.mp4", label="Timeline export path")
            apply_3d = gr.Checkbox(value=True, label="Apply SmartDepth3D stereo processing")
            export_btn = gr.Button("Export complete timeline", variant="primary")
        status = gr.Markdown("Create a project by importing media and adding it to a track.")
        with gr.Row():
            refresh_visual_btn = gr.Button("Refresh visual timeline")
            waveform_btn = gr.Button("Generate selected clip waveform")
            audio_preview_btn = gr.Button("Preview selected audio")
        visual_timeline = gr.Plot(label="Visual timeline")
        gr.Markdown("#### Direct clip timing editor\nEdit the start, source range, speed or target track in the table, then apply the changes. The plot above is a visual overview; this table is the editable timing surface.")
        clip_table = gr.Dataframe(headers=["Clip ID", "Clip name", "Track ID", "Timeline start (s)", "Source in (s)", "Source out (s)", "Speed"],
                                  datatype=["str", "str", "str", "number", "number", "number", "number"],
                                  interactive=True, row_count=(0, "dynamic"), column_count=(7, "fixed"),
                                  label="Editable clip positions and trims")
        refresh_table_btn = gr.Button("Refresh clip timing table")
        apply_table_btn = gr.Button("Apply table edits", variant="primary")
        audio_waveform = gr.Plot(label="Audio waveform")
        audio_preview = gr.Audio(label="Selected clip audio preview", type="filepath")
        timeline = gr.JSON(label="Timeline structure / project data")

        refresh_visual_btn.click(_timeline_figure, [project_state], [visual_timeline])

        def table_rows(p):
            return [[clip.id, clip.name or Path(clip.media_path).name, track.id,
                     clip.timeline_start, clip.source_in, clip.source_out, clip.speed]
                    for track in p.tracks for clip in track.clips]

        refresh_table_btn.click(table_rows, [project_state], [clip_table])

        def apply_table_edits(p, rows):
            try:
                if rows is None:
                    raise ProjectError("No clip rows were supplied")
                for row in rows:
                    if not row or not row[0]:
                        continue
                    cid, _name, target_track, timeline_start, source_in, source_out, speed = row
                    import math
                    if source_out is None or (isinstance(source_out, float) and math.isnan(source_out)):
                        source_out = None
                    old_track, clip = p.find_clip(str(cid))
                    if target_track != old_track.id:
                        p.move_clip(clip.id, float(timeline_start), str(target_track))
                    p.trim_clip(clip.id, source_in=float(source_in),
                                source_out=None if source_out in (None, "") else float(source_out),
                                timeline_start=float(timeline_start))
                    if float(speed) <= 0:
                        raise ProjectError("Clip speed must be greater than zero")
                    if float(speed) != clip.speed:
                        p._record()
                        clip.speed = float(speed)
                save_recovery_snapshot(p)
                return p, table_rows(p), _timeline_figure(p), "Clip table changes applied."
            except Exception as exc:
                return p, table_rows(p), _timeline_figure(p), f"Could not apply clip table: {exc}"

        apply_table_btn.click(apply_table_edits, [project_state, clip_table],
                              [project_state, clip_table, visual_timeline, status])
        waveform_btn.click(_audio_waveform, [project_state, clip_id], [audio_waveform])
        audio_preview_btn.click(_audio_preview, [project_state, clip_id], [audio_preview])

    def import_media(file_obj, current):
        if not file_obj:
            return current, None, "Choose a media file first."
        path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
        if not path or not Path(path).exists():
            return current, None, "Could not access the uploaded media file."
        return current, path, f"Imported `{Path(path).name}`. Choose a track and add it to the timeline."

    media.change(import_media, [media, project_state], [project_state, selected_media, status])

    def refresh_clip_choices(p):
        choices = [(f"{clip.name or Path(clip.media_path).name} · {track.name} · {clip.id}", clip.id)
                   for track in p.tracks for clip in track.clips]
        return gr.update(choices=choices, value=(choices[0][1] if choices else None))

    refresh_clips_btn.click(refresh_clip_choices, [project_state], [clip_picker]).then(
        lambda cid: cid or "", [clip_picker], [clip_id])
    clip_picker.change(lambda cid: cid or "", [clip_picker], [clip_id])

    def add_clip(current, path, track_id, timeline_start, insert_mode=False):
        if not path:
            return current, "Import media before adding a clip.", _summary(current)
        kind = "audio" if track_id.startswith("audio") else "video"
        if kind == "video":
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return current, "The selected video could not be opened by OpenCV.", _summary(current)
            fps = cap.get(cv2.CAP_PROP_FPS) or current.fps
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            cap.release()
            duration = count / fps if count > 0 else None
        else:
            duration = None
            ffprobe = shutil.which("ffprobe")
            if ffprobe:
                probe = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration",
                                        "-of", "json", path], capture_output=True, text=True)
                if probe.returncode == 0:
                    try:
                        duration = float(json.loads(probe.stdout)["format"]["duration"])
                    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                        duration = None
            if duration is None:
                return current, "Could not read audio duration. Install FFmpeg (including ffprobe) and retry.", _summary(current)
        clip = Clip(path, float(timeline_start or 0), 0, duration, track_id, kind,
                    name=Path(path).name, metadata={"source_fps": float(fps) if kind == "video" else None})
        try:
            if insert_mode:
                current.insert_clip(clip)
            else:
                current.add_clip(clip)
            save_recovery_snapshot(current)
            action = "Inserted" if insert_mode else "Added"
            return current, f"{action} `{clip.name}` to {track_id}; recovery snapshot updated.", _summary(current)
        except (ProjectError, ValueError) as exc:
            return current, str(exc), _summary(current)

    add.click(add_clip, [project_state, selected_media, track, start, insert_mode], [project_state, status, timeline])

    def add_track(current, name, kind):
        try:
            if not name.strip():
                raise ProjectError("Enter a track name")
            created = current.add_track(name.strip(), kind)
            save_recovery_snapshot(current)
            choices = [(f"{t.name} ({t.kind})", t.id) for t in current.tracks]
            return current, gr.update(choices=choices, value=created.id), gr.update(choices=[t.id for t in current.tracks], value=created.id), f"Added {kind} track `{name}`.", _summary(current)
        except Exception as exc:
            return current, gr.update(), gr.update(), f"Could not add track: {exc}", _summary(current)

    add_track_btn.click(add_track, [project_state, new_track_name, new_track_kind],
                        [project_state, track, state_track, status, timeline])

    def apply_track(current, tid, muted, solo, locked, visible):
        try:
            current.set_track_state(tid, muted=muted, solo=solo, locked=locked, visible=visible)
            save_recovery_snapshot(current)
            return current, "Track settings applied.", _summary(current)
        except Exception as exc:
            return current, f"Track settings failed: {exc}", _summary(current)

    apply_track_state.click(apply_track, [project_state, state_track, state_muted, state_solo, state_locked, state_visible],
                            [project_state, status, timeline])

    def edit(action, current, cid, value=None):
        try:
            if action == "split": current.split_clip(cid, float(value))
            elif action == "duplicate": current.duplicate_clip(cid)
            elif action == "delete": current.delete_clip(cid)
            elif action == "ripple_delete": current.ripple_delete(cid)
            elif action == "move": current.move_clip(cid, float(value))
            elif action == "trim": current.trim_clip(cid, source_in=float(value[0]), source_out=float(value[1]), timeline_start=float(value[2]))
            elif action == "keyframe":
                _, clip = current.find_clip(cid)
                current._record()
                set_keyframe(clip, value[0], value[1], value[2], value[3])
            elif action == "effect":
                _, clip = current.find_clip(cid)
                current._record()
                clip.effects.append({"type": value[0], "value": float(value[1])})
            elif action == "properties":
                _, clip = current.find_clip(cid)
                speed, volume, opacity, muted = value
                speed, volume, opacity = float(speed), float(volume), float(opacity)
                if not 0.25 <= speed <= 4 or volume < 0 or volume > 4 or not 0 <= opacity <= 1:
                    raise ProjectError("Speed must be 0.25–4x, volume 0–4x, and opacity 0–1")
                current._record()
                clip.speed, clip.volume, clip.opacity, clip.muted = speed, volume, opacity, bool(muted)
            elif action == "undo": current.undo()
            elif action == "redo": current.redo()
            save_recovery_snapshot(current)
            return current, f"{action.title()} completed; recovery snapshot updated.", _summary(current)
        except (ProjectError, ValueError) as exc:
            return current, str(exc), _summary(current)

    split.click(lambda p, c, v: edit("split", p, c, v), [project_state, clip_id, split_at], [project_state, status, timeline])
    duplicate.click(lambda p, c: edit("duplicate", p, c), [project_state, clip_id], [project_state, status, timeline])
    delete.click(lambda p, c: edit("delete", p, c), [project_state, clip_id], [project_state, status, timeline])
    ripple_delete.click(lambda p, c: edit("ripple_delete", p, c), [project_state, clip_id], [project_state, status, timeline])
    move.click(lambda p, c, v: edit("move", p, c, v), [project_state, clip_id, new_start], [project_state, status, timeline])
    trim.click(lambda p, c, a, b, t: edit("trim", p, c, (a, b, t)), [project_state, clip_id, trim_in, trim_out, trim_start], [project_state, status, timeline])
    key_add.click(lambda p, c, prop, t, v, interp: edit("keyframe", p, c, (prop, t, v, interp)),
                  [project_state, clip_id, key_property, key_time, key_value, key_interp],
                  [project_state, status, timeline])

    effect_add.click(lambda p, c, name, value: edit("effect", p, c, (name, value)),
                     [project_state, clip_id, effect_type, effect_value],
                     [project_state, status, timeline])

    apply_clip_props.click(lambda p, c, speed, volume, opacity, muted: edit("properties", p, c, (speed, volume, opacity, muted)),
                           [project_state, clip_id, clip_speed, clip_volume, clip_opacity, clip_muted],
                           [project_state, status, timeline])

    def load_clip_settings(p, cid):
        try:
            _track, clip = p.find_clip(cid)
            return (clip.speed, clip.volume, clip.opacity, clip.muted,
                    clip.source_in, clip.source_out, clip.timeline_start,
                    f"Loaded settings for `{clip.name or clip.id}`.")
        except Exception as exc:
            return (gr.update(),) * 7 + (f"Could not load clip settings: {exc}",)

    load_clip_btn.click(load_clip_settings, [project_state, clip_id],
                        [clip_speed, clip_volume, clip_opacity, clip_muted,
                         trim_in, trim_out, trim_start, status])

    def replace_media(p, cid, path):
        try:
            if not path:
                raise ProjectError("Import replacement media first")
            track_obj, old = p.find_clip(cid)
            kind = "audio" if track_obj.kind == "audio" else "video"
            cap = cv2.VideoCapture(path) if kind == "video" else None
            if kind == "video":
                if not cap.isOpened():
                    raise ProjectError("Replacement video could not be opened")
                source_fps = cap.get(cv2.CAP_PROP_FPS) or p.fps
                count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                cap.release()
                duration = count / source_fps if count > 0 else None
            else:
                probe = shutil.which("ffprobe")
                duration = None
                if probe:
                    result = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path], capture_output=True, text=True)
                    if result.returncode == 0:
                        duration = float(json.loads(result.stdout)["format"]["duration"])
                source_fps = None
            if not duration:
                raise ProjectError("Could not determine replacement media duration")
            new_clip = Clip(path, old.timeline_start, 0, duration, track_obj.id, kind,
                            name=Path(path).name, effects=list(old.effects), keyframes=dict(old.keyframes),
                            volume=old.volume, muted=old.muted, speed=old.speed, opacity=old.opacity,
                            metadata={"source_fps": source_fps})
            p.replace_clip(cid, new_clip)
            save_recovery_snapshot(p)
            return p, f"Replaced clip media with `{Path(path).name}`; undo is available.", _summary(p)
        except Exception as exc:
            return p, f"Replacement failed: {exc}", _summary(p)

    replace.click(replace_media, [project_state, clip_id, selected_media], [project_state, status, timeline])

    def preview_clip(p, cid, relative_time):
        try:
            _track, clip = p.find_clip(cid)
            if clip.kind == "title":
                return None, "Title overlays are visible in the exported timeline; source preview is not applicable."
            source = clip.metadata.get("audio_source_path", clip.media_path)
            if clip.kind == "audio":
                return None, "Audio clip selected. Use timeline export to hear the mixed result."
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise ProjectError("Could not open selected clip media")
            fps = cap.get(cv2.CAP_PROP_FPS) or p.fps
            local_time = max(0.0, float(relative_time or 0.0)) * clip.speed
            source_time = clip.source_in + local_time
            if clip.source_out is not None:
                source_time = min(source_time, max(clip.source_in, clip.source_out - 1.0 / fps))
            cap.set(cv2.CAP_PROP_POS_MSEC, source_time * 1000)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise ProjectError("No frame could be decoded at that clip time")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), f"Preview: `{clip.name or Path(clip.media_path).name}` at source time {source_time:.3f}s."
        except Exception as exc:
            return None, f"Preview failed: {exc}"

    clip_preview_btn.click(preview_clip, [project_state, clip_id, clip_preview_time], [clip_preview, status])

    def make_clip_playback(p, cid):
        try:
            output = _render_clip_playback(p, cid)
            _track, clip = p.find_clip(cid)
            return output, f"Playable review proxy created for `{clip.name or Path(clip.media_path).name}`."
        except Exception as exc:
            return None, f"Clip playback preview failed: {exc}"

    clip_play_btn.click(make_clip_playback, [project_state, clip_id], [clip_player, status])

    def add_title(p, text, start_at, duration, font_size):
        try:
            if not text or duration <= 0 or font_size < 8:
                raise ProjectError("Enter title text, positive duration, and font size >= 8")
            title = Clip("title://text", float(start_at or 0), 0, float(duration), "overlay-1", "title",
                         name=text[:40], metadata={"text": text, "font_size": int(font_size)})
            p.add_clip(title)
            save_recovery_snapshot(p)
            return p, "Title overlay added; recovery snapshot updated.", _summary(p)
        except Exception as exc:
            return p, f"Could not add title: {exc}", _summary(p)

    title_add.click(add_title, [project_state, title_text, start, title_duration, title_size],
                    [project_state, status, timeline])
    undo.click(lambda p: edit("undo", p, ""), [project_state], [project_state, status, timeline])
    redo.click(lambda p: edit("redo", p, ""), [project_state], [project_state, status, timeline])

    def save_project(p, path, include_media):
        try:
            if app_state is not None:
                p.settings["smartdepth3d_config"] = app_state.cfg.to_dict()
                p.research["config_fingerprint"] = app_state.cfg.fingerprint()
            saved = p.save(path, include_media=include_media)
            note = "Media copied into the companion media folder." if include_media else "Media paths remain external source references."
            return p, f"Saved project to `{saved}`. {note}", _summary(p)
        except Exception as exc:
            return p, f"Save failed: {exc}", _summary(p)

    def open_project(path):
        try:
            p = TimelineProject.open(path)
            choices = [(f"{t.name} ({t.kind})", t.id) for t in p.tracks]
            return p, gr.update(choices=choices, value=p.tracks[0].id), gr.update(choices=[t.id for t in p.tracks], value=p.tracks[0].id), f"Opened `{path}`.", _summary(p)
        except Exception as exc:
            p = TimelineProject()
            choices = [(f"{t.name} ({t.kind})", t.id) for t in p.tracks]
            return p, gr.update(choices=choices, value="video-1"), gr.update(choices=[t.id for t in p.tracks], value="video-1"), f"Open failed: {exc}", _summary(p)

    save.click(save_project, [project_state, save_path, package_media], [project_state, status, timeline])
    open_btn.click(open_project, [open_path], [project_state, track, state_track, status, timeline])

    def recover_project(path):
        try:
            p = TimelineProject.recover(path)
            choices = [(f"{t.name} ({t.kind})", t.id) for t in p.tracks]
            return p, gr.update(choices=choices, value=p.tracks[0].id), gr.update(choices=[t.id for t in p.tracks], value=p.tracks[0].id), f"Recovered project snapshot from `{path}`. Save it under a new project name to preserve the original.", _summary(p)
        except Exception as exc:
            p = TimelineProject()
            choices = [(f"{t.name} ({t.kind})", t.id) for t in p.tracks]
            return p, gr.update(choices=choices, value="video-1"), gr.update(choices=[t.id for t in p.tracks], value="video-1"), f"Recovery failed: {exc}", _summary(p)

    recover_btn.click(recover_project, [recovery_path], [project_state, track, state_track, status, timeline])

    def export_project(p, path, use_3d):
        try:
            processor = None
            if use_3d and app_state is not None:
                from ..core.pipeline import SmartDepthPipeline
                import threading
                from ..config import SmartDepthConfig
                project_cfg = (SmartDepthConfig.from_dict(p.settings["smartdepth3d_config"])
                               if p.settings.get("smartdepth3d_config") else app_state.cfg)
                pipeline = SmartDepthPipeline(project_cfg, app_state.ensure_estimator())
                lock = threading.Lock()
                def processor(frame):
                    # One sequential pipeline instance retains the configured temporal state.
                    with lock:
                        pipeline.set_config(project_cfg)
                        return pipeline.run(frame, raw_depth=app_state.raw_depth(frame), keep_stages=False).anaglyph
                def process_clip(frame, clip, local_time):
                    from .keyframes import evaluate_keyframes
                    overrides = {}
                    if "disparity" in clip.keyframes:
                        overrides["disparity.max_disparity"] = evaluate_keyframes(clip, "disparity", local_time, project_cfg.disparity.max_disparity)
                    if "convergence" in clip.keyframes:
                        overrides["disparity.convergence"] = evaluate_keyframes(clip, "convergence", local_time, project_cfg.disparity.convergence)
                    with lock:
                        pipeline.set_config(project_cfg.with_overrides(overrides) if overrides else project_cfg)
                        return pipeline.run(frame, raw_depth=app_state.raw_depth(frame), keep_stages=False).anaglyph
                processor.process_clip = process_clip
                processor.reset_clip = pipeline.reset
            result = render_timeline(p, path, stereo_processor=processor)
            return p, f"Timeline export completed: `{result}`", _summary(p)
        except Exception as exc:
            return p, f"Timeline export failed: {exc}", _summary(p)

    export_btn.click(export_project, [project_state, export_path, apply_3d], [project_state, status, timeline])

    def quick_preview(p):
        try:
            import tempfile
            handle = tempfile.NamedTemporaryFile(prefix="smartdepth3d_preview_", suffix=".mp4", delete=False)
            handle.close()
            preview_path = render_timeline(p, handle.name, width=640, height=360,
                                           preset="ultrafast", crf=32, stereo_processor=None)
            return preview_path, "Quick preview rendered without the expensive SmartDepth3D pass; final export can enable it."
        except Exception as exc:
            return None, f"Quick preview failed: {exc}"

    preview_btn.click(quick_preview, [project_state], [preview_video, status])
    return project_state

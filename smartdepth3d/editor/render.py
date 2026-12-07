"""FFmpeg renderer for timeline video composition and audio mixing."""
from __future__ import annotations
import copy
import json
import shutil
import subprocess
import tempfile
import re
import cv2
from pathlib import Path
from .project import TimelineProject, ProjectError
from .keyframes import evaluate_keyframes


def _expr_keyframes(clip, prop: str, default: float, time_expr: str = "t") -> str:
    """Build an FFmpeg expression from clip-local keyframes (time in seconds)."""
    points = sorted(clip.keyframes.get(prop, []), key=lambda p: float(p["time"]))
    if not points:
        return str(float(default))
    expr = str(float(points[-1]["value"]))
    for left, right in reversed(list(zip(points[:-1], points[1:]))):
        t0, t1 = float(left["time"]), float(right["time"])
        v0, v1 = float(left["value"]), float(right["value"])
        mode = left.get("interpolation", "linear")
        if mode == "hold":
            segment = str(v0)
        else:
            u = f"(({time_expr}-{t0})/{t1-t0})"
            if mode == "ease_in": u = f"({u})*({u})"
            elif mode == "ease_out": u = f"(1-(1-({u}))*(1-({u})))"
            elif mode == "ease_in_out": u = f"(3*({u})*({u})-2*({u})*({u})*({u}))"
            segment = f"({v0}+({v1}-{v0})*({u}))"
        expr = f"if(lt(t,{t1}),{segment},{expr})"
    return f"if(lt({time_expr},{float(points[0]['time'])}),{float(points[0]['value'])},{expr})"


def _video_filters(clip):
    out = []
    local_t = f"(t-{clip.timeline_start})"
    for effect in clip.effects:
        name = str(effect.get("type", "")).lower()
        value = float(effect.get("value", 0))
        if name == "brightness": out.append(f"eq=brightness={value}")
        elif name == "contrast": out.append(f"eq=contrast={value}")
        elif name == "saturation": out.append(f"eq=saturation={value}")
        elif name == "blur": out.append(f"boxblur={max(1, int(value))}")
        elif name == "sharpen": out.append(f"unsharp=5:5:{value}")
        elif name in {"hflip", "vflip"}: out.append(name)
        elif name not in {"", "none", "crossfade_in", "crossfade_out", "audio_fade_in", "audio_fade_out"}:
            raise ProjectError(f"Unsupported timeline effect: {name}")
    if clip.opacity != 1 or "opacity" in clip.keyframes:
        opacity = re.sub(r"\bt\b", "T", _expr_keyframes(clip, "opacity", clip.opacity, local_t))
        # geq evaluates alpha per frame (colorchannelmixer is static-only).
        out.append(f"format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='alpha(X,Y)*({opacity})'")
    for prop, option, default in (("brightness", "brightness", 0.0),
                                  ("contrast", "contrast", 1.0),
                                  ("saturation", "saturation", 1.0)):
        if prop in clip.keyframes:
            out.append(f"eq={option}='{_expr_keyframes(clip, prop, default, local_t)}':eval=frame")
    if "scale_x" in clip.keyframes or "scale_y" in clip.keyframes:
        sx = _expr_keyframes(clip, "scale_x", 1.0, local_t)
        sy = _expr_keyframes(clip, "scale_y", 1.0, local_t)
        out.append(f"scale=w='max(2,iw*({sx}))':h='max(2,ih*({sy}))':eval=frame")
    if "rotation" in clip.keyframes:
        angle = _expr_keyframes(clip, "rotation", 0.0, local_t)
        out.append(f"rotate=angle='({angle})*PI/180':ow=rotw(iw):oh=roth(ih):c=none")
    for effect in clip.effects:
        name = str(effect.get("type", "")).lower()
        value = float(effect.get("value", 0))
        fade_start = float(clip.timeline_start)
        fade_end_start = fade_start + max(0.0, float(clip.duration or 0)-value)
        if name == "fade_in" and value > 0:
            out.append(f"fade=t=in:st={fade_start}:d={value}:alpha=0")
        elif name == "fade_out" and value > 0:
            out.append(f"fade=t=out:st={fade_end_start}:d={value}:alpha=0")
        elif name == "crossfade_in" and value > 0:
            out.extend(["format=rgba", f"fade=t=in:st={fade_start}:d={value}:alpha=1"])
        elif name == "crossfade_out" and value > 0:
            out.extend(["format=rgba", f"fade=t=out:st={fade_end_start}:d={value}:alpha=1"])
    return out


def _atempo_chain(speed: float) -> str:
    """FFmpeg atempo accepts 0.5..2.0 per filter; chain factors for wider speeds."""
    factors = []
    remaining = float(speed)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={x:.8g}" for x in factors)


def _media_has_audio(path: str) -> bool:
    """Check for an audio stream without assuming every video has one."""
    probe = shutil.which("ffprobe")
    if not probe:
        return False
    try:
        result = subprocess.run([probe, "-v", "error", "-select_streams", "a:0",
                                 "-show_entries", "stream=index", "-of", "csv=p=0", path],
                                capture_output=True, text=True, timeout=20)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def render_timeline(project: TimelineProject, output_path: str | Path, *, ffmpeg: str = "ffmpeg",
                    width: int | None = None, height: int | None = None, fps: float | None = None,
                    preset: str = "medium", crf: int = 20, stereo_processor=None) -> str:
    """Render all timeline video clips and mix audio tracks into an MP4.

    Video layers composite in track order. Audio tracks honor mute/solo, clip
    mute, volume, source trims and timeline placement. Source media are not modified.
    """
    # Optional true SmartDepth3D pass: process each source video clip through the
    # supplied shared-engine callback, then let FFmpeg composite the processed
    # clips and mix original source audio. Temporary intermediates are cleaned.
    if stereo_processor is not None:
        working = copy.deepcopy(project)
        with tempfile.TemporaryDirectory(prefix="smartdepth3d_timeline_") as temp_dir:
            counter = 0
            for track in working.tracks:
                for clip in track.clips:
                    if clip.kind != "video":
                        continue
                    source = Path(clip.media_path)
                    clip.metadata["audio_source_path"] = str(source)
                    reset_clip = getattr(stereo_processor, "reset_clip", None)
                    if callable(reset_clip):
                        reset_clip()
                    cap = cv2.VideoCapture(str(source))
                    if not cap.isOpened():
                        raise ProjectError(f"Cannot decode video clip: {source}")
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or working.fps
                    start_frame = max(0, int(round(clip.source_in * src_fps)))
                    end_frame = max(start_frame + 1, int(round(clip.source_out * src_fps)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                    temp_video = Path(temp_dir) / f"stereo_{counter:04d}.mp4"
                    writer = cv2.VideoWriter(str(temp_video), cv2.VideoWriter_fourcc(*"mp4v"),
                                             src_fps, (working.width, working.height))
                    if not writer.isOpened():
                        cap.release()
                        raise RuntimeError("Could not create temporary SmartDepth3D video")
                    processed = 0
                    try:
                        for _ in range(end_frame - start_frame):
                            ok, frame = cap.read()
                            if not ok:
                                break
                            frame = cv2.resize(frame, (working.width, working.height), interpolation=cv2.INTER_AREA)
                            process_clip = getattr(stereo_processor, "process_clip", None)
                            if callable(process_clip):
                                local_time = processed / src_fps / clip.speed
                                result = process_clip(frame, clip, local_time)
                            else:
                                result = stereo_processor(frame)
                            if result is None or result.shape[:2] != (working.height, working.width):
                                raise RuntimeError("SmartDepth3D processor returned an invalid frame")
                            writer.write(result)
                            processed += 1
                    finally:
                        cap.release()
                        writer.release()
                    if not processed:
                        raise RuntimeError(f"No frames processed for clip: {source}")
                    clip.media_path = str(temp_video)
                    clip.source_in = 0.0
                    clip.source_out = processed / src_fps
                    counter += 1
            return render_timeline(working, output_path, ffmpeg=ffmpeg, width=width, height=height,
                                   fps=fps, preset=preset, crf=crf, stereo_processor=None)

    binary = shutil.which(ffmpeg) if "/" not in ffmpeg else ffmpeg
    if not binary or not Path(binary).exists():
        raise RuntimeError("FFmpeg executable was not found")
    clips = [(t, c) for t in project.tracks for c in t.clips]
    if not clips:
        raise ProjectError("The timeline is empty")
    for _, clip in clips:
        if clip.kind != "title" and not Path(clip.media_path).is_file():
            raise ProjectError(f"Media file not found: {clip.media_path}")
        if clip.duration is None:
            raise ProjectError(f"Clip duration is unknown; set source_out: {clip.name or clip.media_path}")
    W, H = int(width or project.width), int(height or project.height)
    rate, duration = float(fps or project.fps), project.duration()
    if W % 2 or H % 2 or duration <= 0:
        raise ProjectError("Output dimensions must be even and timeline duration positive")

    inputs, input_index = [], {}
    def add_input(path):
        if path not in input_index:
            input_index[path] = len(input_index)
            inputs.extend(["-i", path])
        return input_index[path]

    for _, clip in clips:
        if clip.kind == "title":
            continue
        add_input(clip.media_path)
        if clip.kind == "video" and clip.metadata.get("audio_source_path"):
            add_input(str(clip.metadata["audio_source_path"]))

    graph = [f"color=c=black:s={W}x{H}:r={rate}:d={duration}[base0]"]
    solo_exists = any(t.solo for t in project.tracks)
    solo_visual_exists = any(t.solo and t.kind in {"video", "overlay"} for t in project.tracks)
    current, video_no = "base0", 0
    for track in project.tracks:
        if (track.kind not in {"video", "overlay"} or not track.visible
                or (solo_visual_exists and not track.solo)):
            continue
        for clip in sorted(track.clips, key=lambda c: c.timeline_start):
            if clip.kind not in {"video", "image"}:
                continue
            idx, tag = input_index[clip.media_path], f"v{video_no}"
            filters = [f"trim=start={clip.source_in}:end={clip.source_out}", "setpts=PTS-STARTPTS",
                       f"setpts=PTS/{clip.speed}", f"setpts=PTS+{clip.timeline_start}/TB",
                       f"scale={W}:{H}:force_original_aspect_ratio=decrease",
                       f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black"]
            filters.extend(_video_filters(clip))
            if "volume" in clip.keyframes:
                pass  # volume keyframes are applied to the matching audio stream below
            graph.append(f"[{idx}:v:0]{','.join(filters)}[{tag}]")
            nxt = f"base{video_no+1}"
            local_t = f"(t-{clip.timeline_start})"
            pos_x = _expr_keyframes(clip, "position_x", 0.0, local_t)
            pos_y = _expr_keyframes(clip, "position_y", 0.0, local_t)
            graph.append(f"[{current}][{tag}]overlay=x='{pos_x}':y='{pos_y}':eof_action=pass:enable='between(t,{clip.timeline_start},{clip.timeline_end})'[{nxt}]")
            current, video_no = nxt, video_no + 1
        if track.kind == "overlay" and track.visible:
            for title_clip in sorted(track.clips, key=lambda c: c.timeline_start):
                if title_clip.kind != "title":
                    continue
                title = str(title_clip.metadata.get("text", "")).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace("%", "\\%")
                if not title:
                    continue
                nxt = f"base{video_no+1}"
                fs = int(title_clip.metadata.get("font_size", 48))
                color = str(title_clip.metadata.get("color", "white"))
                local_t = f"(t-{title_clip.timeline_start})"
                x = (_expr_keyframes(title_clip, "position_x", 0.0, local_t)
                     if "position_x" in title_clip.keyframes else str(title_clip.metadata.get("x", "(w-text_w)/2")))
                y = (_expr_keyframes(title_clip, "position_y", 0.0, local_t)
                     if "position_y" in title_clip.keyframes else str(title_clip.metadata.get("y", "h-text_h-60")))
                alpha = _expr_keyframes(title_clip, "opacity", title_clip.opacity, local_t)
                graph.append(f"[{current}]drawtext=text='{title}':fontsize={fs}:fontcolor={color}:x='{x}':y='{y}':alpha='{alpha}':enable='between(t,{title_clip.timeline_start},{title_clip.timeline_end})'[{nxt}]")
                current, video_no = nxt, video_no + 1

    audio_labels, audio_no = [], 0

    def append_audio(path, clip, muted=False):
        nonlocal audio_no
        if muted or clip.muted:
            return
        idx, label = add_input(path), f"a{audio_no}"
        delay = int(round(clip.timeline_start * 1000))
        vol = _expr_keyframes(clip, "volume", clip.volume)
        audio_filters = [f"atrim=start={clip.source_in}:end={clip.source_out}", "asetpts=PTS-STARTPTS",
                         _atempo_chain(clip.speed), f"volume='{vol}':eval=frame"]
        for effect in clip.effects:
            name, value = str(effect.get("type", "")).lower(), float(effect.get("value", 0))
            if name == "audio_fade_in" and value > 0:
                audio_filters.append(f"afade=t=in:st=0:d={value}")
            elif name == "audio_fade_out" and value > 0:
                audio_filters.append(f"afade=t=out:st={max(0.0, float(clip.duration or 0)-value)}:d={value}")
        audio_filters.append(f"adelay={delay}|{delay}")
        graph.append(f"[{idx}:a:0]{','.join(audio_filters)}[{label}]")
        audio_labels.append(f"[{label}]")
        audio_no += 1

    # Audio clips on audio tracks.
    for track in project.tracks:
        if track.kind != "audio" or track.muted or (solo_exists and not track.solo):
            continue
        for clip in track.clips:
            if clip.kind == "audio":
                append_audio(clip.media_path, clip)

    # Retain embedded audio only from audible video tracks. A solo on any
    # track kind suppresses all non-solo tracks, for both picture and sound.
    for track in project.tracks:
        if track.kind != "video" or track.muted or (solo_exists and not track.solo):
            continue
        for clip in track.clips:
            if clip.kind != "video" or clip.muted:
                continue
            source_audio = str(clip.metadata.get("audio_source_path", clip.media_path))
            if _media_has_audio(source_audio):
                append_audio(source_audio, clip)
    if audio_labels:
        graph.append("".join(audio_labels) + f"amix=inputs={len(audio_labels)}:duration=longest:dropout_transition=0,alimiter=limit=0.95[aout]")
        maps = ["-map", f"[{current}]", "-map", "[aout]"]
    else:
        maps = ["-map", f"[{current}]"]

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "-y", *inputs, "-filter_complex", ";".join(graph), *maps,
           "-t", str(duration), "-r", str(rate), "-c:v", "libx264", "-preset", preset,
           "-crf", str(crf), "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "192k"] if audio_labels else ["-an"]
    cmd.append(str(out))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("FFmpeg timeline export failed:\n" + result.stderr[-5000:])
    if not out.exists() or out.stat().st_size < 1000:
        raise RuntimeError("FFmpeg completed without producing a valid output file")
    out.with_suffix(out.suffix + ".project.json").write_text(json.dumps(project.to_dict(), indent=2), encoding="utf-8")
    return str(out)

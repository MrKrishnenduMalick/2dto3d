"""Deterministic keyframe authoring and interpolation shared by editor clients."""
from __future__ import annotations
import bisect
import math
from .project import Clip, ProjectError

SUPPORTED_PROPERTIES = {"position_x", "position_y", "scale_x", "scale_y", "rotation",
                        "opacity", "volume", "brightness", "contrast", "saturation",
                        "disparity", "convergence"}


def set_keyframe(clip: Clip, property_name: str, time_seconds: float, value: float,
                 interpolation: str = "linear") -> None:
    if property_name not in SUPPORTED_PROPERTIES:
        raise ProjectError(f"Unsupported keyframe property: {property_name}")
    t, v = float(time_seconds), float(value)
    if not math.isfinite(t) or t < 0 or not math.isfinite(v):
        raise ProjectError("Keyframe time and value must be finite; time cannot be negative")
    if clip.duration is not None and t > clip.duration:
        raise ProjectError("Keyframe time is outside the clip duration")
    if interpolation not in {"linear", "hold", "ease_in", "ease_out", "ease_in_out"}:
        raise ProjectError(f"Unsupported interpolation: {interpolation}")
    points = clip.keyframes.setdefault(property_name, [])
    points[:] = [p for p in points if float(p["time"]) != t]
    points.append({"time": t, "value": v, "interpolation": interpolation})
    points.sort(key=lambda p: float(p["time"]))


def evaluate_keyframes(clip: Clip, property_name: str, time_seconds: float,
                       default: float = 0.0) -> float:
    points = clip.keyframes.get(property_name, [])
    if not points:
        return float(default)
    points = sorted(points, key=lambda p: float(p["time"]))
    t = float(time_seconds)
    if t <= points[0]["time"]:
        return float(points[0]["value"])
    if t >= points[-1]["time"]:
        return float(points[-1]["value"])
    times = [float(p["time"]) for p in points]
    right = bisect.bisect_right(times, t)
    a, b = points[right - 1], points[right]
    if a.get("interpolation", "linear") == "hold":
        return float(a["value"])
    u = (t - float(a["time"])) / (float(b["time"]) - float(a["time"]))
    mode = a.get("interpolation", "linear")
    if mode == "ease_in": u = u * u
    elif mode == "ease_out": u = 1 - (1 - u) ** 2
    elif mode == "ease_in_out": u = 3 * u * u - 2 * u * u * u
    return float(a["value"]) + (float(b["value"]) - float(a["value"])) * u

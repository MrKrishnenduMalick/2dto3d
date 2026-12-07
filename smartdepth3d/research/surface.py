"""Interactive 3D surface of the ACTUAL depth map (plotly). z = normalised depth value (high = near)."""
from typing import List, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _grid(depth, res):
    h, w = depth.shape
    nx, ny = int(res), max(8, int(res * h / w))
    return cv2.resize(depth.astype(np.float32), (nx, ny), interpolation=cv2.INTER_AREA), nx, ny


def _trace(depth, image_bgr, res, z_scale, textured, name):
    z, nx, ny = _grid(depth, res)
    aspect = depth.shape[0] / depth.shape[1]
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, aspect, ny)
    if not textured:
        return go.Surface(x=xs, y=ys, z=z * z_scale, surfacecolor=z, colorscale="Inferno", cmin=0, cmax=1,
                          showscale=False, name=name)
    X, Y = np.meshgrid(xs, ys)
    rgb = cv2.cvtColor(cv2.resize(image_bgr, (nx, ny), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return go.Mesh3d(x=X.ravel(), y=Y.ravel(), z=(z * z_scale).ravel(), i=np.r_[a, b], j=np.r_[b, d], k=np.r_[c, c],
                     vertexcolor=rgb.reshape(-1, 3), flatshading=True, name=name)


def depth_surface(depth_maps: List[Tuple[str, np.ndarray]], image_bgr: np.ndarray, resolution: int = 96,
                  z_scale: float = 0.35, textured: bool = True, elev: float = 35, azim: float = -60) -> go.Figure:
    n = len(depth_maps)
    fig = make_subplots(rows=1, cols=n, specs=[[{"type": "scene"}] * n], subplot_titles=[t for t, _ in depth_maps])
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    cam = dict(eye=dict(x=1.9 * np.cos(e) * np.cos(a), y=1.9 * np.cos(e) * np.sin(a), z=1.9 * np.sin(e)))
    for i, (title, d) in enumerate(depth_maps, 1):
        fig.add_trace(_trace(d, image_bgr, resolution, z_scale, textured, title), row=1, col=i)
        fig.update_scenes(dict(camera=cam, aspectmode="data", xaxis_title="x", yaxis_title="y",
                               zaxis_title="depth (near = high)", yaxis_autorange="reversed"), row=1, col=i)
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="#0b0f19", font_color="#e2e8f0")
    return fig

"""Gradio components for the LIVE MATHEMATICAL GRAPH DASHBOARD and MATHEMATICS EXPLORATION MODE.
Components only - state and logic live in dashboard/state.py; wiring to the Studio sliders is in studio/ui.py."""
from typing import Dict, List

import gradio as gr
import numpy as np

from ..config import PARAM_SPECS, SmartDepthConfig
from ..presets import level_to_kernels
from . import equations, explain
from . import reactive as R
from .state import VIEWS, DashboardState

LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]
MODES = ["Previous change", "Pinned baseline"]


def build_dashboard() -> Dict:
    c: Dict = {}
    gr.Markdown("## LIVE MATHEMATICAL GRAPH DASHBOARD\nChange any slider in the sidebar: the **equations**, the **graphs** that depend on that "
                "parameter, and the **stereo output** update together. Graphs are computed from the real configuration and the real pipeline "
                "(the depth network is not re-run).")
    c["summary"] = gr.Markdown("Load an image or video to start.")
    with gr.Row():
        c["clip_len"] = gr.Slider(3, 24, value=8, step=1, label="Video frames for the temporal graph (real consecutive frames)", scale=2)
        c["use_video"] = gr.Checkbox(True, label="Use real video frames for graph 9", scale=1)
        c["expand"] = gr.Checkbox(False, label="Expand all equation details", scale=1)
        c["refresh"] = gr.Button("Refresh all graphs", scale=1)
    gr.Markdown("### Normal eye vs 3D (synthesised left / right / red-cyan anaglyph)")
    with gr.Row():
        c["v_normal"] = gr.Image(label="Normal eye (original)", height=230)
        c["v_left"] = gr.Image(label="Left eye (synthesised)", height=230)
        c["v_right"] = gr.Image(label="Right eye (synthesised)", height=230)
        c["v_ana"] = gr.Image(label="Red-cyan anaglyph", height=230)
    with gr.Accordion("Compare: before vs after a parameter change", open=True):
        with gr.Row():
            c["cmp_view"] = gr.Radio(VIEWS, value="Anaglyph", label="View", scale=3)
            c["cmp_mode"] = gr.Radio(MODES, value=MODES[0], label="Compare against", scale=2)
            c["pin"] = gr.Button("Pin current as baseline", scale=1)
        c["cmp"] = gr.ImageSlider(label="BEFORE (left) | AFTER (right) - drag the divider", height=380)
        c["cmp_cap"] = gr.Markdown("")
    gr.Markdown("### The 9 Research graphs (3 x 3)")
    c["g_img"], c["g_short"], c["g_det"], c["g_acc"] = [], [], [], []
    for row in range(3):
        with gr.Row():
            for col in range(3):
                gid = R.GRAPH_IDS[row * 3 + col]
                with gr.Column(min_width=330):
                    c["g_img"].append(gr.Image(label=R.TITLES[gid], height=300, show_label=True))
                    c["g_short"].append(gr.Markdown(latex_delimiters=LATEX))
                    with gr.Accordion("General equation, symbols & explanation", open=False) as acc:
                        c["g_det"].append(gr.Markdown(latex_delimiters=LATEX))
                    c["g_acc"].append(acc)
    gr.Markdown("### Anaglyph colour matrices (actual constants of the code)")
    with gr.Row():
        c["mx"] = gr.Slider(0, 100, value=50, step=1, label="Pixel x (% of width)")
        c["my"] = gr.Slider(0, 100, value=50, step=1, label="Pixel y (% of height)")
    c["m_img"] = gr.Image(label="Matrices and the output of the selected pixel", height=330)
    c["m_md"] = gr.Markdown(latex_delimiters=LATEX)
    return c


def dash_outputs(c: Dict) -> List:
    return ([c["summary"], c["v_normal"], c["v_left"], c["v_right"], c["v_ana"], c["cmp"], c["cmp_cap"]] +
            c["g_img"] + c["g_short"] + c["g_det"] + [c["m_img"], c["m_md"]])


def dash_updates(ds: DashboardState, cfg: SmartDepthConfig, idx: int, out: Dict, cmp_view: str, cmp_mode: str, mx: float, my: float) -> List:
    """Values for dash_outputs(); unaffected graphs return gr.skip() so they are NOT redrawn."""
    res = out["result"]
    skip = gr.skip()
    imgs = [skip] * 9
    shorts = [skip] * 9
    dets = [skip] * 9
    for gid in out["redraw"]:
        i = R.GRAPH_IDS.index(gid)
        arr, s, d, _ = ds.render_graph(gid, cfg, idx)
        imgs[i], shorts[i], dets[i] = arr, s, d
    from .state import snapshot
    snap = snapshot(res) if out["ran_pipeline"] else None
    views = [snap["Normal eye (original)"], snap["Left eye"], snap["Right eye"], snap["Anaglyph"]] if snap else [skip] * 4
    b, a, cap = ds.compare(cmp_view, cmp_mode)
    cmp_v = (b, a) if b is not None else gr.update(value=None)
    if out["matrix"]:
        m_img, m_md, _ = ds.matrix(cfg, mx, my)
    else:
        m_img, m_md = skip, skip
    return [ds.change_summary(out), *views, cmp_v, cap, *imgs, *shorts, *dets, m_img, m_md]


# ------------------------------------------------------------------------------------- exploration
EXPLORE_PARAMS = [p for p in PARAM_SPECS if p in explain.PARAM_DOCS and PARAM_SPECS[p].get("min") is not None] + ["refine.gaussian_kernels"]
PRIMARY_GRAPH = {  # parameter -> graph most directly showing it
    **{p: "depth_disparity" for p in ("disparity.max_disparity", "disparity.log_weight", "disparity.log_k", "disparity.reference_width")},
    "disparity.exponent": "exponent", "disparity.convergence": "convergence", "disparity.smooth_kernel": "disp_hist",
    "refine.depth_gamma": "depth_hist", "refine.foreground_boost": "foreground", "refine.foreground_percentile": "foreground",
    "refine.temporal_alpha": "temporal", "refine.bilateral_sigma_color": "gaussian", "refine.bilateral_sigma_space": "gaussian",
    "refine.bilateral_d": "gaussian", "refine.sharpen_amount": "gaussian", "refine.gaussian_kernels": "gaussian",
    "stereo.splat_sigma": "splat", "stereo.splat_radius": "splat", "stereo.splat_depth_sharpness": "splat", "stereo.hole_threshold": "splat",
    "stereo.edge_crop_ratio": "disp_hist", "anaglyph.brightness_boost": None, "anaglyph.saturation_boost": None,
}
SENS_FIELD = {"disparity.max_disparity": "max_disparity", "disparity.log_weight": "log_weight", "disparity.log_k": "log_k"}
# (exponent / convergence are already families in graphs 2 / 3, so no second figure is drawn for them)


def explore_spec(path: str):
    if path == "refine.gaussian_kernels":
        return dict(label="Depth smoothing level (0-6)", min=0, max=6, step=1)
    return PARAM_SPECS[path]


def build_exploration() -> Dict:
    c: Dict = {}
    gr.Markdown("## MATHEMATICS EXPLORATION MODE\nPick a parameter, read what it means, move its slider, and watch the **equation**, the **graph** and the "
                "**stereo image** change, with a comparison against the previous state. All numbers are measured by re-running the real pipeline.")
    c["param"] = gr.Dropdown([(explore_spec(p)["label"] + f"   [{p}]", p) for p in EXPLORE_PARAMS], value=EXPLORE_PARAMS[0], label="Parameter")
    c["doc"] = gr.Markdown()
    c["eq"] = gr.Markdown(latex_delimiters=LATEX)
    c["slider"] = gr.Slider(0, 1, value=0, label="Value (release to apply)")
    c["explain"] = gr.Markdown("_Move the slider to see the effect._")
    with gr.Row():
        c["graph"] = gr.Image(label="Graph most affected (previous configuration dashed yellow, current red)", height=380)
        c["sens"] = gr.Image(label="Sensitivity family (current highlighted)", height=380)
    c["cmp"] = gr.ImageSlider(label="Anaglyph BEFORE | AFTER", height=380)
    c["table"] = gr.Dataframe(label="Measured before / after", wrap=True)
    return c


def doc_md(path: str) -> str:
    d = explain.PARAM_DOCS.get(path)
    gids = R.param_effects(path)["graphs"]
    return (f"**{explore_spec(path)['label']}** (`{path}`)  \n{d['meaning'] if d else ''}  \n"
            f"Feeds graphs: {', '.join(R.TITLES[g].split()[0] for g in gids) or 'none (image only)'}; changes the image: "
            f"{'yes' if R.param_effects(path)['image'] else 'no'}.")


def slider_update(cfg: SmartDepthConfig, path: str):
    sp = explore_spec(path)
    if path == "refine.gaussian_kernels":
        from ..presets import kernels_to_level
        v = kernels_to_level(cfg.refine.gaussian_kernels)
        v = 4 if v is None else v
    else:
        v = cfg.get(path)
    return gr.update(minimum=sp["min"], maximum=sp["max"], step=sp["step"], value=v, label=sp["label"])


def apply_value(cfg: SmartDepthConfig, path: str, v) -> SmartDepthConfig:
    if path == "refine.gaussian_kernels":
        return cfg.with_overrides({path: level_to_kernels(int(v))})
    cur = cfg.get(path)
    if isinstance(cur, int) and not isinstance(cur, bool):
        v = int(round(v))
    return cfg.with_overrides({path: v})

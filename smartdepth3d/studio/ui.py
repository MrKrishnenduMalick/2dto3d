"""Studio mode UI (Gradio). All numbers come from AppState / the one engine."""
import json
from typing import List

import cv2
import gradio as gr
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..app_state import AppState  # noqa: E402
from ..config import CHOICES, PARAM_SPECS, SmartDepthConfig, load_config  # noqa: E402
from ..core.utils import IMAGE_EXTS, VIDEO_EXTS  # noqa: E402
from ..presets import REFINE_MODES, STUDIO_PRESETS, SCENE_TYPES, level_to_kernels  # noqa: E402
from ..viz import bgr2rgb, colorize_depth, colorize_disparity, hole_overlay, side_by_side  # noqa: E402
from . import analyzer  # noqa: E402
from ..dashboard import reactive as R  # noqa: E402
from ..dashboard import ui as dui  # noqa: E402
from ..dashboard.explain import PARAM_DOCS  # noqa: E402
from ..dashboard.state import VIEWS, DashboardState  # noqa: E402
from ..dashboard.ui import build_dashboard, build_exploration, dash_outputs  # noqa: E402
from .calibrator import SmartCalibrator  # noqa: E402
from .controls import ALL_PATHS, CHECKS, DROPS, LABELS, SLIDER_GROUPS, cfg_values, values_to_cfg  # noqa: E402
from .reference import fingerprint, fingerprint_frames, fit_strength, heuristic_overrides  # noqa: E402

MODELS = CHOICES["depth.model"]


def stats_md(st: AppState, r) -> str:
    from ..research.metrics import stage_metrics
    m = stage_metrics(r)
    risk = analyzer.artifact_risk(r)
    warn = "" if r.depth_backend in ("da2", "midas") else "\n> **Depth backend is the heuristic pseudo-depth (no depth network loaded).**\n"
    return (f"{warn}`config {r.config_fingerprint}` | backend `{r.depth_backend}`  \n"
            f"relative parallax **{m['rel_parallax_far_px']:+.1f} .. {m['rel_parallax_near_px']:+.1f} px** "
            f"({m['rel_parallax_range_pct_width']:.1f}% of width) | comfort ratio {m['comfort_ratio_vs_w30']} (1.0 = width/30) | "
            f"holes L/R {100*m['hole_fraction_left']:.2f}% / {100*m['hole_fraction_right']:.2f}% | "
            f"artifact risk **{risk['risk']}** | {r.timings['total']:.2f}s")


def build_studio(st: AppState):
    scene_sel = gr.State(0)
    ctl = {}

    # ------------------------------------------------------------- load row
    with gr.Row():
        model = gr.Dropdown(MODELS, value=st.cfg.depth.model, label="Depth model", scale=2)
        psize = gr.Dropdown([480, 640, 800, 960], value=st.preview_max_dim, label="Preview size (px)", scale=1, allow_custom_value=True)
        upload = gr.File(label="Image or video (jpg png webp mp4 mov avi mkv webm)",
                         file_types=sorted(IMAGE_EXTS | VIDEO_EXTS), scale=3)
        load_btn = gr.Button("Load", variant="primary", scale=1)
    status = gr.Markdown("Load an image or a video to begin.")

    ds = DashboardState(st)
    with gr.Row():
        # ===================================================== persistent sidebar: ALL parameters (feed every tab)
        with gr.Column(scale=1, min_width=340):
            preset = gr.Dropdown(list(STUDIO_PRESETS), value="Research default (v3-tuned)", label="Preset")
            rmode = gr.Dropdown(list(REFINE_MODES), value=list(REFINE_MODES)[0], label="Depth refinement mode")
            for gname, paths in SLIDER_GROUPS.items():
                with gr.Accordion(gname, open=(gname == "Depth & disparity")):
                    for p in paths:
                        sp = PARAM_SPECS[p]
                        ctl[p] = gr.Slider(sp["min"], sp["max"], value=st.cfg.get(p), step=sp["step"],
                                           label=sp["label"], info=sp["help"] or None)
                    if gname == "Depth refinement":
                        blur = gr.Slider(0, 6, value=4, step=1, label="Depth smoothing level (Gaussian cascade)",
                                         info="0 off, 4 = v3-tuned 101/61/31, 6 = heaviest")
                        kernels = gr.Textbox(value=", ".join(str(k) for k in st.cfg.refine.gaussian_kernels),
                                             label="Gaussian kernel sizes (comma separated, odd; press Enter)")
            with gr.Accordion("Switches", open=True):
                for p in CHECKS:
                    ctl[p] = gr.Checkbox(value=st.cfg.get(p), label=LABELS[p])
                for p in DROPS:
                    ctl[p] = gr.Dropdown(CHOICES[p], value=st.cfg.get(p), label=LABELS[p])
            frame_idx = gr.Slider(0, 11, value=0, step=1, label="Preview frame")
        with gr.Column(scale=3):
            with gr.Tabs():
                # =============================================================== LIVE EDITOR
                with gr.Tab("Live editor"):
                    prev_img = gr.Image(label="Original | Anaglyph (red-cyan glasses)", height=380)
                    stats = gr.Markdown("")
                    stages = gr.Gallery(label="Stages", columns=3, height=300, object_fit="contain")
                    with gr.Accordion("Scene analysis (measured)", open=False):
                        analysis = gr.JSON(label="Image + depth + artifact-risk measurements")
                    with gr.Row():
                        autocal = gr.Button("Auto-calibrate (recommend settings)")
                        scene_dd = gr.Dropdown(["auto-detect"] + SCENE_TYPES, value="auto-detect", label="Scene type")
                    cal_report = gr.Textbox(label="Calibration report (every value says why)", lines=7, interactive=False)
                    with gr.Accordion("Reference matching (heuristic, not exact)", open=False):
                        gr.Markdown("Upload a **red/cyan anaglyph** image or clip. The reference's R-minus-cyan statistics "
                                    "drive heuristic rules, then strength is fitted in a closed loop on the preview frame. "
                                    "Colour content affects the statistic, so treat the result as an approximation.")
                        ref_file = gr.File(label="Reference anaglyph (image/video)")
                        ref_btn = gr.Button("Match to reference")
                        ref_report = gr.Textbox(label="Reference report", lines=6, interactive=False)
                    with gr.Row():
                        render_btn = gr.Button("Export current media (global settings)", variant="primary")
                        cancel_btn = gr.Button("Cancel render", variant="stop")
                    out_log = gr.Textbox(label="Export log", lines=3, interactive=False)
                    out_files = gr.File(label="Output files", file_count="multiple")
                    out_vid = gr.Video(label="Result")

                # =============================================================== MATH DASHBOARD
                with gr.Tab("Math dashboard") as dash_tab:
                    dash = build_dashboard()

                # =============================================================== EXPLORATION
                with gr.Tab("Mathematics exploration") as expl_tab:
                    expl = build_exploration()

                # =============================================================== SCENES
                with gr.Tab("Scenes (video)"):
                    gr.Markdown("Scenes are detected from the video. Select a scene, tune the sidebar sliders, press "
                                "**Save sliders to scene**. Rendering ramps parameters over `video.transition_frames` after each cut "
                                "and resets temporal state at the cut.")
                    with gr.Row():
                        gl_btn = gr.Button("Use current sliders as GLOBAL settings (baseline for scene overrides)")
                        gl_msg = gr.Markdown("")
                    scene_gal = gr.Gallery(label="Scenes (click to select)", columns=6, height=170, object_fit="cover")
                    scene_info = gr.Markdown("No video loaded.")
                    with gr.Row():
                        sc_save = gr.Button("Save sliders to scene")
                        sc_clear = gr.Button("Clear scene override")
                        sc_cal = gr.Button("Auto-calibrate this scene")
                        sc_prev = gr.Button("Preview scene (3 frames)")
                    scene_prev = gr.Image(label="Scene preview", height=420)
                    timeline = gr.Plot(label="Timeline")
                    sc_render = gr.Button("Render video with per-scene settings", variant="primary")
                    sc_log = gr.Textbox(label="Log", lines=3, interactive=False)
                    sc_files = gr.File(label="Output files", file_count="multiple")
                    sc_vid = gr.Video(label="Result")

    ctl_comps = [ctl[p] for p in ALL_PATHS]
    all_in = ctl_comps + [blur, kernels]

    # ------------------------------------------------------------- helpers
    def build_cfg(*vals) -> SmartDepthConfig:
        st.cfg = values_to_cfg(st.cfg, list(vals))
        return st.cfg

    def push(cfg: SmartDepthConfig):
        st.cfg = cfg
        return cfg_values(cfg)

    dash_out = dash_outputs(dash)
    prev_out = [prev_img, stats, stages, analysis] + dash_out
    dash_extra = [dash["cmp_view"], dash["cmp_mode"], dash["mx"], dash["my"]]
    pv_in = [frame_idx] + all_in + dash_extra
    n_all = len(all_in)

    def _update(idx, args, force=False):
        """ONE handler for every parameter/frame change: pipeline (only if needed) + live preview + dashboard."""
        if st.media is None:
            return [None, "Load media first.", [], {}] + [gr.skip()] * len(dash_out)
        vals, (cmp_view, cmp_mode, mx, my) = list(args[:n_all]), args[n_all:]
        cfg = build_cfg(*vals)
        out = ds.update(cfg, idx, force=force)
        r = out["result"]
        comp = side_by_side((bgr2rgb(r.original), "ORIGINAL"), (bgr2rgb(r.anaglyph), "ANAGLYPH"))
        lim = max(float(np.abs(r.disparity).max()), 1.0)
        gal = [(colorize_depth(r.depth_raw), "raw depth"), (colorize_depth(r.depth_final), "final depth"),
               (colorize_disparity(r.disparity, lim), "disparity (+near red / -far blue)"),
               (bgr2rgb(r.left), "left"), (bgr2rgb(r.right), "right"), (hole_overlay(r.left_pre, r.holes_left), "holes (left)")]
        an = analyzer.analyze([r.original], [r.depth_raw], r)
        live = [comp, stats_md(st, r), gal, json.loads(json.dumps(an, default=float))]
        return live + dui.dash_updates(ds, cfg, idx, out, cmp_view, cmp_mode, mx, my)

    def do_preview(idx, *args):
        return _update(idx, args)

    def do_refresh(idx, *args):
        return _update(idx, args, force=True)

    def scenes_gallery():
        m = st.media
        if not m or not m.scenes:
            return []
        return [(s["thumbnail"], f"Scene {s['id'] + 1}  {s['start_sec']}s-{s['end_sec']}s" +
                 ("  [custom]" if s["id"] in st.scene_overrides else "")) for s in m.scenes if s["thumbnail"] is not None]

    def timeline_fig():
        m = st.media
        fig, ax = plt.subplots(figsize=(10, 1.6))
        if not m or not m.scenes:
            ax.text(0.5, 0.5, "no scenes (image or no video loaded)", ha="center")
            ax.set_axis_off()
            return fig
        tot = m.scenes[-1]["end_frame"]
        for s in m.scenes:
            custom = s["id"] in st.scene_overrides
            ax.barh(0, s["n_frames"], left=s["start_frame"], color="#34d399" if custom else "#64748b", edgecolor="white")
            ax.text(s["start_frame"] + s["n_frames"] / 2, 0, f"{s['id'] + 1}" + ("*" if custom else ""), ha="center", va="center", color="white")
        ax.set_xlim(0, tot)
        ax.set_yticks([])
        ax.set_xlabel("frame   (green* = per-scene override, grey = global)")
        fig.tight_layout()
        return fig

    def scene_text(i):
        m = st.media
        if not m or not m.scenes:
            return "No video loaded."
        s = m.scenes[int(i)]
        ov = st.scene_overrides.get(int(i))
        return (f"**Scene {s['id'] + 1}** frames {s['start_frame']}-{s['end_frame']} ({s['start_sec']}s-{s['end_sec']}s)  \n" +
                (("override: `" + json.dumps({k.split('.')[-1]: v for k, v in ov.items()}) + "`") if ov else "uses global settings"))

    # ------------------------------------------------------------- load
    def do_load(file, mdl, size):
        if file is None:
            return ("Upload a file first.",) + (gr.update(),) * 5
        st.preview_max_dim = int(size)
        path = file if isinstance(file, str) else getattr(file, "name", str(file))
        try:
            msg = st.load_model(mdl)
            m = st.load_media(path)
            ds.reset()
        except Exception as e:  # noqa: BLE001
            return (f"Error: {e}",) + (gr.update(),) * 5
        info = (f"**{m.name}**  {m.kind}  {m.size[0]}x{m.size[1]}" +
                (f"  {m.fps:.1f} fps  {m.n_frames} frames  {len(m.scenes)} scene(s)" if m.kind == "video" else "") +
                f"  \nDepth: {msg}")
        return (info, gr.update(maximum=max(0, len(m.frames) - 1), value=0), scenes_gallery(), scene_text(0), timeline_fig(), 0)

    load_btn.click(do_load, [upload, model, psize], [status, frame_idx, scene_gal, scene_info, timeline, scene_sel]
                   ).then(do_preview, pv_in, prev_out)

    # ------------------------------------------------------------- live events
    gr.on([c.release for c in ctl_comps if isinstance(c, gr.Slider)], do_preview, pv_in, prev_out)
    blur.release(lambda lvl: ", ".join(str(k) for k in level_to_kernels(lvl)), [blur], [kernels]).then(do_preview, pv_in, prev_out)
    for c in ctl_comps:
        if not isinstance(c, gr.Slider):
            c.input(do_preview, pv_in, prev_out)
    frame_idx.release(do_preview, pv_in, prev_out)
    kernels.submit(do_preview, pv_in, prev_out)

    def apply_preset(name):
        base = load_config()   # presets are deltas on the research default ...
        for sec in ("depth", "video", "output"):   # ... but never reset model / export settings
            setattr(base, sec, getattr(st.cfg, sec))
        base.device = st.cfg.device
        return push(base.with_overrides(STUDIO_PRESETS[name]))
    preset.input(apply_preset, [preset], all_in).then(do_preview, pv_in, prev_out)

    def apply_rmode(name, *vals):
        cfg = build_cfg(*vals).with_overrides(REFINE_MODES[name])
        return push(cfg)
    rmode.input(apply_rmode, [rmode] + all_in, all_in).then(do_preview, pv_in, prev_out)

    # ------------------------------------------------------------- calibration
    def do_autocal(scene, *vals):
        if st.media is None:
            return (*[gr.update()] * len(all_in), "Load media first.")
        cfg = build_cfg(*vals)
        frames = st.media.frames if st.media.kind == "video" else st.media.frames * 3
        res = SmartCalibrator(st.ensure_estimator()).calibrate(
            frames[:8], None if scene == "auto-detect" else scene, depths=[st.raw_depth(f) for f in frames[:3]])
        return (*push(cfg.with_overrides(res.overrides)), res.report())
    autocal.click(do_autocal, [scene_dd] + all_in, all_in + [cal_report]).then(do_preview, pv_in, prev_out)

    def do_ref(rfile, idx, *vals):
        if st.media is None or rfile is None:
            return (*[gr.update()] * len(all_in), "Load media and a reference first.")
        from ..core.utils import media_kind, read_image
        rp = rfile if isinstance(rfile, str) else rfile.name
        if media_kind(rp) == "image":
            rframes = [read_image(rp)]
        else:
            cap = cv2.VideoCapture(rp)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            rframes = []
            for i in range(8):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * n / 8))
                ok, f = cap.read()
                if ok:
                    rframes.append(f)
            cap.release()
        fp = fingerprint_frames(rframes)
        cfg = build_cfg(*vals)
        base = {p: cfg.get(p) for p in ("disparity.max_disparity", "disparity.convergence", "disparity.log_k")}
        o = heuristic_overrides(fp, base)
        frame = st.media.frames[int(idx)]
        raw = st.raw_depth(frame)

        def render(ov):
            from ..core.pipeline import SmartDepthPipeline
            return SmartDepthPipeline(cfg.with_overrides(ov), None).run(frame, raw_depth=raw, keep_stages=False).anaglyph
        fit = fit_strength(render, o, fp)
        final = fit["overrides"]
        mine = fingerprint(render(final))
        rep = (f"reference fingerprint: strength={fp['strength']:.1f} range={fp['range']:.0f} balance={fp['balance']:.1f}\n"
               f"heuristic rules -> D={o['disparity.max_disparity']} c={o['disparity.convergence']} k={o['disparity.log_k']}\n"
               "closed-loop strength fit:\n" + "\n".join(f"  iter {h['iter']}: D={h['D']:.1f} strength={h['strength']} (target {h['target']})" for h in fit["history"]) +
               f"\nfinal D={final['disparity.max_disparity']:.1f}; our strength={mine['strength']:.1f} vs reference {fp['strength']:.1f}\n"
               "NOTE: approximation of strength/convergence only; not an exact match.")
        return (*push(cfg.with_overrides(final)), rep)
    ref_btn.click(do_ref, [ref_file, frame_idx] + all_in, all_in + [ref_report]).then(do_preview, pv_in, prev_out)

    # ------------------------------------------------------------- scenes
    def on_scene_select(evt: gr.SelectData):
        i = int(evt.index)
        ov = st.scene_overrides.get(i)
        vals = push(st.cfg.with_overrides(ov)) if ov else cfg_values(st.cfg)
        return (i, scene_text(i), *vals)
    scene_gal.select(on_scene_select, None, [scene_sel, scene_info] + all_in)

    def sc_save_fn(i, *vals):
        if not st.media or not st.media.scenes:
            return "no scenes", scenes_gallery(), timeline_fig()
        cfg = values_to_cfg(st.cfg, list(vals))
        # override = values that differ from the GLOBAL snapshot
        ov = {p: cfg.get(p) for p in ALL_PATHS if cfg.get(p) != _global().get(p)}
        if list(cfg.refine.gaussian_kernels) != list(_global().refine.gaussian_kernels):
            ov["refine.gaussian_kernels"] = list(cfg.refine.gaussian_kernels)
        st.scene_overrides[int(i)] = ov
        return scene_text(i), scenes_gallery(), timeline_fig()

    # global config = config as it was when editing global; keep a snapshot updated whenever we edit with no scene selected
    snap = {"cfg": st.cfg.clone()}

    def _global():
        return snap["cfg"]

    def set_global(*vals):
        snap["cfg"] = values_to_cfg(st.cfg, list(vals))
        return "global snapshot updated"
    gl_btn.click(set_global, all_in, [gl_msg])
    sc_save.click(sc_save_fn, [scene_sel] + all_in, [scene_info, scene_gal, timeline])

    def sc_clear_fn(i):
        st.scene_overrides.pop(int(i), None)
        return scene_text(i), scenes_gallery(), timeline_fig()
    sc_clear.click(sc_clear_fn, [scene_sel], [scene_info, scene_gal, timeline])

    def sc_cal_fn(i, *vals):
        if not st.media or not st.media.scenes:
            return (*[gr.update()] * len(all_in), "no scenes")
        frames = st.media.scene_frames[int(i)]
        res = SmartCalibrator(st.ensure_estimator()).calibrate(frames)
        st.scene_overrides[int(i)] = res.overrides
        return (*cfg_values(_global().with_overrides(res.overrides)), res.report())
    sc_cal.click(sc_cal_fn, [scene_sel] + all_in, all_in + [cal_report]).then(
        lambda i: (scene_text(i), scenes_gallery(), timeline_fig()), [scene_sel], [scene_info, scene_gal, timeline])

    def sc_prev_fn(i):
        if not st.media or not st.media.scenes:
            return None
        cfg = st.effective_cfg(int(i), _global())
        rows = []
        for f in st.media.scene_frames[int(i)]:
            r = st.run_frame(f, cfg)
            rows.append(side_by_side((bgr2rgb(r.original), "ORIGINAL"), (bgr2rgb(r.anaglyph), "ANAGLYPH")))
        return np.vstack(rows)
    sc_prev.click(sc_prev_fn, [scene_sel], [scene_prev])

    # ------------------------------------------------------------- render
    def run_render(use_scenes, *vals, progress=gr.Progress()):
        if st.media is None:
            return "Load media first.", None, None
        st.cfg = values_to_cfg(st.cfg, list(vals)) if not use_scenes else _global()
        st.cancel_flag = False
        out = st.render(use_scenes, progress=lambda d, t, m: progress(d / max(t, 1), desc=m), cancel=lambda: st.cancel_flag)
        vid = next((f for f in out["files"] if f.endswith(".mp4")), None)
        return out["summary"], out["files"], vid

    ev1 = render_btn.click(lambda *v: run_render(False, *v), all_in, [out_log, out_files, out_vid])
    ev2 = sc_render.click(lambda *v: run_render(True, *v), all_in, [sc_log, sc_files, sc_vid])

    def cancel():
        st.cancel_flag = True
    cancel_btn.click(cancel, None, None, cancels=[ev1, ev2])

    # ============================================================= dashboard wiring
    dash_tab.select(do_preview, pv_in, prev_out)          # first visit draws everything; later visits redraw nothing

    dash["refresh"].click(do_refresh, pv_in, prev_out)

    def cmp_refresh(view, mode):
        b, a, cap = ds.compare(view, mode)
        return ((b, a) if b is not None else gr.update(value=None)), cap
    dash["cmp_view"].change(cmp_refresh, [dash["cmp_view"], dash["cmp_mode"]], [dash["cmp"], dash["cmp_cap"]])
    dash["cmp_mode"].change(cmp_refresh, [dash["cmp_view"], dash["cmp_mode"]], [dash["cmp"], dash["cmp_cap"]])
    dash["pin"].click(lambda: ds.pin(), None, None).then(cmp_refresh, [dash["cmp_view"], dash["cmp_mode"]], [dash["cmp"], dash["cmp_cap"]])

    def matrix_refresh(mx, my):
        if ds.cur_result is None:
            return gr.skip(), gr.skip()
        img, md, _ = ds.matrix(ds.cur_cfg, mx, my)
        return img, md
    gr.on([dash["mx"].release, dash["my"].release], matrix_refresh, [dash["mx"], dash["my"]], [dash["m_img"], dash["m_md"]])

    ti = R.GRAPH_IDS.index("temporal")

    def temporal_refresh(n, use_video, idx):
        ds.clip_len, ds.use_video = int(n), bool(use_video)
        if ds.cur_result is None:
            return gr.skip(), gr.skip(), gr.skip()
        arr, sh, det, _ = ds.render_graph("temporal", ds.cur_cfg, idx)
        return arr, sh, det
    t_out = [dash["g_img"][ti], dash["g_short"][ti], dash["g_det"][ti]]
    dash["clip_len"].release(temporal_refresh, [dash["clip_len"], dash["use_video"], frame_idx], t_out)
    dash["use_video"].input(temporal_refresh, [dash["clip_len"], dash["use_video"], frame_idx], t_out)
    dash["expand"].input(lambda v: [gr.update(open=bool(v))] * 9, [dash["expand"]], dash["g_acc"])

    # ============================================================= exploration wiring
    ex_primary = dui.PRIMARY_GRAPH

    def ex_select(path, idx):
        cfg = ds.cur_cfg or st.cfg
        return dui.doc_md(path), dui.slider_update(cfg, path), ds.equation_short(ex_primary.get(path), cfg)
    expl["param"].change(ex_select, [expl["param"], frame_idx], [expl["doc"], expl["slider"], expl["eq"]])
    expl_tab.select(ex_select, [expl["param"], frame_idx], [expl["doc"], expl["slider"], expl["eq"]])

    def ex_apply(path, value, *vals):
        cfg = dui.apply_value(values_to_cfg(st.cfg, list(vals)), path, value)
        return push(cfg)
    expl["slider"].release(ex_apply, [expl["param"], expl["slider"]] + all_in, all_in).then(
        do_preview, pv_in, prev_out).then(
        lambda p, i: ex_render(p, i), [expl["param"], frame_idx],
        [expl["explain"], expl["graph"], expl["sens"], expl["cmp"], expl["table"], expl["eq"]])

    def ex_render(path, idx):
        if ds.cur_result is None or ds.prev_result is None:
            return ("_Load media and move the slider to see the effect._", gr.skip(), gr.skip(), gr.update(value=None), None, gr.skip())
        cfg = ds.cur_cfg
        gid = ex_primary.get(path)
        graph = ds.render_graph(gid, cfg, idx)[0] if gid else gr.skip()
        sens = gr.skip()
        fld = dui.SENS_FIELD.get(path)
        if fld:
            from ..research import graphs as G
            ctx = G.GraphContext(prev_cfg=ds.prev_cfg, result=ds.cur_result, frame_width=ds.cur_result.depth_final.shape[1])
            sens = G.fig_to_array(G.sensitivity_figure(cfg, ctx, fld))
        b, a, _cap = ds.compare("Anaglyph", "Previous change")
        from ..research.metrics import stage_metrics
        m0, m1 = stage_metrics(ds.prev_result), stage_metrics(ds.cur_result)
        keys = ["rel_parallax_near_px", "rel_parallax_far_px", "rel_parallax_range_px", "comfort_ratio_vs_w30", "hole_fraction_left",
                "hole_fraction_right", "depth_smoothness_final", "crop_zoom"]
        import pandas as pd
        table = pd.DataFrame({"metric": keys, "before": [m0[k] for k in keys], "after": [m1[k] for k in keys]})
        return (ds.explain(), graph, sens, (b, a) if b is not None else gr.update(value=None), table, ds.equation_short(gid, cfg))
    return {"all_in": all_in, "preview": do_preview, "ds": ds, "sync_values": cfg_values}

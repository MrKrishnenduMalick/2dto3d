"""Research mode UI. Reads the SAME AppState / config / engine as Studio."""
import json
from typing import List

import gradio as gr
import numpy as np

from ..app_state import AppState
from ..config import PARAM_SPECS, SmartDepthConfig
from ..viz import stage_images
from . import experiments as ex
from . import graphs, surface
from .graphs import GraphContext
from .metrics import stage_metrics


def build_research(st: AppState, studio_bindings=None):
    """Build the self-contained, research-only interface."""
    gr.Markdown(
        "Run reproducible experiments on uploaded images or videos. "
        "Analytical curves are explicitly labelled; processed-data graphs require an actual pipeline run."
    )
    fp = gr.Markdown(f"Configuration fingerprint: `{st.cfg.fingerprint()}`")

    # Research Studio owns media loading; it no longer depends on the commercial editor.
    with gr.Row():
        model = gr.Dropdown(
            choices=["depth-anything-v2-small", "depth-anything-v2-base",
                     "depth-anything-v2-large", "pseudo"],
            value=st.cfg.depth.model, label="Depth backend"
        )
        load_model_btn = gr.Button("Load depth model")
        model_status = gr.Markdown("Model not loaded yet.")
    with gr.Row():
        media_input = gr.File(
            label="Upload research image or video",
            file_types=["image", "video"], type="filepath"
        )
        load_media_btn = gr.Button("Load input", variant="primary")
        media_status = gr.Markdown("No input loaded.")

    def load_backend(name):
        return st.load_model(name)

    load_model_btn.click(load_backend, [model], [model_status])

    def load_input(path):
        if not path:
            raise gr.Error("Upload an image or video first.")
        try:
            media = st.load_media(path)
        except Exception as exc:
            raise gr.Error(f"Could not load input: {exc}")
        return f"Loaded **{media.name}** · {media.kind} · {media.size[0]} × {media.size[1]} · {media.n_frames} frame(s)"

    load_media_btn.click(load_input, [media_input], [media_status])

    # The existing analysis modules below use the same AppState and core pipeline.

    gr.Markdown("Research mode runs the **same engine and the same configuration** as Studio "
                "(see the fingerprint). Nothing here is simulated; every figure/metric is computed from a real run.")
    fp = gr.Markdown(f"config fingerprint `{st.cfg.fingerprint()}`")

    def need():
        if st.media is None:
            raise gr.Error("Load an image or video in Studio first.")

    with gr.Tabs():
        # ------------------------------------------------------------ stages
        with gr.Tab("Pipeline stages"):
            with gr.Row():
                r_idx = gr.Number(value=0, precision=0, label="Selected video frame index")
                run_btn = gr.Button("Run pipeline on this frame", variant="primary")
            gallery = gr.Gallery(label="All stages (processing order)", columns=4, height=520, object_fit="contain")
            with gr.Row():
                sa = gr.Dropdown([], label="Compare A")
                sb = gr.Dropdown([], label="Compare B")
            cmp_img = gr.Image(label="Side by side", height=360)
            metrics_json = gr.JSON(label="Measured metrics")
            state_stages = gr.State({})

            def run_stages(idx):
                need()
                r = st.preview(idx, st.cfg)
                imgs = stage_images(r)
                names = list(imgs)
                return ([(v, k) for k, v in imgs.items()], gr.update(choices=names, value=names[1]),
                        gr.update(choices=names, value=names[-1]), imgs, stage_metrics(r),
                        f"config fingerprint `{st.cfg.fingerprint()}`")
            run_btn.click(run_stages, [r_idx], [gallery, sa, sb, state_stages, metrics_json, fp])

            def compare(a, b, imgs):
                if not imgs or a not in imgs or b not in imgs:
                    return None
                h = min(imgs[a].shape[0], imgs[b].shape[0])
                import cv2
                rs = lambda x: cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h))
                from ..viz import side_by_side
                return side_by_side((rs(imgs[a]), a), (rs(imgs[b]), b))
            sa.change(compare, [sa, sb, state_stages], [cmp_img])
            sb.change(compare, [sa, sb, state_stages], [cmp_img])

        # ------------------------------------------------------------ graphs
        with gr.Tab("Mathematical graphs"):
            g_dd = gr.Dropdown(list(graphs.GRAPHS), value=list(graphs.GRAPHS)[0], label="Graph")
            g_btn = gr.Button("Draw from current parameters", variant="primary")
            g_plot = gr.Plot(label="Graph")
            eq = gr.Markdown("Pick a graph. For the live 3x3 dashboard with equations, use Studio > Math dashboard.",
                             latex_delimiters=[{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}])

            def draw(name):
                from ..dashboard.equations import equation_block
                r = st.last_result
                ctx = graphs.GraphContext(result=r, frame_width=r.depth_final.shape[1] if r is not None else None,
                                          frame_label=st.media.name if st.media else "")
                try:
                    fig = graphs.make_graph(name, st.cfg, r, st.last_seq, ctx)
                except ValueError as e:
                    raise gr.Error(str(e))
                return fig, equation_block(graphs.NAME_TO_ID[name], st.cfg, ctx)
            g_btn.click(draw, [g_dd], [g_plot, eq])

            gr.Markdown("### All nine research graphs — synchronized to the selected frame")
            gr.Markdown("This refresh runs the selected frame through the real pipeline, then updates each graph and its equation from the same active configuration and StageResult.")
            all_graphs_btn = gr.Button("Update all 9 graphs and equations", variant="primary")
            all_graph_plots, all_graph_eqs = [], []
            graph_names = list(graphs.GRAPHS)
            for row in range(3):
                with gr.Row():
                    for col in range(3):
                        graph_name = graph_names[row * 3 + col]
                        with gr.Column(min_width=300):
                            all_graph_plots.append(gr.Plot(label=graph_name))
                            all_graph_eqs.append(gr.Markdown(latex_delimiters=[{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]))

            def draw_all_for_frame(idx):
                need()
                frame_index = max(0, int(idx or 0))
                result = st.preview(frame_index, st.cfg)
                ctx = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                   frame_label=f"Frame {frame_index}")
                plots, equations_out = [], []
                from ..dashboard.equations import equation_block
                for name in graph_names:
                    gid = graphs.NAME_TO_ID[name]
                    plots.append(graphs.make_graph(name, st.cfg, result, st.last_seq, ctx))
                    equations_out.append(equation_block(gid, st.cfg, ctx))
                return plots + equations_out

            all_graphs_btn.click(draw_all_for_frame, [r_idx], all_graph_plots + all_graph_eqs)

            gr.Markdown("### Live research parameter controls")
            gr.Markdown("Release a slider to update the shared configuration, process the selected frame, and refresh the processed image, all nine graphs, and all nine equations from the same run.")
            with gr.Row():
                live_disparity = gr.Slider(1, 100, value=st.cfg.disparity.max_disparity, step=1, label="Maximum disparity")
                live_convergence = gr.Slider(0, 1, value=st.cfg.disparity.convergence, step=0.01, label="Convergence")
                live_gamma = gr.Slider(0.2, 3, value=st.cfg.refine.depth_gamma, step=0.05, label="Depth gamma")
            live_image = gr.Image(label="Processed frame — current research parameters", height=320)
            live_status = gr.Markdown("Move a control and release to run the real pipeline.")

            def live_update(idx, max_disp, convergence, gamma):
                need()
                st.cfg = st.cfg.with_overrides({
                    "disparity.max_disparity": int(max_disp),
                    "disparity.convergence": float(convergence),
                    "refine.depth_gamma": float(gamma),
                })
                frame_index = max(0, int(idx or 0))
                result = st.preview(frame_index, st.cfg)
                ctx = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                   frame_label=f"Frame {frame_index}")
                from ..dashboard.equations import equation_block
                plots, equations_out = [], []
                for name in graph_names:
                    gid = graphs.NAME_TO_ID[name]
                    plots.append(graphs.make_graph(name, st.cfg, result, st.last_seq, ctx))
                    equations_out.append(equation_block(gid, st.cfg, ctx))
                from ..viz import bgr2rgb
                preview = bgr2rgb(result.anaglyph)
                message = (f"Updated frame {frame_index}. Config fingerprint: `{st.cfg.fingerprint()}`. "
                           "Image, graphs and equations use the same processed result and active configuration.")
                result_values = [preview, message, f"config fingerprint `{st.cfg.fingerprint()}`"] + plots + equations_out
                if studio_bindings is not None:
                    result_values += studio_bindings["sync_values"](st.cfg)
                return result_values

            live_inputs = [r_idx, live_disparity, live_convergence, live_gamma]
            live_outputs = [live_image, live_status, fp] + all_graph_plots + all_graph_eqs
            if studio_bindings is not None:
                live_outputs += studio_bindings["all_in"]
            live_disparity.release(live_update, live_inputs, live_outputs)
            live_convergence.release(live_update, live_inputs, live_outputs)
            live_gamma.release(live_update, live_inputs, live_outputs)

            gr.Markdown("### Research configuration presets")
            gr.Markdown("Save or reload the exact parameter configuration as JSON. Loading a preset refreshes the selected-frame preview, all nine graphs/equations, and the linked 3D Processing controls.")
            with gr.Row():
                save_preset_btn = gr.Button("Save current research preset")
                preset_download = gr.File(label="Saved configuration JSON")
                preset_upload = gr.File(label="Load configuration JSON", file_types=[".json"])
                load_preset_btn = gr.Button("Load preset")

            def save_research_preset():
                import tempfile
                handle = tempfile.NamedTemporaryFile(prefix="smartdepth3d_research_", suffix=".json", delete=False)
                with handle:
                    json.dump(st.cfg.to_dict(), handle, indent=2)
                return handle.name

            save_preset_btn.click(save_research_preset, None, [preset_download])

            def load_research_preset(file_obj, idx):
                need()
                if not file_obj:
                    raise gr.Error("Choose a research configuration JSON file first.")
                path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", None)
                if not path:
                    raise gr.Error("Could not access the selected JSON file.")
                try:
                    with open(path, "r", encoding="utf-8") as stream:
                        candidate = SmartDepthConfig.from_dict(json.load(stream))
                except Exception as exc:
                    raise gr.Error(f"Invalid SmartDepth3D configuration: {exc}")
                st.cfg = candidate
                frame_index = max(0, int(idx or 0))
                result = st.preview(frame_index, st.cfg)
                ctx = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                   frame_label=f"Frame {frame_index}")
                from ..dashboard.equations import equation_block
                plots, equations_out = [], []
                for name in graph_names:
                    gid = graphs.NAME_TO_ID[name]
                    plots.append(graphs.make_graph(name, st.cfg, result, st.last_seq, ctx))
                    equations_out.append(equation_block(gid, st.cfg, ctx))
                from ..viz import bgr2rgb
                values = [bgr2rgb(result.anaglyph), f"Loaded preset on frame {frame_index}. Config fingerprint: `{st.cfg.fingerprint()}`.",
                          f"config fingerprint `{st.cfg.fingerprint()}`"] + plots + equations_out
                values += [st.cfg.disparity.max_disparity, st.cfg.disparity.convergence, st.cfg.refine.depth_gamma]
                if studio_bindings is not None:
                    values += studio_bindings["sync_values"](st.cfg)
                return values

            preset_outputs = [live_image, live_status, fp] + all_graph_plots + all_graph_eqs + [live_disparity, live_convergence, live_gamma]
            if studio_bindings is not None:
                preset_outputs += studio_bindings["all_in"]
            load_preset_btn.click(load_research_preset, [preset_upload, r_idx], preset_outputs)

        # ------------------------------------------------------------ 3D
        with gr.Tab("3D depth surface"):
            with gr.Row():
                s_stage = gr.CheckboxGroup(["raw", "refined", "normalized", "foreground", "final"], value=["raw", "final"],
                                           label="Depth maps to show (compare side by side)")
                s_tex = gr.Checkbox(True, label="Texture with original image")
            with gr.Row():
                s_res = gr.Slider(32, 224, value=96, step=8, label="Surface resolution (grid width)")
                s_z = gr.Slider(0.05, 1.0, value=0.35, step=0.05, label="Depth exaggeration")
                s_el = gr.Slider(0, 85, value=35, step=1, label="Elevation")
                s_az = gr.Slider(-180, 180, value=-60, step=1, label="Azimuth")
            s_btn = gr.Button("Build surface from current frame", variant="primary")
            with gr.Row():
                s_img = gr.Image(label="Original", height=300, scale=1)
                s_plot = gr.Plot(label="Interactive (drag = rotate, wheel = zoom)", scale=3)

            def surf(stages_, tex, res, z, el, az):
                need()
                r = st.last_result or st.preview(0, st.cfg)
                m = {"raw": r.depth_raw, "refined": r.depth_refined, "normalized": r.depth_normalized,
                     "foreground": r.depth_foreground, "final": r.depth_final}
                if not stages_:
                    raise gr.Error("select at least one depth map")
                fig = surface.depth_surface([(k, m[k]) for k in stages_], r.original, res, z, tex, el, az)
                import cv2
                return cv2.cvtColor(r.original, cv2.COLOR_BGR2RGB), fig
            s_btn.click(surf, [s_stage, s_tex, s_res, s_z, s_el, s_az], [s_img, s_plot])

        # ------------------------------------------------------------ experiments
        with gr.Tab("Experiments & ablations"):
            names = list(ex.VARIANTS)
            e_sel = gr.CheckboxGroup(names, value=["complete_smartdepth3d", "naive_baseline", "no_depth_refinement",
                                                   "no_temporal_stabilization", "hard_shifting"],
                                     label="Variants (each = same pipeline + overrides)")
            gr.Markdown("\n".join(f"- `{k}`: {v[0]}" for k, v in ex.VARIANTS.items()))
            with gr.Row():
                e_start = gr.Number(0, label="Start frame (video)", precision=0)
                e_n = gr.Slider(1, 16, value=6, step=1, label="Consecutive frames (>=2 enables temporal metrics)")
            e_run = gr.Button("Run experiments", variant="primary")
            e_table = gr.Dataframe(label="Measured results", wrap=True)
            e_grid = gr.Image(label="Anaglyph per variant", height=420)
            e_zip = gr.File(label="Experiment export (zip: configs, inputs, outputs, metrics, intermediates)")

            def run_ex(sel, start, n, progress=gr.Progress()):
                need()
                if not sel:
                    raise gr.Error("pick variants")
                frames = st.load_clip(int(start), int(n))
                depths = [st.raw_depth(f) for f in frames]
                out = ex.run_experiments(st.cfg, sel, frames, depths, st.media.name, "experiments", st.estimator.model_type,
                                         progress=lambda d, m: progress(d, desc=m))
                import pandas as pd
                df = pd.DataFrame(out["rows"])
                keep = [c for c in ("variant", "hole_fraction_left", "hole_fraction_right", "rel_parallax_range_px",
                                    "comfort_ratio_vs_w30", "depth_smoothness_final", "flicker_depth_raw",
                                    "flicker_depth_final", "time_pipeline_excl_depth_net_s", "mae_vs_reference_variant") if c in df]
                return df[keep], out["grid"], ex.zip_experiment(out["root"])
            e_run.click(run_ex, [e_sel, e_start, e_n], [e_table, e_grid, e_zip])

            gr.Markdown("### Parameter sweep (one parameter, real pipeline runs)")
            with gr.Row():
                w_par = gr.Dropdown([p for p in PARAM_SPECS if p.split(".")[0] in ("disparity", "refine", "stereo")],
                                    value="disparity.max_disparity", label="Parameter")
                w_vals = gr.Textbox("20,30,40,50", label="Values (comma separated)")
                w_btn = gr.Button("Sweep")
            w_table = gr.Dataframe(label="Sweep results")

            def sweep(p, vals):
                need()
                try:
                    vs = [float(v) for v in vals.split(",") if v.strip()]
                except ValueError:
                    raise gr.Error("values must be numbers")
                f = st.media.frames[0]
                import pandas as pd
                return pd.DataFrame(ex.parameter_sweep(st.cfg, p, vs, f, st.raw_depth(f)))
            w_btn.click(sweep, [w_par, w_vals], [w_table])

        # ------------------------------------------------------------ parameters
        with gr.Tab("Parameters"):
            gr.Markdown("Edit with `path=value` lines (same config object Studio uses), e.g. `disparity.max_disparity=40`.")
            p_txt = gr.Textbox(lines=4, label="Overrides")
            p_btn = gr.Button("Apply")
            p_json = gr.JSON(value=st.cfg.to_dict(), label="Active configuration")
            p_msg = gr.Markdown("")

            def apply(txt):
                o = {}
                for line in txt.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        try:
                            o[k.strip()] = json.loads(v.strip())
                        except json.JSONDecodeError:
                            o[k.strip()] = v.strip()
                try:
                    st.cfg = st.cfg.with_overrides(o)
                except Exception as e:  # noqa: BLE001
                    raise gr.Error(str(e))
                return st.cfg.to_dict(), f"applied {len(o)} override(s); fingerprint `{st.cfg.fingerprint()}` (Studio sliders refresh on next preset/load)"
            p_btn.click(apply, [p_txt], [p_json, p_msg])

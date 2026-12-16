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
    """Self-contained research-only Gradio interface."""
    gr.Markdown(
        "Research Studio collects reproducible evidence from the SmartDepth3D pipeline. "
        "Analytical curves are distinguished from measurements that require a real input run."
    )
    fp = gr.Markdown(f"Configuration fingerprint: `{st.cfg.fingerprint()}`")

    with gr.Row():
        model = gr.Dropdown(
            choices=["depth-anything-v2-small", "depth-anything-v2-base",
                     "depth-anything-v2-large", "pseudo"],
            value=st.cfg.depth.model, label="Depth backend"
        )
        load_model_btn = gr.Button("Load depth model")
        model_status = gr.Markdown("Model not loaded.")
    with gr.Row():
        media_input = gr.File(label="Research input (image/video)", file_types=["image", "video"], type="filepath")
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

    def need():
        if st.media is None:
            raise gr.Error("Load an image or video in Research Studio first.")

        # ------------------------------------------------------------ stages
        with gr.Tab("Pipeline results"):
            with gr.Row():
                r_idx = gr.Number(value=0, precision=0, label="Selected frame index")
                run_btn = gr.Button("Run pipeline", variant="primary")
            gallery = gr.Gallery(label="Actual pipeline stages", columns=4, height=480, object_fit="contain")
            with gr.Row():
                sa = gr.Dropdown([], label="Compare stage A")
                sb = gr.Dropdown([], label="Compare stage B")
            cmp_img = gr.Image(label="Stage comparison", height=320)
            metrics_json = gr.JSON(label="Measured pipeline metrics")
            state_stages = gr.State({})

            def run_stages(idx):
                need()
                result = st.preview(idx, st.cfg)
                images = stage_images(result)
                names = list(images)
                return ([(value, key) for key, value in images.items()],
                        gr.update(choices=names, value=names[1]),
                        gr.update(choices=names, value=names[-1]),
                        images, stage_metrics(result),
                        f"Configuration fingerprint: `{st.cfg.fingerprint()}`")
            run_btn.click(run_stages, [r_idx], [gallery, sa, sb, state_stages, metrics_json, fp])

            def compare_stages(a, b, images):
                if not images or a not in images or b not in images:
                    return None
                import cv2
                from ..viz import side_by_side
                height = min(images[a].shape[0], images[b].shape[0])
                resize = lambda image: cv2.resize(image, (int(image.shape[1] * height / image.shape[0]), height))
                return side_by_side((resize(images[a]), a), (resize(images[b]), b))
            sa.change(compare_stages, [sa, sb, state_stages], [cmp_img])
            sb.change(compare_stages, [sa, sb, state_stages], [cmp_img])

        # ------------------------------------------------------------ graphs
        with gr.Tab("Equations, graphs & verification"):
            gr.Markdown(
                "Change the equation parameters below. The theoretical curve and the production "
                "implementation curve are sampled on the same X values, then compared numerically."
            )
            with gr.Row():
                graph_select = gr.Dropdown(choices=list(graphs.GRAPHS), value=list(graphs.GRAPHS)[0], label="Research equation / algorithm")
                disparity_control = gr.Slider(1, 100, value=st.cfg.disparity.max_disparity, step=1, label="Maximum disparity")
                convergence_control = gr.Slider(0, 1, value=st.cfg.disparity.convergence, step=0.01, label="Convergence")
                exponent_control = gr.Slider(0.2, 2, value=st.cfg.disparity.exponent, step=0.05, label="Exponent")
            with gr.Row():
                log_weight_control = gr.Slider(0, 1, value=st.cfg.disparity.log_weight, step=0.05, label="Log / power blend")
                log_k_control = gr.Slider(0.1, 10, value=st.cfg.disparity.log_k, step=0.1, label="Log strength")
                run_graph_btn = gr.Button("Update equation and algorithm graphs", variant="primary")
            equation_view = gr.Markdown()
            verification_view = gr.JSON(label="Equation / implementation comparison")
            graph_view = gr.Plot(label="Theoretical and implementation curves")
            xy_table = gr.Dataframe(
                headers=["X", "Equation Y", "Implementation Y", "Absolute error"],
                datatype=["number", "number", "number", "number"],
                interactive=False, label="Numerical X/Y values"
            )
            graph_csv = gr.File(label="Download graph data (CSV)")
            graph_png = gr.File(label="Download graph (PNG)")

            def graph_analysis(name, max_disp, convergence, exponent, log_weight, log_k):
                import csv
                import os
                import tempfile
                from ..core.disparity import transfer_curve, effective_D
                from ..dashboard.equations import equation_block
                from .graph_data import graph_dataframe
                st.cfg = st.cfg.with_overrides({
                    "disparity.max_disparity": int(max_disp),
                    "disparity.convergence": float(convergence),
                    "disparity.exponent": float(exponent),
                    "disparity.log_weight": float(log_weight),
                    "disparity.log_k": float(log_k),
                })
                cfg = st.cfg
                # Mathematical and implementation outputs share the exact implementation domain.
                x = np.linspace(0.0, 1.0, 501, dtype=np.float32)
                d_eff = effective_D(cfg.disparity, st.media.frames[0].shape[1] if st.media else cfg.disparity.reference_width)
                implementation = np.asarray(transfer_curve(x, cfg.disparity, d_eff), dtype=np.float64)
                # Independent scalar equation evaluation, mirroring the documented mathematical definition.
                c0 = float(cfg.disparity.convergence)
                g0 = float(cfg.disparity.exponent)
                a0 = float(cfg.disparity.log_weight)
                k0 = float(cfg.disparity.log_k)
                m0 = max(c0, 1.0 - c0)
                def f_value(value):
                    value = np.maximum(np.asarray(value, dtype=np.float64), 0.0)
                    log_part = np.log1p(k0 * value) / np.log1p(k0)
                    return a0 * log_part + (1.0 - a0) * np.power(value, g0)
                numerator = np.sign(x.astype(np.float64) - c0) * (d_eff / 2.0) * f_value(np.abs(x - c0))
                equation_y = numerator / (f_value(m0) + 1e-8)
                # Use the pipeline's result only for graphs that are based on processed media.
                result = None
                if st.media is not None:
                    frame_index = 0
                    result = st.preview(frame_index, cfg)
                context = GraphContext(
                    result=result,
                    frame_width=result.depth_final.shape[1] if result is not None else
                                (st.media.frames[0].shape[1] if st.media else None),
                    frame_label=st.media.name if st.media else "Analytical domain"
                )
                figure = graphs.make_graph(name, cfg, result, st.last_seq, context)
                # For disparity graphs, overlay the independent equation and exact production implementation.
                if graphs.NAME_TO_ID.get(name) == "depth_disparity":
                    ax = figure.axes[0]
                    ax.clear()
                    ax.plot(x, equation_y, label="Mathematical equation", linewidth=2)
                    ax.plot(x, implementation, "--", label="Production transfer_curve()", linewidth=1.8)
                    ax.set_title("Equation vs production implementation")
                    ax.set_xlabel("Normalized depth x")
                    ax.set_ylabel("Disparity shift (pixels)")
                    ax.grid(True, alpha=0.25)
                    ax.legend()
                error = equation_y - implementation
                import matplotlib.pyplot as plt
                fd_csv, csv_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".csv")
                os.close(fd_csv)
                with open(csv_path, "w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["x", "equation_y", "implementation_y", "absolute_error"])
                    writer.writerows(zip(x.tolist(), equation_y.tolist(), implementation.tolist(), np.abs(error).tolist()))
                fd_png, png_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".png")
                os.close(fd_png)
                figure.savefig(png_path, dpi=200, bbox_inches="tight")
                plt.close(figure)
                equation_text = equation_block("depth_disparity", cfg, context)
                verification = {
                    "comparison": "Independent scalar equation vs production transfer_curve",
                    "max_absolute_error_px": float(np.max(np.abs(error))),
                    "mean_absolute_error_px": float(np.mean(np.abs(error))),
                    "rmse_px": float(np.sqrt(np.mean(error ** 2))),
                    "domain": "x in [0, 1], 501 samples",
                    "effective_max_disparity_px": float(d_eff),
                    "configuration_fingerprint": cfg.fingerprint(),
                }
                values = np.column_stack([x, equation_y, implementation, np.abs(error)]).tolist()
                return equation_text, verification, figure, values, csv_path, png_path

            graph_inputs = [graph_select, disparity_control, convergence_control, exponent_control,
                            log_weight_control, log_k_control]
            graph_outputs = [equation_view, verification_view, graph_view, xy_table, graph_csv, graph_png]
            run_graph_btn.click(graph_analysis, graph_inputs, graph_outputs)
            for control in (disparity_control, convergence_control, exponent_control, log_weight_control, log_k_control):
                control.release(graph_analysis, graph_inputs, graph_outputs)

        # ------------------------------------------------------------ research data export
        with gr.Tab("Research data export"):
            gr.Markdown("Export exact plotted X/Y coordinates, graph images, experiment archives, and the paper-oriented graph report.")
            with gr.Row():
                export_workbook_btn = gr.Button("Export all graph data (.xlsx)")
                workbook_file = gr.File(label="Graph data workbook")
                export_graphs_btn = gr.Button("Export all graphs (.zip)")
                graphs_file = gr.File(label="Graph PNG archive")
            with gr.Row():
                export_pdf_btn = gr.Button("Export paper graph report (.pdf)")
                pdf_file = gr.File(label="Paper graph report")

            def export_workbook():
                need()
                result = st.last_result or st.preview(0, st.cfg)
                context = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                       frame_label=st.media.name)
                from .graph_data import export_all_graphs
                return export_all_graphs(st.cfg, result, st.last_seq, context)

            def export_graph_archive():
                need()
                result = st.last_result or st.preview(0, st.cfg)
                context = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                       frame_label=st.media.name)
                from .graph_data import export_all_graphs_png
                return export_all_graphs_png(st.cfg, result, st.last_seq, context)

            def export_pdf():
                need()
                result = st.last_result or st.preview(0, st.cfg)
                context = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                       frame_label=st.media.name)
                from .paper_export import export_paper_table_pdf
                return export_paper_table_pdf(st.cfg, result, st.last_seq, context)

            export_workbook_btn.click(export_workbook, None, [workbook_file])
            export_graphs_btn.click(export_graph_archive, None, [graphs_file])
            export_pdf_btn.click(export_pdf, None, [pdf_file])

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

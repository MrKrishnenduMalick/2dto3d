"""Research-only Gradio interface for reproducible SmartDepth3D experiments."""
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


def build_research(st: AppState):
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

    with gr.Tabs():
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
            with gr.Row():
                smooth_control = gr.Slider(0, 31, value=st.cfg.disparity.smooth_kernel, step=2, label="Disparity smoothing kernel")
                bilateral_d_control = gr.Slider(1, 31, value=st.cfg.refine.bilateral_d, step=2, label="Bilateral diameter")
                bilateral_color_control = gr.Slider(1, 255, value=st.cfg.refine.bilateral_sigma_color, step=1, label="Bilateral colour sigma")
                bilateral_space_control = gr.Slider(1, 255, value=st.cfg.refine.bilateral_sigma_space, step=1, label="Bilateral space sigma")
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

            def graph_analysis(name, max_disp, convergence, exponent, log_weight, log_k, smooth_kernel, bilateral_d, bilateral_color, bilateral_space):
                import csv
                import os
                import tempfile
                from ..core.disparity import transfer_curve, effective_D
                from ..dashboard.equations import equation_block
                from .graph_data import graph_dataframe

                # Keep the selected parameters as the active configuration for all subsequent exports.
                st.cfg = st.cfg.with_overrides({
                    "disparity.max_disparity": int(max_disp),
                    "disparity.convergence": float(convergence),
                    "disparity.exponent": float(exponent),
                    "disparity.log_weight": float(log_weight),
                    "disparity.log_k": float(log_k),
                    "disparity.smooth_kernel": int(smooth_kernel),
                    "refine.bilateral_d": int(bilateral_d),
                    "refine.bilateral_sigma_color": float(bilateral_color),
                    "refine.bilateral_sigma_space": float(bilateral_space),
                })
                cfg = st.cfg
                graph_id = graphs.NAME_TO_ID[name]
                result = None
                if st.media is not None:
                    result = st.preview(0, cfg)
                elif graph_id in ("depth_hist", "disp_hist", "foreground"):
                    raise gr.Error("This graph requires a loaded image/video and an actual pipeline run.")

                context = GraphContext(
                    result=result,
                    frame_width=result.depth_final.shape[1] if result is not None else
                                (st.media.frames[0].shape[1] if st.media else cfg.disparity.reference_width or None),
                    frame_label=st.media.name if st.media else "Analytical domain"
                )
                try:
                    figure = graphs.make_graph(name, cfg, result, st.last_seq, context)
                    table = graph_dataframe(name, cfg, result, st.last_seq, context)
                except ValueError as exc:
                    raise gr.Error(str(exc))

                # The disparity transfer has an independent scalar evaluator. Other graphs
                # export their own plotted X/Y series and are explicitly labelled as visual
                # analysis until a separate parity evaluator exists for their algorithms.
                if graph_id == "depth_disparity":
                    x = np.linspace(0.0, 1.0, 501, dtype=np.float32)
                    frame_width = context.frame_width
                    d_eff = effective_D(cfg.disparity, frame_width)
                    implementation_y = np.asarray(
                        transfer_curve(x, cfg.disparity, frame_width), dtype=np.float64
                    ) * 2.0
                    c0 = float(cfg.disparity.convergence)
                    g0 = float(cfg.disparity.exponent)
                    a0 = float(cfg.disparity.log_weight)
                    k0 = float(cfg.disparity.log_k)
                    m0 = max(c0, 1.0 - c0)

                    def f_value(value):
                        value = np.maximum(np.asarray(value, dtype=np.float64), 0.0)
                        log_part = np.log1p(k0 * value) / (np.log1p(k0) + 1e-8)
                        return a0 * log_part + (1.0 - a0) * np.power(value, g0)

                    equation_y = (
                        np.sign(x.astype(np.float64) - c0) * (d_eff / 2.0)
                        * f_value(np.abs(x.astype(np.float64) - c0))
                        / (f_value(m0) + 1e-8)
                    ) * 2.0
                    error = equation_y - implementation_y
                    ax = figure.axes[0]
                    ax.clear()
                    ax.plot(x, equation_y, label="Independent mathematical equation", linewidth=2)
                    ax.plot(x, implementation_y, "--", label="Production transfer_curve()", linewidth=1.8)
                    ax.set_title("Equation vs production implementation")
                    ax.set_xlabel("Normalized depth x")
                    ax.set_ylabel("Relative parallax between eyes (pixels)")
                    ax.grid(True, alpha=0.25)
                    ax.legend()
                    verification = {
                        "graph": name,
                        "status": "compared",
                        "comparison": "Independent scalar equation vs production transfer_curve(); both expressed as relative parallax",
                        "max_absolute_error_px": float(np.max(np.abs(error))),
                        "mean_absolute_error_px": float(np.mean(np.abs(error))),
                        "rmse_px": float(np.sqrt(np.mean(error ** 2))),
                        "domain": "x in [0, 1], 501 samples",
                        "effective_max_disparity_px": float(d_eff),
                        "configuration_fingerprint": cfg.fingerprint(),
                        "tolerance_px": 1e-5,
                        "matches_within_tolerance": bool(np.max(np.abs(error)) <= 1e-5),
                    }
                    values = np.column_stack([x, equation_y, implementation_y, np.abs(error)]).tolist()
                else:
                    values = table[["X value", "Y value"]].to_numpy(dtype=float).tolist()
                    verification = {
                        "graph": name,
                        "status": "plotted_data_exported",
                        "note": "X/Y values are the series plotted by the graph. This graph does not yet have an independent equation-to-code parity evaluator.",
                        "data_source": getattr(figure, "_sd", {}).get("kind", "unknown"),
                        "configuration_fingerprint": cfg.fingerprint(),
                    }

                fd_csv, csv_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".csv")
                os.close(fd_csv)
                with open(csv_path, "w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["x", "y", "equation_y", "implementation_y", "absolute_error"])
                    if graph_id == "depth_disparity":
                        writer.writerows(
                            (row[0], row[1], row[1], row[2], row[3])
                            for row in values
                        )
                    else:
                        writer.writerows((row[0], row[1], "", "", "") for row in values)
                fd_png, png_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".png")
                os.close(fd_png)
                figure.savefig(png_path, dpi=200, bbox_inches="tight")
                plt.close(figure)
                equation_text = equation_block(graph_id, cfg, context)
                return equation_text, verification, figure, values, csv_path, png_path

            graph_inputs = [graph_select, disparity_control, convergence_control, exponent_control,
                            log_weight_control, log_k_control, smooth_control, bilateral_d_control,
                            bilateral_color_control, bilateral_space_control]
            graph_outputs = [equation_view, verification_view, graph_view, xy_table, graph_csv, graph_png]
            run_graph_btn.click(graph_analysis, graph_inputs, graph_outputs)
            graph_select.change(graph_analysis, graph_inputs, graph_outputs)
            for control in (disparity_control, convergence_control, exponent_control, log_weight_control, log_k_control,
                           smooth_control, bilateral_d_control, bilateral_color_control, bilateral_space_control):
                control.release(graph_analysis, graph_inputs, graph_outputs)

        # ------------------------------------------------------------ research data export
        with gr.Tab("Research data export"):
            gr.Markdown("Export plotted coordinates, graph images, experimental sweeps and report files.")
            with gr.Row():
                frame_export = gr.Number(value=0, precision=0, label="Frame to export")
                export_workbook_btn = gr.Button("Export all graph data (.xlsx)")
                workbook_file = gr.File(label="Graph data workbook")
            with gr.Row():
                export_graphs_btn = gr.Button("Export all graphs (.zip)")
                graphs_file = gr.File(label="Graph PNG archive")
                export_pdf_btn = gr.Button("Export paper graph report (.pdf)")
                pdf_file = gr.File(label="Paper graph report")

            def prepare_export_frame(frame_index):
                need()
                result = st.preview(max(0, int(frame_index or 0)), st.cfg)
                context = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                       frame_label=st.media.name)
                return result, context

            def export_workbook(frame_index):
                result, context = prepare_export_frame(frame_index)
                from .graph_data import export_all_graphs
                return export_all_graphs(st.cfg, result, st.last_seq, context)

            def export_graph_archive(frame_index):
                result, context = prepare_export_frame(frame_index)
                from .graph_data import export_all_graphs_png
                return export_all_graphs_png(st.cfg, result, st.last_seq, context)

            def export_pdf(frame_index):
                result, context = prepare_export_frame(frame_index)
                from .paper_export import export_paper_table_pdf
                return export_paper_table_pdf(st.cfg, result, st.last_seq, context)

            export_workbook_btn.click(export_workbook, [frame_export], [workbook_file])
            export_graphs_btn.click(export_graph_archive, [frame_export], [graphs_file])
            export_pdf_btn.click(export_pdf, [frame_export], [pdf_file])

        # ------------------------------------------------------------ experiments
        with gr.Tab("Experiments & parameter sweeps"):
            gr.Markdown("Run ablations on the loaded input. Video temporal metrics require consecutive frames; a single image is not presented as temporal evidence.")
            variant_names = list(ex.VARIANTS)
            variant_select = gr.CheckboxGroup(
                choices=variant_names,
                value=[name for name in ("complete_smartdepth3d", "naive_baseline", "no_depth_refinement",
                                         "no_temporal_stabilization", "hard_shifting") if name in ex.VARIANTS],
                label="Ablation variants"
            )
            with gr.Row():
                start_frame = gr.Number(0, precision=0, label="Start video frame")
                frame_count = gr.Slider(1, 16, value=6, step=1, label="Consecutive frames")
                run_experiments_btn = gr.Button("Run ablation experiments", variant="primary")
            experiment_table = gr.Dataframe(label="Measured experiment results", wrap=True)
            experiment_grid = gr.Image(label="Output comparison grid", height=380)
            experiment_archive = gr.File(label="Full experiment archive")

            def run_ablation(names, start, count, progress=gr.Progress()):
                need()
                if not names:
                    raise gr.Error("Select at least one ablation variant.")
                frames = st.load_clip(int(start), int(count))
                if not frames:
                    raise gr.Error("No frames could be read from the selected input.")
                depths = [st.raw_depth(frame) for frame in frames]
                backend = st.ensure_estimator().model_type
                output = ex.run_experiments(
                    st.cfg, names, frames, depths, st.media.name, "experiments", backend,
                    progress=lambda value, message: progress(value, desc=message)
                )
                import pandas as pd
                return pd.DataFrame(output["rows"]), output["grid"], ex.zip_experiment(output["root"])
            run_experiments_btn.click(run_ablation, [variant_select, start_frame, frame_count],
                                      [experiment_table, experiment_grid, experiment_archive])

            gr.Markdown("### Parameter sweep")
            with gr.Row():
                sweep_parameter = gr.Dropdown(
                    choices=[path for path in PARAM_SPECS
                             if path.split(".")[0] in ("disparity", "refine", "stereo")],
                    value="disparity.max_disparity", label="Parameter"
                )
                sweep_values = gr.Textbox("20,30,40,50", label="Values (comma-separated)")
                run_sweep_btn = gr.Button("Run sweep")
            sweep_table = gr.Dataframe(label="Measured sweep results")
            sweep_csv = gr.File(label="Sweep CSV")

            def run_sweep(path, values):
                need()
                try:
                    selected_values = [float(value.strip()) for value in values.split(",") if value.strip()]
                except ValueError:
                    raise gr.Error("Enter comma-separated numeric values.")
                if not selected_values:
                    raise gr.Error("Enter at least one value.")
                frame = st.media.frames[0]
                rows = ex.parameter_sweep(st.cfg, path, selected_values, frame, st.raw_depth(frame))
                import csv
                import os
                import tempfile
                descriptor, output_path = tempfile.mkstemp(prefix="smartdepth3d_sweep_", suffix=".csv")
                os.close(descriptor)
                with open(output_path, "w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["parameter", "value"])
                    writer.writeheader()
                    writer.writerows(rows)
                import pandas as pd
                return pd.DataFrame(rows), output_path
            run_sweep_btn.click(run_sweep, [sweep_parameter, sweep_values], [sweep_table, sweep_csv])

        # ------------------------------------------------------------ configuration
        with gr.Tab("Configuration"):
            gr.Markdown("Inspect and save the exact SmartDepth3D configuration used for research runs.")
            config_json = gr.JSON(value=st.cfg.to_dict(), label="Active configuration")
            config_override = gr.Textbox(
                lines=5, label="Parameter overrides",
                placeholder="disparity.max_disparity=40\nrefine.depth_gamma=1.2"
            )
            apply_config_btn = gr.Button("Apply configuration overrides")
            config_message = gr.Markdown()
            save_config_btn = gr.Button("Download configuration JSON")
            config_file = gr.File(label="Configuration file")

            def apply_config(text):
                overrides = {}
                for line_no, line in enumerate((text or "").splitlines(), 1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if "=" not in line:
                        raise gr.Error(f"Line {line_no}: use parameter.path=value.")
                    key, raw = line.split("=", 1)
                    key, raw = key.strip(), raw.strip()
                    if not key or not raw:
                        raise gr.Error(f"Line {line_no}: parameter and value are required.")
                    try:
                        overrides[key] = json.loads(raw)
                    except json.JSONDecodeError:
                        overrides[key] = raw
                if not overrides:
                    raise gr.Error("Enter at least one parameter override.")
                try:
                    st.cfg = st.cfg.with_overrides(overrides)
                except Exception as exc:
                    raise gr.Error(f"Invalid configuration override: {exc}")
                return st.cfg.to_dict(), f"Applied {len(overrides)} override(s). Fingerprint: `{st.cfg.fingerprint()}`"

            def save_config():
                import tempfile
                handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json",
                                                     prefix="smartdepth3d_config_", delete=False)
                with handle:
                    json.dump({"config": st.cfg.to_dict(), "fingerprint": st.cfg.fingerprint()}, handle, indent=2)
                return handle.name

            apply_config_btn.click(apply_config, [config_override], [config_json, config_message])
            save_config_btn.click(save_config, None, [config_file])

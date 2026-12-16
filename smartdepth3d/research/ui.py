"""Research-only Gradio interface for collecting reproducible SmartDepth3D evidence.

The UI is intentionally small: run the pipeline, explore one research graph,
compare the plotted series with an independently evaluated implementation
where supported, then export the exact plotted X/Y data and run metadata.
"""
import csv
import json
import os
import tempfile

import gradio as gr
import numpy as np

from ..app_state import AppState
from ..config import SmartDepthConfig
from ..core.disparity import transfer_curve
from ..dashboard.equations import equation_block
from ..viz import stage_images, side_by_side
from . import graphs, experiments as ex
from .graphs import GraphContext
from .graph_data import graph_dataframe
from .metrics import stage_metrics


def _write_csv(path, rows, headers):
    fd, output = tempfile.mkstemp(prefix="smartdepth3d_research_", suffix=path)
    os.close(fd)
    with open(output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    return output


def _graph_domain(graph_id, cfg, context):
    """Return the common domain for the equation and engine implementations."""
    if graph_id in ("depth_disparity", "exponent", "convergence",
                    "foreground", "temporal"):
        return np.linspace(0.0, 1.0, 501, dtype=np.float32)
    if graph_id == "splat":
        s = cfg.stereo
        return np.linspace(-s.splat_radius - 0.5, s.splat_radius + 0.5, 201)
    return None


def _verify_disparity(cfg, width):
    """Compare an independent float64 transcription to the production float32 API."""
    x = np.linspace(0.0, 1.0, 501, dtype=np.float32)
    d = cfg.disparity
    D = float(d.max_disparity) if not width or not d.reference_width else (
        float(d.max_disparity) * int(width) / float(d.reference_width)
    )
    c, a, k, g = map(float, (d.convergence, d.log_weight, d.log_k, d.exponent))
    m = max(c, 1.0 - c)

    def F(value):
        value = np.maximum(np.asarray(value, dtype=np.float64), 0.0)
        log = np.log1p(k * value) / (np.log1p(k) + 1e-8)
        return a * log + (1.0 - a) * np.power(value, g)

    y_math = np.sign(x.astype(np.float64) - c) * D * (
        F(np.abs(x.astype(np.float64) - c)) / (F(m) + 1e-8)
    )
    y_code = 2.0 * np.asarray(transfer_curve(x, d, width), dtype=np.float64)
    err = y_math - y_code
    return x, y_math, y_code, err


def build_research(st: AppState):
    """Build a compact research data collection interface."""
    gr.Markdown(
        "Upload an input, run the real pipeline, inspect research graphs, "
        "change parameters, verify equation/code agreement where supported, and export data."
    )
    fingerprint = gr.Markdown(f"**Configuration:** `{st.cfg.fingerprint()}`")
    with gr.Row():
        backend = gr.Dropdown(
            ["depth-anything-v2-small", "depth-anything-v2-base",
             "depth-anything-v2-large", "pseudo"],
            value=st.cfg.depth.model, label="Depth backend"
        )
        load_backend = gr.Button("Load backend")
        backend_status = gr.Markdown("Backend not loaded.")
    with gr.Row():
        media = gr.File(label="Input image or video", file_types=["image", "video"], type="filepath")
        load_media = gr.Button("Load input", variant="primary")
        media_status = gr.Markdown("No input loaded.")

    def do_load_backend(name):
        return st.load_model(name)

    def do_load_media(path):
        if not path:
            raise gr.Error("Upload an image or video first.")
        try:
            item = st.load_media(path)
        except Exception as exc:
            raise gr.Error(f"Could not load input: {exc}")
        return f"Loaded {item.name} · {item.kind} · {item.size[0]}×{item.size[1]} · {item.n_frames} frame(s)"

    load_backend.click(do_load_backend, [backend], [backend_status])
    load_media.click(do_load_media, [media], [media_status])

    with gr.Tabs():
        with gr.Tab("Run & inspect"):
            with gr.Row():
                frame_index = gr.Number(value=0, precision=0, label="Frame index")
                run_pipeline = gr.Button("Run pipeline", variant="primary")
            outputs_gallery = gr.Gallery(label="Actual pipeline stages", columns=4, height=420)
            with gr.Row():
                stage_a = gr.Dropdown(label="Compare stage A", choices=[])
                stage_b = gr.Dropdown(label="Compare stage B", choices=[])
            stage_comparison = gr.Image(label="Stage comparison")
            measured_metrics = gr.JSON(label="Measured metrics")
            stage_state = gr.State({})

            def run_one(index):
                if st.media is None:
                    raise gr.Error("Load an image or video first.")
                result = st.preview(max(0, int(index or 0)), st.cfg)
                images = stage_images(result)
                keys = list(images)
                return ([(value, key) for key, value in images.items()],
                        gr.update(choices=keys, value=keys[0] if keys else None),
                        gr.update(choices=keys, value=keys[-1] if keys else None),
                        images, stage_metrics(result),
                        f"**Configuration:** `{st.cfg.fingerprint()}`")

            run_pipeline.click(run_one, [frame_index],
                               [outputs_gallery, stage_a, stage_b, stage_state, measured_metrics, fingerprint])

            def compare(a, b, image_map):
                if not image_map or a not in image_map or b not in image_map:
                    return None
                import cv2
                h = min(image_map[a].shape[0], image_map[b].shape[0])
                resize = lambda im: cv2.resize(im, (max(1, int(im.shape[1] * h / im.shape[0])), h))
                return side_by_side((resize(image_map[a]), a), (resize(image_map[b]), b))

            stage_a.change(compare, [stage_a, stage_b, stage_state], [stage_comparison])
            stage_b.change(compare, [stage_a, stage_b, stage_state], [stage_comparison])

        with gr.Tab("Graphs & equation verification"):
            gr.Markdown(
                "Choose a research graph and change only its relevant parameters. "
                "Plots update on slider release. Source labels distinguish analytical, measured, "
                "video-derived and synthetic demonstration data."
            )
            graph_names = list(graphs.GRAPHS)
            graph_choice = gr.Dropdown(graph_names, value=graph_names[0], label="Research graph")
            frame_choice = gr.Number(value=0, precision=0, label="Frame index (for measured graphs)")
            with gr.Accordion("Disparity equation parameters", open=True):
                with gr.Row():
                    max_disp = gr.Slider(1, 100, value=st.cfg.disparity.max_disparity, step=1, label="Maximum disparity D")
                    convergence = gr.Slider(0.05, 0.95, value=st.cfg.disparity.convergence, step=0.01, label="Convergence c")
                    exponent = gr.Slider(0.2, 2.0, value=st.cfg.disparity.exponent, step=0.05, label="Exponent g")
                with gr.Row():
                    log_weight = gr.Slider(0, 1, value=st.cfg.disparity.log_weight, step=0.05, label="Log blend a")
                    log_k = gr.Slider(0.1, 10, value=st.cfg.disparity.log_k, step=0.1, label="Log strength k")
                    smooth = gr.Slider(0, 31, value=st.cfg.disparity.smooth_kernel, step=2, label="Disparity smoothing")
            with gr.Accordion("Depth refinement parameters", open=False):
                with gr.Row():
                    gamma = gr.Slider(0.2, 3.0, value=st.cfg.refine.depth_gamma, step=0.05, label="Depth gamma")
                    boost = gr.Slider(1.0, 2.0, value=st.cfg.refine.foreground_boost, step=0.05, label="Foreground boost")
                    percentile = gr.Slider(50, 99, value=st.cfg.refine.foreground_percentile, step=1, label="Foreground percentile")
                with gr.Row():
                    bilateral_enabled = gr.Checkbox(value=st.cfg.refine.bilateral, label="Bilateral filter")
                    bilateral_d = gr.Slider(1, 31, value=st.cfg.refine.bilateral_d, step=2, label="Bilateral diameter")
                    sigma_color = gr.Slider(1, 255, value=st.cfg.refine.bilateral_sigma_color, step=1, label="Bilateral sigma colour")
                    sigma_space = gr.Slider(1, 255, value=st.cfg.refine.bilateral_sigma_space, step=1, label="Bilateral sigma space")
            with gr.Accordion("Splatting and temporal parameters", open=False):
                with gr.Row():
                    warp_mode = gr.Dropdown(["soft", "hard", "backward"], value=st.cfg.stereo.warp_mode, label="Warp mode")
                    splat_sigma = gr.Slider(0.1, 5, value=st.cfg.stereo.splat_sigma, step=0.1, label="Splat sigma")
                    splat_radius = gr.Slider(1, 6, value=st.cfg.stereo.splat_radius, step=1, label="Splat radius")
                    depth_sharpness = gr.Slider(0, 20, value=st.cfg.stereo.splat_depth_sharpness, step=0.5, label="Depth weight sharpness")
                with gr.Row():
                    temporal_enabled = gr.Checkbox(value=st.cfg.refine.temporal_enabled, label="Temporal EMA")
                    temporal_alpha = gr.Slider(0, 0.99, value=st.cfg.refine.temporal_alpha, step=0.01, label="EMA alpha")
            update_graph = gr.Button("Update graph & verify", variant="primary")
            current_equation = gr.Markdown()
            provenance = gr.Markdown()
            plot = gr.Plot(label="Research graph")
            verification = gr.JSON(label="Equation / implementation verification")
            difference_plot = gr.Plot(label="Equation minus implementation (when independently verifiable)")
            xy_data = gr.Dataframe(
                headers=["Series", "Point", "X", "Y", "Equation Y", "Implementation Y", "Absolute error"],
                datatype=["str", "number", "number", "number", "number", "number", "number"],
                interactive=False, label="Exact plotted X/Y coordinates"
            )
            csv_download = gr.File(label="Download graph coordinates & verification (CSV)")
            png_download = gr.File(label="Download graph (PNG)")
            metadata_download = gr.File(label="Download experiment metadata (JSON)")

            graph_inputs = [graph_choice, frame_choice, max_disp, convergence, exponent, log_weight, log_k,
                            smooth, gamma, boost, percentile, bilateral_enabled, bilateral_d,
                            sigma_color, sigma_space, warp_mode, splat_sigma, splat_radius,
                            depth_sharpness, temporal_enabled, temporal_alpha]

            def analyse_graph(name, frame_no, D, c, g, a, k, smooth_k, gamma_v, boost_v, pct,
                              bilateral_on, bilateral_d_v, sc, ss, warp, splat_sig, radius, sharp, ema_on, alpha):
                if st.media is None and graphs.NAME_TO_ID[name] in ("depth_hist", "disp_hist", "foreground"):
                    raise gr.Error("This graph requires a real processed frame. Upload media first.")
                overrides = {
                    "disparity.max_disparity": int(D), "disparity.convergence": float(c),
                    "disparity.exponent": float(g), "disparity.log_weight": float(a),
                    "disparity.log_k": float(k), "disparity.smooth_kernel": int(smooth_k),
                    "refine.depth_gamma": float(gamma_v), "refine.foreground_boost": float(boost_v),
                    "refine.foreground_percentile": float(pct), "refine.bilateral": bool(bilateral_on),
                    "refine.bilateral_d": int(bilateral_d_v),
                    "refine.bilateral_sigma_color": float(sc), "refine.bilateral_sigma_space": float(ss),
                    "stereo.warp_mode": warp, "stereo.splat_sigma": float(splat_sig),
                    "stereo.splat_radius": int(radius), "stereo.splat_depth_sharpness": float(sharp),
                    "refine.temporal_enabled": bool(ema_on), "refine.temporal_alpha": float(alpha),
                }
                try:
                    cfg = st.cfg.with_overrides(overrides)
                except Exception as exc:
                    raise gr.Error(f"Invalid parameter combination: {exc}")
                st.cfg = cfg
                gid = graphs.NAME_TO_ID[name]
                result = None
                seq = None
                if st.media is not None:
                    idx = max(0, int(frame_no or 0))
                    result = st.preview(idx, cfg)
                    if st.media.kind == "video" and gid == "temporal":
                        frames = st.load_clip(idx, 8)
                        if len(frames) > 1:
                            seq = st.run_sequence(frames, cfg)
                width = result.depth_final.shape[1] if result is not None else (cfg.disparity.reference_width or None)
                ctx = GraphContext(result=result, frame_width=width,
                                   frame_label=st.media.name if st.media else "Analytical domain")
                try:
                    fig = graphs.make_graph(name, cfg, result, seq, ctx)
                    table = graph_dataframe(name, cfg, result, seq, ctx)
                    eq = equation_block(gid, cfg, ctx)
                except (ValueError, KeyError) as exc:
                    raise gr.Error(str(exc))
                source_kind = getattr(fig, "_sd", {}).get("kind", "unknown")
                source_msg = {
                    "analytical": "Analytical curve: evaluated from the current mathematical configuration; not a real-image quality result.",
                    "frame": "Measured from the selected frame's actual pipeline StageResult.",
                    "video": "Measured from consecutive frames of the selected video.",
                    "synthetic": "Synthetic demonstration only; do not report as real video evidence.",
                }.get(source_kind, f"Data source: {source_kind}")
                eq_detail = eq
                eq_x, eq_y, code_y, err = [], [], [], []
                verification_data = {
                    "graph": name, "source": source_kind, "configuration_fingerprint": cfg.fingerprint(),
                    "independent_equation_check": "not implemented for this graph",
                }
                difference_fig = None
                if gid == "depth_disparity":
                    eq_x, ey, cy, er = _verify_disparity(cfg, width)
                    eq_y, code_y, err = ey.tolist(), cy.tolist(), er.tolist()
                    eq_x = eq_x.tolist()
                    error_abs = np.abs(er)
                    verification_data.update({
                        "independent_equation_check": "completed",
                        "max_absolute_error_px": float(error_abs.max()),
                        "mean_absolute_error_px": float(error_abs.mean()),
                        "rmse_px": float(np.sqrt(np.mean(er ** 2))),
                        "tolerance_px": 1e-5,
                        "matches_within_tolerance": bool(error_abs.max() <= 1e-5),
                        "domain": "normalized depth [0,1], 501 points",
                    })
                    import matplotlib.pyplot as plt
                    difference_fig, ax = plt.subplots(figsize=(7, 3.3))
                    ax.plot(eq_x, err, color="#b91c1c", label="Equation - production implementation")
                    ax.set_title("Disparity equation / implementation error")
                    ax.set_xlabel("Normalized depth")
                    ax.set_ylabel("Error (pixels)")
                    ax.grid(True, alpha=0.25)
                    ax.legend()
                else:
                    verification_data["reason"] = "This algorithm needs a separate independent evaluator or an image/matrix-level comparison; plotted data is not automatically a parity test."
                rows = []
                for idx, row in table.iterrows():
                    x_val, y_val = float(row["X value"]), float(row["Y value"])
                    rows.append([str(row["Series"]), int(row["Data point"]), x_val, y_val, "", "", ""])
                if gid == "depth_disparity":
                    rows = [["equation + implementation", i + 1, x, cy, ey, cy, abs(er[i])]
                            for i, (x, ey, cy) in enumerate(zip(eq_x, eq_y, code_y))]
                    import matplotlib.pyplot as plt
                    plot_fig, ax = plt.subplots(figsize=(7.2, 4.2))
                    ax.plot(eq_x, eq_y, label="Independent mathematical equation", linewidth=2)
                    ax.plot(eq_x, code_y, "--", label="Production transfer_curve()", linewidth=1.8)
                    ax.set_title("Equation versus production implementation")
                    ax.set_xlabel("Normalized depth")
                    ax.set_ylabel("Relative parallax (pixels)")
                    ax.grid(True, alpha=0.25)
                    ax.legend()
                    plot_fig.tight_layout()
                    plt.close(fig)
                    fig = plot_fig
                else:
                    rows = [[str(row["Series"]), int(row["Data point"]),
                             float(row["X value"]), float(row["Y value"]), "", "", ""]
                            for _, row in table.iterrows()]
                    # These plotted coordinates are exported as measured/theoretical series;
                    # they are not described as an equation/code parity test.
                    difference_fig = None
                fd, csv_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".csv")
                os.close(fd)
                with open(csv_path, "w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["series", "point", "x", "y", "equation_y", "implementation_y", "absolute_error"])
                    writer.writerows(rows)
                fd, png_path = tempfile.mkstemp(prefix="smartdepth3d_graph_", suffix=".png")
                os.close(fd)
                fig.savefig(png_path, dpi=200, bbox_inches="tight")
                fd, meta_path = tempfile.mkstemp(prefix="smartdepth3d_meta_", suffix=".json")
                os.close(fd)
                with open(meta_path, "w", encoding="utf-8") as handle:
                    json.dump({"input": st.media.name if st.media else None,
                               "frame": int(frame_no or 0), "backend": st.estimator.model_type if st.estimator else None,
                               "configuration": cfg.to_dict(), "fingerprint": cfg.fingerprint(),
                               "graph": name, "source": source_kind, "verification": verification_data,
                               "axis": {"x": "See graph X label", "y": "See graph Y label"}}, handle, indent=2)
                return (eq_detail, source_msg, fig, verification_data, difference_fig,
                        rows, csv_path, png_path, meta_path, f"**Configuration:** `{cfg.fingerprint()}`")

            graph_outputs = [current_equation, provenance, plot, verification, difference_plot,
                             xy_data, csv_download, png_download, metadata_download, fingerprint]
            update_graph.click(analyse_graph, graph_inputs, graph_outputs)
            graph_choice.change(analyse_graph, graph_inputs, graph_outputs)
            for control in (frame_choice, max_disp, convergence, exponent, log_weight, log_k, smooth,
                            gamma, boost, percentile, bilateral_enabled, bilateral_d, sigma_color,
                            sigma_space, warp_mode, splat_sigma, splat_radius, depth_sharpness,
                            temporal_enabled, temporal_alpha):
                control.release(analyse_graph, graph_inputs, graph_outputs)

        with gr.Tab("Experiments & export"):
            gr.Markdown(
                "Run controlled ablations and parameter sweeps on the real input. "
                "The output archive includes per-variant configuration, measurements and images."
            )
            variants = gr.CheckboxGroup(
                choices=list(ex.VARIANTS),
                value=["complete_smartdepth3d", "naive_baseline", "no_depth_refinement",
                       "no_temporal_stabilization", "hard_shifting"],
                label="Ablation variants"
            )
            with gr.Row():
                start = gr.Number(value=0, precision=0, label="Start frame")
                count = gr.Slider(1, 16, value=6, step=1, label="Consecutive frames")
                run_ablation = gr.Button("Run ablation experiments", variant="primary")
            ablation_results = gr.Dataframe(label="Measured ablation results")
            ablation_grid = gr.Image(label="Ablation comparison")
            ablation_zip = gr.File(label="Download complete experiment archive")

            def do_ablation(names, start_frame, frame_count, progress=gr.Progress()):
                if st.media is None:
                    raise gr.Error("Load media first.")
                if not names:
                    raise gr.Error("Select at least one variant.")
                frames = st.load_clip(int(start_frame), int(frame_count))
                if not frames:
                    raise gr.Error("No frames available at this position.")
                depths = [st.raw_depth(frame) for frame in frames]
                output = ex.run_experiments(
                    st.cfg, names, frames, depths, st.media.name, "experiments",
                    st.ensure_estimator().model_type,
                    progress=lambda value, message: progress(value, desc=message)
                )
                import pandas as pd
                return pd.DataFrame(output["rows"]), output["grid"], ex.zip_experiment(output["root"])

            run_ablation.click(do_ablation, [variants, start, count],
                               [ablation_results, ablation_grid, ablation_zip])

            gr.Markdown("### Parameter sweep")
            sweep_path = gr.Dropdown(
                choices=["disparity.max_disparity", "disparity.convergence", "disparity.exponent",
                         "disparity.log_weight", "disparity.log_k", "refine.depth_gamma",
                         "refine.foreground_boost", "refine.temporal_alpha",
                         "stereo.splat_sigma", "stereo.splat_depth_sharpness"],
                value="disparity.max_disparity", label="Parameter to sweep"
            )
            sweep_values = gr.Textbox("20,30,40,50", label="Parameter values (comma-separated)")
            sweep_button = gr.Button("Run parameter sweep")
            sweep_results = gr.Dataframe(label="Measured sweep results")
            sweep_download = gr.File(label="Download sweep CSV")

            def do_sweep(path, raw_values):
                if st.media is None:
                    raise gr.Error("Load media first.")
                try:
                    values = [float(v.strip()) for v in raw_values.split(",") if v.strip()]
                except ValueError:
                    raise gr.Error("Enter numeric values separated by commas.")
                if not values:
                    raise gr.Error("Enter one or more values.")
                frame = st.media.frames[0]
                rows = ex.parameter_sweep(st.cfg, path, values, frame, st.raw_depth(frame))
                output_rows = [[json.dumps(row, sort_keys=True)] for row in rows]
                keys = list(rows[0]) if rows else ["parameter", "value"]
                csv_rows = [[row.get(k, "") for k in keys] for row in rows]
                path_out = _write_csv(".csv", csv_rows, keys)
                import pandas as pd
                return pd.DataFrame(rows), path_out

            sweep_button.click(do_sweep, [sweep_path, sweep_values], [sweep_results, sweep_download])

            gr.Markdown("### Export all graph data")
            with gr.Row():
                export_frame = gr.Number(value=0, precision=0, label="Frame index")
                export_xlsx = gr.Button("Download graph workbook (.xlsx)")
                export_zip = gr.Button("Download all graph PNGs (.zip)")
                export_pdf = gr.Button("Download paper graph report (.pdf)")
            workbook_file = gr.File(label="Graph data workbook")
            graph_archive = gr.File(label="Graph PNG archive")
            paper_pdf = gr.File(label="Paper graph report")

            def export_frame_ctx(frame_no):
                if st.media is None:
                    raise gr.Error("Load media first.")
                result = st.preview(max(0, int(frame_no or 0)), st.cfg)
                context = GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                       frame_label=st.media.name)
                return result, context

            def export_all(frame_no, kind):
                result, ctx = export_frame_ctx(frame_no)
                if kind == "xlsx":
                    from .graph_data import export_all_graphs
                    return export_all_graphs(st.cfg, result, st.last_seq, ctx)
                if kind == "png":
                    from .graph_data import export_all_graphs_png
                    return export_all_graphs_png(st.cfg, result, st.last_seq, ctx)
                from .paper_export import export_paper_table_pdf
                return export_paper_table_pdf(st.cfg, result, st.last_seq, ctx)

            export_xlsx.click(lambda f: export_all(f, "xlsx"), [export_frame], [workbook_file])
            export_zip.click(lambda f: export_all(f, "png"), [export_frame], [graph_archive])
            export_pdf.click(lambda f: export_all(f, "pdf"), [export_frame], [paper_pdf])

    return st

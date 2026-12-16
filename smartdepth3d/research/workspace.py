"""Four-column synchronized Research Studio workspace with graph data export."""
import os
import tempfile

import gradio as gr
import pandas as pd

from ..viz import stage_images
from . import graphs
from .graph_data import graph_dataframe, export_all_graphs, export_all_graphs_png
from .paper_export import export_paper_table_pdf


def build_research_workspace(state):
    """Legacy synchronized workspace retained for import compatibility."""
    raise RuntimeError(
        "The legacy four-column workspace is not part of the simplified Research Studio. "
        "Use build_research() from smartdepth3d.research.ui."
    )
    gr.Markdown(
        "### Synchronized research workspace\n"
        "Load media in **Research Studio** first. The research application owns its input and preview workflow. "
        "Graph values are extracted from the same plotted calculations and active configuration."
    )
    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=220):
            gr.Markdown("#### 1 · Parameters")
            frame = gr.Number(value=0, precision=0, label="Video frame")
            disparity = gr.Slider(1, 100, value=state.cfg.disparity.max_disparity, step=1, label="Maximum disparity (px)")
            convergence = gr.Slider(0, 1, value=state.cfg.disparity.convergence, step=0.01, label="Convergence")
            gamma = gr.Slider(0.2, 3, value=state.cfg.refine.depth_gamma, step=0.05, label="Depth gamma")
            graph_name = gr.Dropdown(choices=list(graphs.GRAPHS), value=list(graphs.GRAPHS)[0], label="Equation / graph")
            run = gr.Button("Run synchronized analysis", variant="primary")
            fingerprint = gr.Markdown("Configuration fingerprint: pending")
            status = gr.Markdown("Load an image or video in 3D Processing to begin.")
        with gr.Column(scale=1, min_width=250):
            gr.Markdown("#### 2 · Images")
            images = gr.Gallery(label="Real pipeline outputs", columns=1, height=500, object_fit="contain", preview=True)
        with gr.Column(scale=1, min_width=260):
            gr.Markdown("#### 3 · Mathematical equations")
            equation = gr.Markdown("Choose a graph and run analysis to display its equation.",
                latex_delimiters=[{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}])
        with gr.Column(scale=2, min_width=360):
            gr.Markdown("#### 4 · Graphs and numerical data")
            plot = gr.Plot(label="Selected research graph")
    gr.Markdown("### Graph X–Y data")
    gr.Markdown("The table refreshes with the selected graph and active parameter values. Each graph is exported to its own Excel worksheet.")
    data_table = gr.Dataframe(headers=["Series", "Data point", "X value", "Y value"],
                              datatype=["str", "number", "number", "number"],
                              interactive=False, wrap=False, row_count=10, col_count=(4, "fixed"),
                              label="Numerical values used by the graph",
                              show_row_numbers=True)
    selected_point = gr.Markdown("**Selected point:** Click a row in the table to locate its X–Y coordinate on the graph.")
    with gr.Row():
        export_button = gr.Button("Export numerical data to Excel (.xlsx)", variant="secondary")
        excel_file = gr.File(label="Excel workbook")
        png_button = gr.Button("Download all 9 graphs (white PNGs)", variant="secondary")
        png_file = gr.File(label="Graph images ZIP")
        paper_button = gr.Button("Export combined 4-column paper table (.pdf)", variant="primary")
        paper_file = gr.File(label="Paper-ready PDF")

    def analyse(idx, max_disp, conv, depth_gamma, selected_graph):
        if state.media is None:
            raise gr.Error("Load an image or video in Research Studio first.")
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(result=result, frame_width=result.depth_final.shape[1], frame_label=f"Frame {frame_index}")
        from ..dashboard.equations import equation_block
        stage_map = stage_images(result)
        chosen = ["1 Original", "5b Stabilised depth (final)", "12 Anaglyph"]
        gallery_items = [(stage_map[key], key) for key in chosen if key in stage_map]
        gid = graphs.NAME_TO_ID[selected_graph]
        figure = graphs.make_graph(selected_graph, state.cfg, result, state.last_seq, context)
        eq = equation_block(gid, state.cfg, context)
        table = graph_dataframe(selected_graph, state.cfg, result, state.last_seq, context)
        return (gallery_items, eq, figure, table,
                f"**Frame {frame_index} processed.** Plot, table, equation and images share the same result.",
                f"Configuration fingerprint: `{state.cfg.fingerprint()}`")

    outputs = [images, equation, plot, data_table, status, fingerprint]
    run.click(analyse, inputs=[frame, disparity, convergence, gamma, graph_name], outputs=outputs)
    graph_name.change(analyse, inputs=[frame, disparity, convergence, gamma, graph_name], outputs=outputs)

    def locate_selected_point(evt: gr.SelectData, idx, max_disp, conv, depth_gamma, selected_graph):
        if state.media is None:
            raise gr.Error("Load media and run a preview before selecting a graph point.")
        row_index = evt.index[0] if isinstance(evt.index, (tuple, list)) else evt.index
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(result=result, frame_width=result.depth_final.shape[1], frame_label=f"Frame {frame_index}")
        table = graph_dataframe(selected_graph, state.cfg, result, state.last_seq, context)
        if row_index is None or row_index < 0 or row_index >= len(table):
            raise gr.Error("Select a valid data row.")
        row = table.iloc[int(row_index)]
        figure = graphs.make_graph(selected_graph, state.cfg, result, state.last_seq, context)
        axes = list(figure.axes)
        if not axes:
            raise gr.Error("The selected graph has no plottable axes.")
        ax = axes[0]
        x_value, y_value = float(row["X value"]), float(row["Y value"])
        ax.scatter([x_value], [y_value], s=95, marker="o", facecolors="none",
                   edgecolors="#facc15", linewidths=2.2, zorder=100)
        ax.annotate(
            f"{row['Series']}\\nX = {x_value:.6g}\\nY = {y_value:.6g}",
            xy=(x_value, y_value), xytext=(12, 14), textcoords="offset points",
            color="#111827", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#d97706", alpha=0.98),
            arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.2),
            zorder=101,
        )
        return figure, (
            f"**Selected point — {row['Series']}**  \\n"
            f"Data point: **{int(row['Data point'])}** · "
            f"X = **{x_value:.8g}** · Y = **{y_value:.8g}**"
        )

    data_table.select(
        locate_selected_point,
        inputs=[frame, disparity, convergence, gamma, graph_name],
        outputs=[plot, selected_point],
    )

    def export_workbook(idx, max_disp, conv, depth_gamma):
        if state.media is None:
            raise gr.Error("Load media and run a preview before exporting graph data.")
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(result=result, frame_width=result.depth_final.shape[1], frame_label=f"Frame {frame_index}")
        path = export_all_graphs(state.cfg, result, state.last_seq, context)
        return path

    export_button.click(export_workbook, inputs=[frame, disparity, convergence, gamma], outputs=[excel_file])


    def export_graph_images(idx, max_disp, conv, depth_gamma):
        if state.media is None:
            raise gr.Error("Load media and run a preview before exporting graphs.")
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(result=result, frame_width=result.depth_final.shape[1], frame_label="Frame %d" % frame_index)
        return export_all_graphs_png(state.cfg, result, state.last_seq, context)

    png_button.click(export_graph_images, inputs=[frame, disparity, convergence, gamma], outputs=[png_file])

    def export_paper_table(idx, max_disp, conv, depth_gamma):
        if state.media is None:
            raise gr.Error("Load an image or video in Research Studio before exporting the paper table.")
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(result=result, frame_width=result.depth_final.shape[1],
                                      frame_label=f"Frame {frame_index}")
        return export_paper_table_pdf(state.cfg, result, state.last_seq, context)

    paper_button.click(export_paper_table,
                       inputs=[frame, disparity, convergence, gamma],
                       outputs=[paper_file])

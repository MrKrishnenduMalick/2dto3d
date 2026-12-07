"""Four-column synchronized Research Studio workspace."""
import gradio as gr
from ..viz import stage_images
from . import graphs


def build_research_workspace(state):
    """Compact control-room view: parameters, images, equations and graph stay in sync."""
    gr.Markdown(
        "### Synchronized research workspace\n"
        "Load media in **3D Movie Editor → 3D Processing** first. "
        "Each run uses the shared processing engine and updates all four panels from one result."
    )
    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=220):
            gr.Markdown("#### 1 · Parameters")
            frame = gr.Number(value=0, precision=0, label="Video frame")
            disparity = gr.Slider(1, 100, value=state.cfg.disparity.max_disparity,
                                  step=1, label="Maximum disparity (px)")
            convergence = gr.Slider(0, 1, value=state.cfg.disparity.convergence,
                                    step=0.01, label="Convergence")
            gamma = gr.Slider(0.2, 3, value=state.cfg.refine.depth_gamma,
                              step=0.05, label="Depth gamma")
            graph_name = gr.Dropdown(
                choices=list(graphs.GRAPHS), value=list(graphs.GRAPHS)[0],
                label="Equation / graph"
            )
            run = gr.Button("Run synchronized analysis", variant="primary")
            fingerprint = gr.Markdown("Configuration fingerprint: pending")
            status = gr.Markdown("Load an image or video in 3D Processing to begin.")

        with gr.Column(scale=1, min_width=250):
            gr.Markdown("#### 2 · Images")
            images = gr.Gallery(
                label="Real pipeline outputs", columns=1, height=560,
                object_fit="contain", preview=True
            )

        with gr.Column(scale=1, min_width=260):
            gr.Markdown("#### 3 · Mathematical equations")
            equation = gr.Markdown(
                "Choose a graph and run analysis to display its equation with active values.",
                latex_delimiters=[
                    {"left": "$$", "right": "$$", "display": True},
                    {"left": "$", "right": "$", "display": False},
                ],
            )

        with gr.Column(scale=2, min_width=340):
            gr.Markdown("#### 4 · Graphs")
            plot = gr.Plot(label="Selected research graph")

    def analyse(idx, max_disp, conv, depth_gamma, selected_graph):
        if state.media is None:
            raise gr.Error("Load an image or video in 3D Movie Editor → 3D Processing first.")
        state.cfg = state.cfg.with_overrides({
            "disparity.max_disparity": int(max_disp),
            "disparity.convergence": float(conv),
            "refine.depth_gamma": float(depth_gamma),
        })
        frame_index = max(0, int(idx or 0))
        result = state.preview(frame_index, state.cfg)
        context = graphs.GraphContext(
            result=result,
            frame_width=result.depth_final.shape[1],
            frame_label=f"Frame {frame_index}",
        )
        from ..dashboard.equations import equation_block
        from ..viz import bgr2rgb
        stage_map = stage_images(result)
        chosen = [key for key in ("original", "depth_final", "anaglyph") if key in stage_map]
        gallery_items = [(stage_map[key], key.replace("_", " ").title()) for key in chosen]
        if not gallery_items:
            gallery_items = [(bgr2rgb(result.original), "Original")]
        gid = graphs.NAME_TO_ID[selected_graph]
        figure = graphs.make_graph(selected_graph, state.cfg, result, state.last_seq, context)
        eq = equation_block(gid, state.cfg, context)
        return (
            gallery_items,
            eq,
            figure,
            f"**Frame {frame_index} processed.** Image, equation and graph share the same result.",
            f"Configuration fingerprint: `{state.cfg.fingerprint()}`",
        )

    run.click(
        analyse,
        inputs=[frame, disparity, convergence, gamma, graph_name],
        outputs=[images, equation, plot, status, fingerprint],
    )
    graph_name.change(
        analyse,
        inputs=[frame, disparity, convergence, gamma, graph_name],
        outputs=[images, equation, plot, status, fingerprint],
    )

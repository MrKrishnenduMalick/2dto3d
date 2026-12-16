#!/usr/bin/env python3
"""SmartDepth3D Research Studio — academic experimentation interface."""
import argparse
import inspect
import logging

import gradio as gr

from smartdepth3d.app_state import AppState
from smartdepth3d.config import load_config
from smartdepth3d.research.ui import build_research

CSS = """
.sd-hero{border:1px solid #d1d5db;border-radius:12px;padding:16px 22px;margin-bottom:12px;background:#f8fafc}
.sd-hero h1{margin:0;font-size:1.65rem;color:#111827}.sd-hero p{margin:4px 0 0;color:#4b5563}
"""


def build_app(state: AppState = None) -> gr.Blocks:
    """Build only the research application; no commercial editor is imported."""
    state = state or AppState(load_config())
    kwargs = {"title": "SmartDepth3D Research Studio"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        kwargs["css"] = CSS
    with gr.Blocks(**kwargs) as demo:
        gr.HTML(
            '<div class="sd-hero"><h1>SmartDepth3D Research Studio</h1>'
            '<p>Reproducible experiments · mathematical analysis · algorithm verification · research data export</p></div>'
        )
        build_research(state)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    demo = build_app(AppState(load_config(args.config)))
    launch_kwargs = {}
    if "css" in inspect.signature(gr.Blocks.launch).parameters:
        launch_kwargs["css"] = CSS
    demo.queue().launch(server_port=args.port, share=args.share, **launch_kwargs)


if __name__ == "__main__":
    main()

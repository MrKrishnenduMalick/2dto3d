#!/usr/bin/env python3
"""SmartDepth3D - unified Studio + Research application.   python app.py [--mode both|studio|research]"""
import argparse
import inspect
import logging

import gradio as gr

from smartdepth3d.app_state import AppState
from smartdepth3d.config import load_config
from smartdepth3d.research.ui import build_research
from smartdepth3d.research.workspace import build_research_workspace
from smartdepth3d.studio.ui import build_studio
from smartdepth3d.editor.ui import build_timeline_editor

CSS = """
.sd-hero{background:linear-gradient(135deg,#0f0c29,#302b63,#24243e);border-radius:14px;padding:18px 26px;margin-bottom:10px}
.sd-hero h1{margin:0;font-size:1.7rem;color:#fff}.sd-hero span.r{color:#f87171}.sd-hero span.c{color:#22d3ee}
.sd-hero p{margin:4px 0 0;color:rgba(255,255,255,.7);font-size:.85rem}.sd-hero b,.sd-hero strong{color:#fff!important}
.katex-display{overflow-x:auto;overflow-y:hidden;max-width:100%}.katex{font-size:1em}
"""
HERO = ('<div class="sd-hero"><h1>SmartDepth<span class="r">3</span><span class="c">D</span></h1>'
        '<p>Monocular 2D to stereoscopic conversion - one engine, two modes: <b>3D Movie Editor</b> and <b>Research Studio</b></p></div>')


def build_app(state: AppState = None, mode: str = "both") -> gr.Blocks:
    state = state or AppState(load_config())
    kw = {"title": "SmartDepth3D"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        kw["css"] = CSS
    with gr.Blocks(**kw) as demo:
        gr.HTML(HERO)
        with gr.Tabs():
            with gr.Tab("3D Movie Editor", visible=mode in ("both", "studio")):
                with gr.Tabs():
                    with gr.Tab("Timeline Editor"):
                        build_timeline_editor(state)
                    with gr.Tab("3D Processing"):
                        studio_bindings = build_studio(state)
            with gr.Tab("Research Studio", visible=mode in ("both", "research")):
                with gr.Tabs():
                    with gr.Tab("Four-Column Workspace"):
                        build_research_workspace(state)
                    with gr.Tab("Advanced Research Tools"):
                        build_research(state, studio_bindings if mode in ("both", "studio") else None)
    demo._sd_css = CSS
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["both", "studio", "research"], default="both")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    demo = build_app(AppState(load_config(a.config)), a.mode)
    kw = {"css": CSS} if "css" in inspect.signature(gr.Blocks.launch).parameters else {}
    demo.queue().launch(server_port=a.port, share=a.share, **kw)


if __name__ == "__main__":
    main()

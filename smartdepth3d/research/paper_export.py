"""Research PDF export: full-width parameters row, compact equation, large image and graph columns."""
import os
import tempfile
import textwrap
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image

from ..viz import stage_images
from . import graphs


_STAGE_FOR_GRAPH = {
    "depth_disparity": "6 Disparity map (px, +near/-far)",
    "exponent": "6 Disparity map (px, +near/-far)",
    "convergence": "6 Disparity map (px, +near/-far)",
    "gaussian": "3 Refined depth (filters)",
    "splat": "7 Left view (splatted, holes black)",
    "depth_hist": "5b Stabilised depth (final)",
    "disp_hist": "6 Disparity map (px, +near/-far)",
    "foreground": "5 Foreground-enhanced depth",
    "temporal": "5b Stabilised depth (final)",
}


def _plain_equation(markdown):
    """Remove Markdown/LaTeX wrappers for a readable text fallback in the PDF."""
    value = str(markdown or "")
    for token in ("**", "`", "$$", "$"):
        value = value.replace(token, "")
    value = value.replace(r"\small", "").replace(r"\begin{gathered}", "")
    value = value.replace(r"\end{gathered}", "").replace(r"\\", "\n")
    value = value.replace(r"\cdot", " × ").replace(r"\times", " × ")
    value = value.replace(r"\operatorname{sign}", "sign")
    value = value.replace(r"\operatorname{clip}", "clip")
    value = value.replace(r"\text", "")
    value = value.replace(r"\frac", "")
    value = value.replace("{", "").replace("}", "")
    return value.replace("\\", "")


def _fit_image(image, width=1200, height=1200):
    """Letterbox an image on white so it remains inside its assigned table cell."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    arr = arr[:, :, :3]
    thumb = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))
    thumb.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(thumb, ((width - thumb.width) // 2, (height - thumb.height) // 2))
    return np.asarray(canvas)


def _wrapped(value, width):
    lines = []
    for paragraph in str(value or "").splitlines() or [""]:
        lines.extend(textwrap.wrap(paragraph, width=width, break_long_words=True,
                                   break_on_hyphens=True) or [""])
    return "\n".join(lines)


def export_paper_table_pdf(cfg, result, seq=None, ctx=None):
    """Create one page per graph: full-width parameters + compact equation + large visuals."""
    if result is None:
        raise ValueError("Run the pipeline on a real input frame before exporting.")

    stage_map = stage_images(result)
    fd, path = tempfile.mkstemp(prefix="smartdepth3d_paper_table_", suffix=".pdf")
    os.close(fd)
    from ..dashboard.equations import equation_parts

    try:
        with PdfPages(path) as pdf:
            for name in graphs.GRAPHS:
                gid = graphs.NAME_TO_ID[name]
                graph_fig = graphs.make_graph(name, cfg, result, seq, ctx)
                graph_buffer = io.BytesIO()
                graph_fig.savefig(graph_buffer, format="png", dpi=220,
                                  facecolor="white", bbox_inches="tight")
                plt.close(graph_fig)
                graph_buffer.seek(0)
                graph_image = np.asarray(Image.open(graph_buffer).convert("RGB"))

                stage_name = _STAGE_FOR_GRAPH.get(gid)
                stage_image = stage_map.get(stage_name)
                if stage_image is None:
                    stage_image = result.anaglyph
                    if stage_image.ndim == 3:
                        stage_image = stage_image[:, :, ::-1]

                equation, _details = equation_parts(gid, cfg, ctx)
                params = graphs.params_line(
                    gid, cfg,
                    "frame" if gid in ("depth_hist", "disp_hist", "foreground") else
                    ("video" if gid == "temporal" and seq is not None and len(seq) > 1
                     else "synthetic" if gid == "temporal" else "analytical")
                )

                page = plt.figure(figsize=(16.5, 8.5), facecolor="white")
                page.suptitle(name, fontsize=16, fontweight="bold",
                              color="#111827", y=0.975)

                # Parameters span the page. Lower row prioritizes the output and graph.
                gs = page.add_gridspec(
                    2, 3, left=0.025, right=0.975, top=0.89, bottom=0.075,
                    height_ratios=[0.19, 0.81],
                    width_ratios=[0.72, 1.28, 1.75],
                    hspace=0.16, wspace=0.13
                )
                parameter_ax = page.add_subplot(gs[0, :])
                equation_ax = page.add_subplot(gs[1, 0])
                output_ax = page.add_subplot(gs[1, 1])
                graph_ax = page.add_subplot(gs[1, 2])

                def style_cell(ax, header):
                    ax.set_facecolor("white")
                    ax.set_title(header, fontsize=9.5, fontweight="bold",
                                 color="#111827", pad=9)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#9ca3af")
                        spine.set_linewidth(0.9)

                style_cell(parameter_ax, "PARAMETERS — FULL-WIDTH CONFIGURATION ROW")
                style_cell(equation_ax, "1. MATHEMATICAL EQUATION")
                style_cell(output_ax, "2. OUTPUT IMAGE")
                style_cell(graph_ax, "3. GRAPH")

                parameter_ax.text(
                    0.012, 0.88, _wrapped(params, 190),
                    va="top", ha="left", fontsize=8.5,
                    color="#111827", family="monospace",
                    linespacing=1.35, transform=parameter_ax.transAxes,
                    clip_on=True
                )

                # Compact equation column: smaller type and deliberate wrapping.
                equation_ax.text(
                    0.055, 0.96, _wrapped(_plain_equation(equation), 36),
                    va="top", ha="left", fontsize=7.5,
                    color="#111827", linespacing=1.4,
                    transform=equation_ax.transAxes, clip_on=True
                )

                # Give most of the page width to the actual output and research graph.
                output_ax.imshow(
                    _fit_image(stage_image), extent=(0.025, 0.975, 0.07, 0.96),
                    aspect="auto", interpolation="antialiased"
                )
                output_ax.text(
                    0.025, 0.02, _wrapped(stage_name or "Pipeline output", 65),
                    transform=output_ax.transAxes, fontsize=7,
                    color="#111827", ha="left", va="bottom", clip_on=True
                )

                graph_ax.imshow(
                    _fit_image(graph_image), extent=(0.015, 0.985, 0.025, 0.975),
                    aspect="auto", interpolation="antialiased"
                )

                page.text(
                    0.025, 0.025,
                    f"Frame {getattr(ctx, 'frame_label', '')} | Config {cfg.fingerprint()}",
                    fontsize=7, color="#4b5563"
                )
                pdf.savefig(page, facecolor="white")
                plt.close(page)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path

"""Paper-ready four-column PDF export for synchronized SmartDepth3D research results."""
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
    """Remove Markdown/LaTeX delimiters for a safe, readable text fallback."""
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
    value = value.replace("\\", "")
    return value


def _fit_image(image, width=700, height=900):
    """Return a white-backed thumbnail so images stay completely inside a cell."""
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
    """Wrap long cell content explicitly; Matplotlib's wrap flag alone is insufficient."""
    lines = []
    for paragraph in str(value or "").splitlines() or [""]:
        lines.extend(textwrap.wrap(paragraph, width=width, break_long_words=True,
                                   break_on_hyphens=True) or [""])
    return "\n".join(lines)


def export_paper_table_pdf(cfg, result, seq=None, ctx=None):
    """Create a consistently aligned, fixed-width four-column table page per graph."""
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
                graph_fig.savefig(graph_buffer, format="png", dpi=180,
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

                # Fixed page geometry: four equal columns, identical boundaries on every page.
                page = plt.figure(figsize=(16.5, 8.5), facecolor="white")
                page.suptitle(name, fontsize=16, fontweight="bold",
                              color="#111827", y=0.975)
                gs = page.add_gridspec(
                    1, 4, left=0.025, right=0.975, top=0.88, bottom=0.075,
                    wspace=0.12, width_ratios=[1, 1, 1, 1]
                )
                cells = [page.add_subplot(gs[0, i]) for i in range(4)]
                headers = [
                    "1. PARAMETERS", "2. OUTPUT IMAGE",
                    "3. MATHEMATICAL EQUATION", "4. GRAPH"
                ]
                for ax, header in zip(cells, headers):
                    ax.set_facecolor("white")
                    ax.set_title(header, fontsize=9, fontweight="bold",
                                 color="#111827", pad=10)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#9ca3af")
                        spine.set_linewidth(0.8)

                cells[0].text(
                    0.045, 0.97, _wrapped(params, 34), va="top", ha="left",
                    fontsize=8, color="#111827", family="monospace",
                    linespacing=1.45, transform=cells[0].transAxes,
                    clip_on=True
                )

                # Images are letterboxed into their own cell; never spill into adjacent columns.
                cells[1].imshow(_fit_image(stage_image), extent=(0.04, 0.96, 0.08, 0.94),
                                aspect="auto", interpolation="antialiased")
                cells[1].text(
                    0.04, 0.025, _wrapped(stage_name or "Pipeline output", 32),
                    transform=cells[1].transAxes, fontsize=6.5, color="#111827",
                    ha="left", va="bottom", clip_on=True
                )

                eq_text = _plain_equation(equation)
                cells[2].text(
                    0.045, 0.97, _wrapped(eq_text, 38), va="top", ha="left",
                    fontsize=7.5, color="#111827", linespacing=1.5,
                    transform=cells[2].transAxes, clip_on=True
                )

                cells[3].imshow(_fit_image(graph_image), extent=(0.035, 0.965, 0.04, 0.96),
                                aspect="auto", interpolation="antialiased")

                page.text(
                    0.025, 0.025,
                    f"Frame {getattr(ctx, 'frame_label', '')} | Config {cfg.fingerprint()}",
                    fontsize=7, color="#4b5563"
                )
                # Do not use bbox_inches='tight': it changes the fixed table geometry.
                pdf.savefig(page, facecolor="white")
                plt.close(page)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path

"""Paper-ready four-column PDF export for synchronized SmartDepth3D research results."""
import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from ..viz import stage_images
from . import graphs


# Each analytical/measurement graph is paired with the closest actual pipeline output.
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
    """Keep the equation readable in a PDF cell without leaking Markdown syntax."""
    text = markdown.replace("**", "").replace("`", "")
    text = text.replace("$$", "").replace("$", "")
    return text


def export_paper_table_pdf(cfg, result, seq=None, ctx=None):
    """Create one landscape four-column table page per research graph."""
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
                fig = graphs.make_graph(name, cfg, result, seq, ctx)
                graph_buffer = __import__("io").BytesIO()
                fig.savefig(graph_buffer, format="png", dpi=150, facecolor="white", bbox_inches="tight")
                plt.close(fig)
                graph_buffer.seek(0)
                from PIL import Image
                graph_image = np.asarray(Image.open(graph_buffer).convert("RGB"))

                stage_name = _STAGE_FOR_GRAPH.get(gid)
                stage_image = stage_map.get(stage_name)
                if stage_image is None:
                    stage_image = result.anaglyph
                    stage_image = stage_image[:, :, ::-1] if stage_image.ndim == 3 else stage_image

                equation, _details = equation_parts(gid, cfg, ctx)
                params = graphs.params_line(gid, cfg, "frame" if gid in
                    ("depth_hist", "disp_hist", "foreground") else
                    ("video" if gid == "temporal" and seq is not None and len(seq) > 1 else
                     "synthetic" if gid == "temporal" else "analytical"))

                page = plt.figure(figsize=(16.5, 8.5), facecolor="white")
                page.suptitle(name, fontsize=16, fontweight="bold", color="#111827", y=0.97)
                gs = page.add_gridspec(1, 4, left=0.025, right=0.975, top=0.88, bottom=0.08,
                                       wspace=0.18, width_ratios=[1.05, 1.2, 1.15, 1.45])
                cells = [page.add_subplot(gs[0, i]) for i in range(4)]
                headers = ["1. PARAMETERS", "2. OUTPUT IMAGE", "3. MATHEMATICAL EQUATION", "4. GRAPH"]
                for ax, header in zip(cells, headers):
                    ax.set_facecolor("white")
                    ax.set_title(header, fontsize=10, fontweight="bold", color="#111827", pad=12)
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#9ca3af")
                        spine.set_linewidth(0.8)
                    ax.set_xticks([])
                    ax.set_yticks([])

                cells[0].text(0.05, 0.96, params, va="top", ha="left", fontsize=8.5,
                              color="#111827", family="monospace", wrap=True,
                              transform=cells[0].transAxes)
                cells[1].imshow(stage_image)
                cells[1].text(0.02, 0.02, stage_name or "Pipeline output",
                              transform=cells[1].transAxes, fontsize=7, color="#111827",
                              bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
                cells[2].text(0.05, 0.96, _plain_equation(equation), va="top", ha="left",
                              fontsize=9, color="#111827", wrap=True,
                              transform=cells[2].transAxes)
                cells[3].imshow(graph_image)
                for ax in cells:
                    ax.set_aspect("auto")
                page.text(0.025, 0.025,
                          f"Frame {getattr(ctx, 'frame_label', '')} | Config {cfg.fingerprint()}",
                          fontsize=7, color="#4b5563")
                pdf.savefig(page, facecolor="white", bbox_inches="tight")
                plt.close(page)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path

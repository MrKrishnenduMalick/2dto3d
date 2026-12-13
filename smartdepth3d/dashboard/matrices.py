"""
Anaglyph matrix visualisation. The Dubois matrices are the FIXED constants in core/anaglyph.py (imported, never copied).
For the other methods the effective linear matrices are PROBED from the real AnaglyphCreator (unit-vector inputs), so the
panel always reflects the code that produces the output. Only brightness/saturation are configurable.
"""
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import AnaglyphCfg, SmartDepthConfig  # noqa: E402
from ..core.anaglyph import DUBOIS_L, DUBOIS_R, AnaglyphCreator  # noqa: E402

METHOD_NOTES = {
    "dubois": "Dubois least-squares matrices - FIXED constants (not configurable).",
    "optimized": "R = luma(left); G,B = right. Fixed channel mapping (probed from the code).",
    "gray": "R = gray(left); G,B = gray(right). Fixed channel mapping (probed).",
    "color": "R,G from left; B from right. Fixed channel mapping (probed).",
    "true": "R from left; G,B from right. Fixed channel mapping (probed).",
}


def effective_matrices(method: str) -> Tuple[np.ndarray, np.ndarray, bool]:
    """(M_L, M_R, exact) in RGB order, such that out = M_L C_L + M_R C_R (before clip and brightness)."""
    if method == "dubois":
        return DUBOIS_L.copy(), DUBOIS_R.copy(), True
    cr = AnaglyphCreator(AnaglyphCfg(method=method, brightness_boost=1.0, saturation_boost=1.0))
    ML, MR = np.zeros((3, 3)), np.zeros((3, 3))
    zero = np.zeros((1, 1, 3), np.uint8)
    for i in range(3):                        # i indexes RGB input channel; image arrays are BGR
        e = zero.copy()
        e[0, 0, 2 - i] = 255
        outL = cr.create(e, zero)[0, 0][::-1] / 255.0
        outR = cr.create(zero, e)[0, 0][::-1] / 255.0
        ML[:, i], MR[:, i] = outL, outR
    return np.round(ML, 3), np.round(MR, 3), False


def pixel_calc(cfg: SmartDepthConfig, left_bgr: np.ndarray, right_bgr: np.ndarray, actual_bgr: np.ndarray, x: int, y: int) -> Dict:
    a = cfg.anaglyph
    ML, MR, exact = effective_matrices(a.method)
    l, r = left_bgr[y:y + 1, x:x + 1].copy(), right_bgr[y:y + 1, x:x + 1].copy()
    if a.saturation_boost != 1.0:
        l, r = AnaglyphCreator._sat(l, a.saturation_boost), AnaglyphCreator._sat(r, a.saturation_boost)
    CL, CR = l[0, 0][::-1].astype(float) / 255.0, r[0, 0][::-1].astype(float) / 255.0
    pl, pr = ML @ CL, MR @ CR
    summed = pl + pr
    clipped = np.clip(summed, 0, 1)
    final = np.clip(clipped * a.brightness_boost, 0, 1)
    act = actual_bgr[y, x][::-1].astype(float) / 255.0
    return {"ML": ML, "MR": MR, "exact": exact, "CL": CL, "CR": CR, "ML_CL": pl, "MR_CR": pr, "sum": summed,
            "clipped": clipped, "final": final, "actual": act, "max_err_255": float(np.abs(final - act).max() * 255),
            "x": x, "y": y, "method": a.method, "brightness": a.brightness_boost, "saturation": a.saturation_boost}


def _bm(M, f="{:.4f}"):
    return "\\begin{bmatrix}" + "\\\\".join("&".join(f.format(v) for v in row) for row in np.atleast_2d(M)) + "\\end{bmatrix}"


def matrix_md(c: Dict) -> str:
    v = lambda a: _bm(np.asarray(a).reshape(3, 1), "{:.3f}")
    lines = [f"**Method `{c['method']}`** - {METHOD_NOTES[c['method']]}" +
             ("" if c["exact"] else "  (coefficients probed from 8-bit output, accurate to about +-0.004)"), "",
             "**General equation**", "",
             "$$\\mathbf{C}_{out}=\\operatorname{clip}\\!\\big(\\mathbf{M}_L\\mathbf{C}_L+\\mathbf{M}_R\\mathbf{C}_R\\big)\\cdot \\beta$$", "",
             f"**Left-eye matrix** $\\mathbf{{M}}_L={_bm(c['ML'])}$", "",
             f"**Right-eye matrix** $\\mathbf{{M}}_R={_bm(c['MR'])}$", "",
             f"**Current pixel** (x={c['x']}, y={c['y']}), saturation {c['saturation']:g}: "
             f"$\\mathbf{{C}}_L={v(c['CL'])}$, $\\mathbf{{C}}_R={v(c['CR'])}$ (RGB, 0-1)", "",
             "**Current calculation**", "",
             f"$$\\mathbf{{M}}_L\\mathbf{{C}}_L={v(c['ML_CL'])},\\quad \\mathbf{{M}}_R\\mathbf{{C}}_R={v(c['MR_CR'])},\\quad "
             f"\\operatorname{{clip}}(\\text{{sum}})={v(c['clipped'])},\\quad \\beta={c['brightness']:g}\\ \\Rightarrow\\ \\mathbf{{C}}_{{out}}={v(c['final'])}$$", "",
             f"Actual anaglyph pixel from the pipeline: `{np.round(c['actual'] * 255).astype(int).tolist()}` (RGB 0-255); "
             f"calculation gives `{np.round(c['final'] * 255).astype(int).tolist()}`; max difference **{c['max_err_255']:.1f}/255**.", "",
             "Configurable here: brightness beta, saturation. **The matrix coefficients are constants of the code, not parameters.**" if c["exact"] else
             "Configurable here: brightness beta, saturation (and the method choice). The channel mapping itself is fixed code."]
    return "\n".join(lines)


def fig_matrix(c: Dict):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.patch.set_facecolor("#0b0f19")
    for ax, M, t in ((axs[0], c["ML"], "M_L  (left eye -> output)"), (axs[1], c["MR"], "M_R  (right eye -> output)")):
        ax.imshow(M, cmap="RdBu", vmin=-1.3, vmax=1.3)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8, color="black" if abs(M[i, j]) < 0.8 else "white")
        ax.set_xticks(range(3)); ax.set_xticklabels(["R_in", "G_in", "B_in"], color="#94a3b8", fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(["R_out", "G_out", "B_out"], color="#94a3b8", fontsize=8)
        ax.set_title(t, color="#e2e8f0", fontsize=9)
    ax = axs[2]
    ax.set_facecolor("#0b0f19")
    xs = np.arange(3)
    ax.bar(xs - 0.2, c["ML_CL"], 0.36, color="#f87171", label="M_L C_L")
    ax.bar(xs + 0.2, c["MR_CR"], 0.36, color="#22d3ee", label="M_R C_R")
    ax.plot(xs, c["sum"], "wo", label="sum")
    ax.plot(xs, c["actual"], "y^", label="pipeline pixel (after clip, beta)")
    ax.axhline(0, color="#475569", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["R", "G", "B"], color="#94a3b8")
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.set_title(f"Output channels at pixel ({c['x']},{c['y']})", color="#e2e8f0", fontsize=9)
    ax.set_ylabel("value (0-1)", color="#94a3b8", fontsize=8)
    ax.legend(fontsize=7, facecolor="#0b0f19", edgecolor="#1e293b", labelcolor="#cbd5e1")
    for s in ax.spines.values():
        s.set_color("#1e293b")
    fig.text(0.995, 0.995, "FIXED CONSTANTS" if c["exact"] else "PROBED FROM CODE", ha="right", va="top", fontsize=7, color="#38bdf8", weight="bold")
    fig.tight_layout()
    fig._sd = c
    return fig

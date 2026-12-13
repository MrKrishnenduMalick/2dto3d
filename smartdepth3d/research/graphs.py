"""
The 9 Research graphs - drawn from the SAME functions and the SAME SmartDepthConfig the pipeline executes.

  analytical graphs  : formula evaluated with the current config   (1 depth->disparity, 2 exponent, 3 convergence,
                       4 Gaussian/bilateral kernels, 5 splat weights)
  processed-data     : taken from a real StageResult                (6 depth histogram, 7 disparity histogram,
                       8 foreground enhancement)
  video / synthetic  : 9 temporal EMA uses real consecutive frames when available, else a clearly-labelled
                       "Analytical Demonstration - Synthetic Signal".

Every figure carries: title, axis labels, legend, a data-source badge, the current values of the parameters it depends on
(only those - see dashboard/reactive.py) and optional previous-configuration overlays. Each figure exposes the plotted numbers
as `fig._sd` so tests can compare them with the engine. A graph that needs data refuses instead of drawing a placeholder.
"""
import copy
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from ..config import SmartDepthConfig  # noqa: E402
from ..core.disparity import effective_D, transfer_curve  # noqa: E402
from ..core.refiner import DepthRefiner, ema_update  # noqa: E402
from ..core.stereo import _gauss_taps, splat_depth_weight  # noqa: E402
from ..dashboard import reactive as R  # noqa: E402

BG, FG, GRID = "#ffffff", "#111827", "#d1d5db"
CUR, PREV = "#2563eb", "#ea580c"
GRAPH_PALETTES = {
    "depth_disparity": ("#2563eb", "#ea580c"),
    "exponent": ("#0f766e", "#c2410c"),
    "convergence": ("#7c3aed", "#b45309"),
    "gaussian": ("#15803d", "#be123c"),
    "splat": ("#0891b2", "#a16207"),
    "depth_hist": ("#9333ea", "#c2410c"),
    "disp_hist": ("#0e7490", "#be123c"),
    "foreground": ("#16a34a", "#7e22ce"),
    "temporal": ("#c2410c", "#1d4ed8"),
}
X = np.linspace(0, 1, 501, dtype=np.float32)


@dataclass
class GraphContext:
    prev_cfg: Optional[SmartDepthConfig] = None      # configuration before the last change (overlay)
    result: Optional[object] = None                  # StageResult processed with the CURRENT config
    prev_result: Optional[object] = None             # StageResult processed with prev_cfg
    frame_width: Optional[int] = None                # processed-frame width (defaults to result width / reference width)
    signals: Optional[dict] = None                   # temporal signals (real video)
    annotate: bool = True                            # parameter box + badge on the figure
    frame_label: str = ""
    extra: Dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- helpers
def _fig(nrows=1, ncols=1, w=6.4, h=4.2):
    fig, axs = plt.subplots(nrows, ncols, figsize=(w * ncols if ncols > 1 else w, h))
    fig.patch.set_facecolor(BG)
    for ax in np.atleast_1d(axs).ravel():
        _style(ax)
    return fig, axs


def _style(ax):
    ax.set_facecolor(BG)
    ax.tick_params(colors="#374151", labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.65, alpha=0.75)
    ax.title.set_color(FG)
    ax.title.set_fontsize(9)
    ax.xaxis.label.set_color("#374151")
    ax.yaxis.label.set_color("#374151")
    ax.xaxis.label.set_fontsize(8)
    ax.yaxis.label.set_fontsize(8)


def _leg(ax, **kw):
    ax.legend(fontsize=7, facecolor="white", edgecolor=GRID, labelcolor="#374151", framealpha=0.96, **kw)


def _need(r, what="a processed frame"):
    if r is None:
        raise ValueError(f"This graph needs {what} - load media and run a preview first (no placeholder data is drawn).")


def _w(d, **kw):
    x = copy.deepcopy(d)
    for k, v in kw.items():
        setattr(x, k, v)
    return x


def _width(cfg, ctx):
    if ctx is not None and ctx.frame_width:
        return int(ctx.frame_width)
    if ctx is not None and ctx.result is not None:
        return int(ctx.result.depth_final.shape[1])
    return cfg.disparity.reference_width or None


def _changed(cfg, ctx, gid, kind="analytical"):
    """previous config if it differs in a parameter this graph depends on, else None"""
    if ctx is None or ctx.prev_cfg is None:
        return None
    deps = R.graph_deps(gid, kind)
    return ctx.prev_cfg if any(ctx.prev_cfg.get(p) != cfg.get(p) for p in deps) else None


def mapping_mode(d) -> str:
    if d.log_weight == 0:
        return "linear" if d.exponent == 1 else f"power law  x^{d.exponent:g}"
    if d.log_weight == 1:
        return f"logarithmic  (k={d.log_k:g})"
    return f"log+power blend  (a={d.log_weight:g}, k={d.log_k:g}, g={d.exponent:g})"


def _g(x):
    return f"{x:g}"


def params_line(gid: str, cfg: SmartDepthConfig, kind: str) -> str:
    """Current values of the parameters this graph depends on (subset of reactive.DEPS)."""
    d, r, s = cfg.disparity, cfg.refine, cfg.stereo
    disp = f"D={_g(d.max_disparity)}px  c={_g(d.convergence)}  g={_g(d.exponent)}  a={_g(d.log_weight)}  k={_g(d.log_k)}  ref_w={d.reference_width}"
    filt = (f"bilateral({r.bilateral_d},{_g(r.bilateral_sigma_color)},{_g(r.bilateral_sigma_space)}){'' if r.bilateral else '[off]'}  "
            f"guided={'on(r=%d,eps=%g)' % (r.guided_radius, r.guided_eps) if r.guided else 'off'}  unsharp={_g(r.sharpen_amount)}(sigma={_g(r.sharpen_sigma)})  gauss={r.gaussian_kernels}  filters={'on' if r.enabled else 'OFF'}")
    temporal_filt = (f"bilateral({r.bilateral_d},{_g(r.bilateral_sigma_color)}){'' if r.bilateral else '[off]'}  "
                     f"guided={'on(r=%d,eps=%g)' % (r.guided_radius, r.guided_eps) if r.guided else 'off'}  unsharp={_g(r.sharpen_amount)}(sigma={_g(r.sharpen_sigma)})  gauss={r.gaussian_kernels}  filters={'on' if r.enabled else 'OFF'}")
    fg = f"gamma={_g(r.depth_gamma)}  fg x{_g(r.foreground_boost)} @P{_g(r.foreground_percentile)}  mask_blur={r.foreground_mask_blur}"
    splat = f"mode={s.warp_mode}  sigma={_g(s.splat_sigma)}  r={s.splat_radius}  weight={s.splat_weight}  beta={_g(s.splat_depth_sharpness)}  hole_thr={_g(s.hole_threshold)}"
    return {
        "depth_disparity": disp, "exponent": disp, "convergence": disp,
        "gaussian": filt + f"\nsplat sigma={_g(s.splat_sigma)} r={s.splat_radius}",
        "splat": splat,
        "depth_hist": filt + "\n" + fg,
        "disp_hist": disp + f"  smooth={d.smooth_kernel}  crop={_g(s.edge_crop_ratio)}\n" + filt + "\n" + fg,
        "foreground": filt + "\n" + fg,
        "temporal": f"temporal={'on' if r.temporal_enabled else 'OFF'}  alpha={_g(r.temporal_alpha)}" +
                    (("\n" + temporal_filt + "\n" + fg) if kind == "video" else ""),
    }[gid]


BADGES = {"analytical": ("ANALYTICAL  (formula, current config)", "#38bdf8"),
          "frame": ("PROCESSED FRAME DATA", "#34d399"),
          "video": ("VIDEO DATA  (real consecutive frames)", "#34d399"),
          "synthetic": ("ANALYTICAL DEMONSTRATION - SYNTHETIC SIGNAL", "#f59e0b")}


def _finish(fig, gid, cfg, ctx, kind, note=""):
    ctx = ctx or GraphContext()
    stale = False
    if kind in ("frame",) and ctx.result is not None and getattr(ctx.result, "config_fingerprint", None):
        stale = ctx.result.config_fingerprint != cfg.fingerprint()
    # Keep parameter/provenance text out of the graph; it belongs in the paper table.
    if stale:
        fig.text(0.5, 0.995, "STALE DATA — reprocess with the active configuration",
                 ha="center", va="top", fontsize=8, color="#b91c1c", weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97) if stale else None)
    fig._sd = getattr(fig, "_sd", {})
    fig._sd.update(gid=gid, kind=kind, stale=stale)
    return fig


# ------------------------------------------------------------------------------------ 1 depth -> disparity
def depth_vs_disparity(cfg: SmartDepthConfig, ctx: Optional[GraphContext] = None):
    d = cfg.disparity
    w = _width(cfg, ctx)
    fig, ax = _fig()
    variants = [("current  " + mapping_mode(d), d), ("linear (a=0, g=1)", _w(d, log_weight=0.0, exponent=1.0)),
                (f"power only (g={d.exponent:g})", _w(d, log_weight=0.0)), (f"log only (k={d.log_k:g})", _w(d, log_weight=1.0))]
    sd = {"x": X, "width": w}
    for (n, dd), col in zip(variants, [CUR, "#94a3b8", "#60a5fa", "#34d399"]):
        y = 2 * transfer_curve(X, dd, w)
        ax.plot(X, y, label=n, color=col, lw=2.6 if n.startswith("current") else 1.2)
        sd[n.split()[0]] = y
    if d.reference_width and w and w != d.reference_width:
        ax.plot(X, 2 * transfer_curve(X, d, d.reference_width), color=CUR, ls=":", lw=1, label=f"current @ reference width {d.reference_width}")
    prev = _changed(cfg, ctx, "depth_disparity")
    if prev is not None:
        ax.plot(X, 2 * transfer_curve(X, prev.disparity, _width(prev, ctx) if not ctx.frame_width else ctx.frame_width),
                color=PREV, ls="--", lw=1.6, label="previous configuration")
    cur = sd["current"]
    ax.axhline(0, color="#475569", lw=0.8)
    ax.axvline(d.convergence, color="#818cf8", ls=":", label=f"convergence c={d.convergence:g}  (zero parallax)")
    ax.scatter([d.convergence], [0], color="#818cf8", zorder=5)
    ax.axhline(cur.max(), color=CUR, lw=0.6, ls="--")
    ax.axhline(cur.min(), color=CUR, lw=0.6, ls="--")
    ax.text(0.99, cur.max(), f" max +{cur.max():.1f}px (near, pops out)", color=CUR, fontsize=7, ha="right", va="bottom")
    ax.text(0.01, cur.min(), f" min {cur.min():.1f}px (far, recedes)", color=CUR, fontsize=7, ha="left", va="top")
    ax.set_xlabel("normalised depth  d   (0 = far -> 1 = near)")
    ax.set_ylabel("relative parallax between eyes  (px)")
    ax.set_title(f"Depth -> disparity   D = {_g(d.max_disparity)} px @ width {d.reference_width or 'native'}" +
                 (f"  -> {effective_D(d, w):.1f} px @ {w}" if w and d.reference_width and w != d.reference_width else ""))
    _leg(ax, loc="upper left")
    fig._sd = sd
    return _finish(fig, "depth_disparity", cfg, ctx, "analytical")


# ------------------------------------------------------------------ 2 / 3 sensitivity families
def _family(cfg, ctx, gid, field, values, fmt, title, xlabel="normalised depth  d"):
    d = cfg.disparity
    w = _width(cfg, ctx)
    cur_v = getattr(d, field)
    vals = sorted(set(list(values) + [cur_v]))
    fig, ax = _fig()
    sd = {"x": X, "curves": {}, "width": w}
    cols = plt.cm.cool(np.linspace(0.05, 0.95, len(vals)))
    for v, col in zip(vals, cols):
        if v == cur_v:
            continue
        y = 2 * transfer_curve(X, _w(d, **{field: v}), w)
        ax.plot(X, y, color=col, lw=1.1, alpha=0.85, label=fmt.format(v))
        sd["curves"][v] = y
    y = 2 * transfer_curve(X, d, w)
    ax.plot(X, y, color=CUR, lw=3.0, label="current  " + fmt.format(cur_v))
    sd["curves"][cur_v] = y
    prev = _changed(cfg, ctx, gid)
    if prev is not None:
        ax.plot(X, 2 * transfer_curve(X, prev.disparity, w), color=PREV, ls="--", lw=1.6, label="previous  " + fmt.format(getattr(prev.disparity, field)))
    ax.axhline(0, color="#475569", lw=0.8)
    ax.axvline(d.convergence, color="#818cf8", ls=":", lw=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("relative parallax (px)")
    ax.set_title(title)
    _leg(ax, loc="upper left")
    fig._sd = sd
    return _finish(fig, gid, cfg, ctx, "analytical")


def exponent_comparison(cfg, ctx: Optional[GraphContext] = None, exps=(0.5, 0.7, 0.85, 1.0, 1.3)):
    return _family(cfg, ctx, "exponent", "exponent", exps, "g={:g}", "Disparity exponent comparison  (current highlighted)")


def convergence_comparison(cfg, ctx: Optional[GraphContext] = None, convs=(0.3, 0.4, 0.48, 0.6, 0.7)):
    return _family(cfg, ctx, "convergence", "convergence", convs, "c={:g}", "Convergence adjustment  (current highlighted)")


def sensitivity_figure(cfg, ctx, field):
    """Extra family curves for Mathematics Exploration (max_disparity / log_weight / log_k / exponent / convergence)."""
    spec = {"max_disparity": ((20, 30, 36, 48, 64), "D={:g}px"), "log_weight": ((0, 0.25, 0.5, 0.75, 1.0), "a={:g}"),
            "log_k": ((0.5, 1.5, 2.5, 4, 6), "k={:g}"), "exponent": ((0.5, 0.7, 0.85, 1.0, 1.3), "g={:g}"),
            "convergence": ((0.3, 0.4, 0.48, 0.6, 0.7), "c={:g}")}[field]
    return _family(cfg, ctx, "depth_disparity" if field not in ("exponent", "convergence") else field, field, spec[0], spec[1],
                   f"Sensitivity to {field}  (current highlighted)")


# --------------------------------------------------------------------------------- 4 Gaussian / bilateral
def cv_sigma(k: int) -> float:
    """sigma OpenCV uses when sigma=0 (GaussianBlur(..., (k,k), 0) as called by the refiner)."""
    return 0.3 * ((k - 1) * 0.5 - 1) + 0.8


def gaussian_kernels(cfg, ctx: Optional[GraphContext] = None):
    r, s = cfg.refine, cfg.stereo
    ks = list(r.gaussian_kernels) if r.enabled else []
    fig = plt.figure(figsize=(9, 5.4))
    fig.patch.set_facecolor(BG)
    gs = GridSpec(2, 3, figure=fig)
    a0, a1, a2, a3 = (fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]))
    a4 = fig.add_subplot(gs[1, 2])
    for a in (a0, a1, a2, a3, a4):
        _style(a)
    sd = {"kernels": {}, "kernel_sigma": {}}
    prof = np.array([1.0])
    for k in ks:
        g = cv2.getGaussianKernel(int(k), -1).ravel()      # exactly the kernel cv2.GaussianBlur((k,k), 0) applies
        a0.plot(np.arange(k) - k // 2, g, label=f"k={k}  sigma={cv_sigma(k):.2f}")
        sd["kernels"][int(k)] = g
        sd["kernel_sigma"][int(k)] = cv_sigma(k)
        prof = np.convolve(prof, g)
    if ks:
        x = np.arange(len(prof)) - len(prof) // 2
        meas = float(np.sqrt((prof * x ** 2).sum()))
        ana = float(np.sqrt(sum(cv_sigma(k) ** 2 for k in ks)))
        a0.plot(x, prof, "w--", lw=1.5, label=f"cascade: sigma {meas:.2f} (= sqrt(sum sigma^2) {ana:.2f})")
        a0.set_xlim(-max(ks), max(ks))
        sd.update(cascade=prof, cascade_sigma=meas)
    else:
        a0.text(0.5, 0.5, "Gaussian cascade off" + ("  (refine.enabled = False)" if not r.enabled else ""), transform=a0.transAxes,
                ha="center", color="#94a3b8")
    prev = _changed(cfg, ctx, "gaussian")
    if prev is not None and prev.refine.enabled and prev.refine.gaussian_kernels:
        pp = np.array([1.0])
        for k in prev.refine.gaussian_kernels:
            pp = np.convolve(pp, cv2.getGaussianKernel(int(k), -1).ravel())
        a0.plot(np.arange(len(pp)) - len(pp) // 2, pp, color=PREV, ls="--", lw=1.4, label="previous cascade")
    a0.set_title("Depth Gaussian cascade (actual 1-D kernels)")
    a0.set_xlabel("pixel offset  x")
    a0.set_ylabel("kernel weight")
    if ks or prev is not None:
        _leg(a0)
    # splat taps (existing panel)
    o, g = _gauss_taps(float(s.splat_sigma), int(s.splat_radius))
    a1.bar(o, g, color=CUR)
    a1.set_title("Splat taps")
    a1.set_xlabel(f"destination offset (px)   sigma={s.splat_sigma:g}, r={s.splat_radius}")
    a1.set_ylabel("tap weight")
    sd["splat_taps"] = (o, g)
    # bilateral weights: OpenCV window radius d/2, weights exp(-r^2/2 sigma_s^2) * exp(-dI^2/2 sigma_c^2)
    if r.enabled and r.bilateral:
        rr = np.arange(0, max(int(r.bilateral_d) // 2, 1) + 1)
        ws = np.exp(-rr ** 2 / (2 * r.bilateral_sigma_space ** 2))
        di = np.arange(0, 256)
        wr = np.exp(-di ** 2 / (2 * r.bilateral_sigma_color ** 2))
        a2.plot(rr, ws, color="#60a5fa", marker="o", ms=3)
        a3.plot(di, wr, color="#34d399")
        a2.set_ylim(0, 1.05)
        a3.set_ylim(0, 1.05)
        a3.text(0.97, 0.9, f"weight at dI=255: {wr[-1]:.2f}", transform=a3.transAxes, ha="right", fontsize=7, color="#94a3b8")
        sd.update(bil_space=(rr, ws), bil_range=(di, wr))
    else:
        for a in (a2, a3):
            a.text(0.5, 0.5, "bilateral off", transform=a.transAxes, ha="center", color="#94a3b8")
    a2.set_title("Bilateral spatial weight")
    a2.set_xlabel(f"distance r (px)   d={r.bilateral_d}, sigma_s={_g(r.bilateral_sigma_space)}")
    a2.set_ylabel("weight")
    a3.set_title("Bilateral range weight")
    a3.set_xlabel(f"depth diff dI (0-255)   sigma_c={_g(r.bilateral_sigma_color)}")
    a3.set_ylabel("weight")
    a4.axis("off")
    txt = [f"guided filter: {'ON  radius=%d eps=%g' % (r.guided_radius, r.guided_eps) if r.guided and r.enabled else 'off'}",
           f"unsharp mask: {'amount=%g sigma=%g' % (r.sharpen_amount, r.sharpen_sigma) if r.sharpen_amount > 0 and r.enabled else 'off'}",
           "", "order: bilateral -> guided -> unsharp -> Gaussians", "(bilateral runs on 8-bit depth)"]
    a4.text(0.02, 0.95, "\n".join(txt), va="top", fontsize=7.5, color="#cbd5e1", family="monospace")
    fig._sd = sd
    return _finish(fig, "gaussian", cfg, ctx, "analytical")


# --------------------------------------------------------------------------------------- 5 splat weights
def splat_weights(cfg, ctx: Optional[GraphContext] = None):
    s = cfg.stereo
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.4))
    fig.patch.set_facecolor(BG)
    a, b, c, e = axs.ravel()
    for ax in (a, b, c, e):
        _style(ax)
    o, g = _gauss_taps(float(s.splat_sigma), int(s.splat_radius))
    sd = {"taps": (o, g)}
    # (a) tap weights vs distance, with smooth Gaussian
    xs = np.linspace(-s.splat_radius - 0.5, s.splat_radius + 0.5, 200)
    gg = np.exp(-xs ** 2 / (2 * s.splat_sigma ** 2))
    gg /= np.exp(-(np.arange(-s.splat_radius, s.splat_radius + 1) ** 2) / (2 * s.splat_sigma ** 2)).sum()
    a.plot(xs, gg, color="#94a3b8", lw=1, label="continuous Gaussian")
    a.bar(o, g, color=CUR, alpha=0.8, label=f"taps (sigma={s.splat_sigma:g}, r={s.splat_radius})")
    a.set_title("Splat kernel profile  g(o)=exp(-o^2/2sigma^2)/Z")
    a.set_xlabel("destination distance o (px)")
    a.set_ylabel("tap weight")
    _leg(a)
    # (b) depth weight
    leg = _w(s, splat_weight="legacy")
    zw = _w(s, splat_weight="zweighted")
    b.plot(X, splat_depth_weight(X, leg), label="legacy  0.5+0.5d", color="#94a3b8", lw=2.4 if s.splat_weight == "legacy" else 1)
    b.plot(X, splat_depth_weight(X, zw), label=f"z-weighted  exp(beta(d-1)), beta={s.splat_depth_sharpness:g}", color="#34d399",
           lw=2.4 if s.splat_weight == "zweighted" else 1)
    b.set_yscale("log")
    prev = _changed(cfg, ctx, "splat")
    if prev is not None:
        b.plot(X, splat_depth_weight(X, prev.stereo), color=PREV, ls="--", label="previous")
    b.set_title(f"Depth weight w(d)   active: {s.splat_weight}")
    b.set_xlabel("source depth d (near = 1)")
    b.set_ylabel("weight (log)")
    _leg(b)
    sd["w_legacy"], sd["w_z"] = splat_depth_weight(X, leg), splat_depth_weight(X, zw)
    # (c) pixel contribution example: near pixel (d=.9) lands on the destination tap, far pixel (d=.3) one px away
    dn, df, on, of_ = 0.9, 0.3, 0, 1
    gn = float(np.exp(-on ** 2 / (2 * s.splat_sigma ** 2)))
    gf = float(np.exp(-of_ ** 2 / (2 * s.splat_sigma ** 2)))
    bars = {}
    for name, sc in (("legacy", leg), ("z-weighted", zw)):
        wn = float(splat_depth_weight(dn, sc)) * gn
        wf = float(splat_depth_weight(df, sc)) * gf
        bars[name] = (100 * wn / (wn + wf), 100 * wf / (wn + wf))
    xi = np.arange(2)
    c.bar(xi - 0.18, [bars["legacy"][0], bars["z-weighted"][0]], 0.36, color="#f87171", label="near pixel d=0.9 (at offset 0)")
    c.bar(xi + 0.18, [bars["legacy"][1], bars["z-weighted"][1]], 0.36, color="#60a5fa", label="far pixel d=0.3 (at offset 1)")
    c.set_xticks(xi)
    c.set_xticklabels(["legacy", "z-weighted"])
    c.set_xlabel("depth-weight mode")
    c.set_ylabel("share of destination colour (%)")
    c.set_title("Contribution to one pixel (example)")
    c.set_ylim(0, 105)
    _leg(c)
    sd["contrib"] = bars
    # (d) hole coverage
    dist = np.arange(0, s.splat_radius + 3)
    cov = np.array([np.exp(-d_ ** 2 / (2 * s.splat_sigma ** 2)) / np.exp(-(np.arange(-s.splat_radius, s.splat_radius + 1) ** 2) / (2 * s.splat_sigma ** 2)).sum() if d_ <= s.splat_radius else 0.0 for d_ in dist])
    e.step(dist, cov, where="mid", color=CUR, lw=2, label="coverage from one landing source")
    e.axhline(s.hole_threshold, color="#fbbf24", ls="--", label=f"hole threshold {s.hole_threshold:g}")
    e.set_title("Coverage vs gap  (hole if below tau)")
    e.set_xlabel("distance from nearest landing (px)")
    e.set_ylabel("coverage")
    _leg(e)
    sd["coverage"] = (dist, cov)
    if s.warp_mode != "soft":
        fig.text(0.5, 0.5, f"warp mode '{s.warp_mode}' does not use this kernel\n(values shown for the soft-splat settings)", ha="center",
                 va="center", color="#fbbf24", fontsize=9, alpha=0.9, bbox=dict(facecolor=BG, edgecolor="#fbbf24"))
    fig._sd = sd
    return _finish(fig, "splat", cfg, ctx, "analytical")


# ------------------------------------------------------------------------------------ 6 / 7 histograms
def _prev_res(cfg, ctx, gid):
    if ctx is None or ctx.prev_result is None or ctx.prev_cfg is None:
        return None
    return ctx.prev_result if _changed(cfg, ctx, gid, "frame") is not None else None


def depth_histogram(r, cfg: Optional[SmartDepthConfig] = None, ctx: Optional[GraphContext] = None):
    _need(r)
    cfg = cfg or (SmartDepthConfig.from_dict(r.config) if r.config else SmartDepthConfig())
    fig, ax = _fig()
    sd = {}
    for key, arr, n, c in (("raw", r.depth_raw, "raw", "#94a3b8"), ("normalized", r.depth_normalized, "normalized", "#60a5fa"),
                           ("final", r.depth_final, "final", CUR)):
        h, e = np.histogram(arr.ravel(), bins=80, range=(0, 1))
        ax.stairs(h, e, color=c, lw=1.6, label=n)
        sd[key] = h
    pr = _prev_res(cfg, ctx, "depth_hist")
    if pr is not None:
        h, e = np.histogram(pr.depth_final.ravel(), bins=80, range=(0, 1))
        ax.stairs(h, e, color=PREV, ls="--", lw=1.3, label="previous final")
    ax.set_xlabel("depth value  (0 far -> 1 near)")
    ax.set_ylabel("pixel count")
    ax.set_title(f"Depth histogram  ({r.depth_final.shape[1]}x{r.depth_final.shape[0]} px, backend {r.depth_backend})")
    _leg(ax)
    fig._sd = {"hist": sd}
    return _finish(fig, "depth_hist", cfg, _with_result(ctx, r), "frame")


def _with_result(ctx, r):
    ctx = ctx or GraphContext()
    if ctx.result is None:
        ctx = copy.copy(ctx)
        ctx.result = r
    return ctx


def disparity_histogram(r, cfg: Optional[SmartDepthConfig] = None, ctx: Optional[GraphContext] = None):
    _need(r)
    cfg = cfg or (SmartDepthConfig.from_dict(r.config) if r.config else SmartDepthConfig())
    rel = 2 * r.disparity.ravel() * r.crop_zoom
    fig, ax = _fig()
    h, e = np.histogram(rel, bins=100)
    ax.stairs(h, e, fill=True, color=CUR, alpha=0.85, label="current")
    sd = {"rel": rel, "hist": (h, e)}
    pr = _prev_res(cfg, ctx, "disp_hist")
    if pr is not None:
        rp = 2 * pr.disparity.ravel() * pr.crop_zoom
        hp, ep = np.histogram(rp, bins=100)
        ax.stairs(hp, ep, color=PREV, ls="--", lw=1.4, label="previous")
    ax.axvline(0, color="#818cf8", ls=":", label="zero parallax (screen plane)")
    ax.set_xlabel("relative parallax (px, + near / - far)")
    ax.set_ylabel("pixel count")
    ax.set_title(f"Disparity distribution  [{rel.min():.1f}, {rel.max():.1f}] px   (frame width {r.disparity.shape[1]})")
    _leg(ax)
    fig._sd = sd
    return _finish(fig, "disp_hist", cfg, _with_result(ctx, r), "frame")


# --------------------------------------------------------------------------------- 8 foreground enhancement
def foreground_enhancement(cfg, r, ctx: Optional[GraphContext] = None):
    _need(r)
    c = cfg.refine
    d = r.depth_normalized
    thr = float(np.percentile(d, c.foreground_percentile))
    fig = plt.figure(figsize=(8.4, 5.4))
    fig.patch.set_facecolor(BG)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.15])
    imgs = [(r.depth_raw, "original depth (raw)"), (r.depth_normalized, "before enhancement (normalised+gamma)"),
            (r.depth_foreground, "after enhancement")]
    for i, (im, t) in enumerate(imgs):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, cmap="inferno", vmin=0, vmax=1)
        ax.set_title(t, fontsize=7.5, color=FG)
        ax.axis("off")
    a_t, a_h = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2])
    _style(a_t)
    _style(a_h)
    m = np.clip((X - thr) / (1 - thr + 1e-6), 0, 1)
    out = np.clip(X + m * (c.foreground_boost - 1) * X, 0, 1)
    a_t.plot(X, X, color="#94a3b8", label="identity (no boost)")
    a_t.plot(X, out, color=CUR, lw=2.2, label=f"boost x{c.foreground_boost:g}  (pre-blur mask)")
    pv = _prev_res(cfg, ctx, "foreground")
    if ctx is not None and ctx.prev_cfg is not None and _changed(cfg, ctx, "foreground", "frame") is not None and pv is not None:
        pc = ctx.prev_cfg.refine
        pt = float(np.percentile(pv.depth_normalized, pc.foreground_percentile))
        pm = np.clip((X - pt) / (1 - pt + 1e-6), 0, 1)
        a_t.plot(X, np.clip(X + pm * (pc.foreground_boost - 1) * X, 0, 1), color=PREV, ls="--", label="previous")
    a_t.axvline(thr, color="#818cf8", ls=":", label=f"P{c.foreground_percentile:g} = {thr:.3f}  (measured on this frame)")
    a_t.set_xlabel("input depth (after normalise+gamma)")
    a_t.set_ylabel("output depth")
    a_t.set_title("Foreground boost transfer  d' = d + m(d)(B-1)d")
    _leg(a_t, loc="upper left")
    h0, e = np.histogram(r.depth_normalized.ravel(), bins=60, range=(0, 1))
    h1, _ = np.histogram(r.depth_foreground.ravel(), bins=60, range=(0, 1))
    a_h.stairs(h0, e, color="#94a3b8", label="before")
    a_h.stairs(h1, e, color=CUR, label="after")
    a_h.set_xlabel("depth")
    a_h.set_ylabel("pixels")
    a_h.set_title("Histogram before / after")
    _leg(a_h)
    fig._sd = {"thr": thr, "curve": out, "hist_before": h0, "hist_after": h1}
    return _finish(fig, "foreground", cfg, _with_result(ctx, r), "frame")


# ------------------------------------------------------------------------------------------ 9 temporal EMA
def _roi_mask(first_depth):
    return first_depth >= np.percentile(first_depth, 75)


def temporal_signals(cfg: SmartDepthConfig, raw_depths: List[np.ndarray]) -> dict:
    """Run the REAL refiner over consecutive raw depth maps (no stereo) and return the EMA input/output signals.
    Region = foreground (top quartile) of the first frame's refined depth. Fast: reuses cached depth-network output."""
    ref = DepthRefiner(cfg.refine)
    xs, ys, roi = [], [], None
    prev_in = prev_out = None
    fin, fout = [], []
    for raw in raw_depths:
        out, st = ref.process(raw, True)
        if roi is None:
            roi = _roi_mask(st["foreground"])
        xs.append(float(ref.last_input[roi].mean()))
        ys.append(float(out[roi].mean()))
        if prev_in is not None:
            fin.append(float(np.abs(ref.last_input - prev_in).mean()))
            fout.append(float(np.abs(out - prev_out).mean()))
        prev_in, prev_out = ref.last_input.copy(), out.copy()
    return {"x": np.array(xs), "y": np.array(ys), "flicker_in": fin, "flicker_out": fout, "n": len(raw_depths),
            "roi": "foreground region (top quartile) of frame 1"}


def signals_from_sequence(seq) -> dict:
    """From StageResults of run_sequence(): EMA input = depth_foreground (clipped), output = depth_final."""
    roi = _roi_mask(seq[0].depth_foreground)
    xs = [float(r.depth_foreground[roi].mean()) for r in seq]
    ys = [float(r.depth_final[roi].mean()) for r in seq]
    fi = [float(np.abs(seq[i].depth_foreground - seq[i - 1].depth_foreground).mean()) for i in range(1, len(seq))]
    fo = [float(np.abs(seq[i].depth_final - seq[i - 1].depth_final).mean()) for i in range(1, len(seq))]
    return {"x": np.array(xs), "y": np.array(ys), "flicker_in": fi, "flicker_out": fo, "n": len(seq),
            "roi": "foreground region (top quartile) of frame 1"}


def synthetic_signal(n=36):
    x = np.zeros(n)
    x[6:22] = 1.0
    x[22:] = 0.45
    return x


def temporal_stabilization(cfg, seq=None, ctx: Optional[GraphContext] = None):
    r = cfg.refine
    sig = (ctx.signals if ctx is not None and ctx.signals else None)
    if sig is None and seq is not None and len(seq) > 1:
        sig = signals_from_sequence(seq)
    kind = "video" if sig is not None else "synthetic"
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.6))
    fig.patch.set_facecolor(BG)
    a, b = axs
    _style(a)
    _style(b)
    if sig is None:
        x = synthetic_signal()
        y = x.copy()
        if r.temporal_enabled:
            y[0] = x[0]
            for t in range(1, len(x)):
                y[t] = ema_update(y[t - 1], x[t], r.temporal_alpha)
        a.step(np.arange(len(x)), x, where="mid", color="#94a3b8", label="input depth signal x_t (synthetic)")
        a.plot(np.arange(len(x)), y, color=CUR, lw=2.2, label=f"EMA output y_t  alpha={r.temporal_alpha:g}" + ("" if r.temporal_enabled else "  (EMA OFF)"))
        a.set_title("Analytical demonstration - synthetic step signal")
        a.set_xlabel("frame t")
        a.set_ylabel("depth value")
        n_ = np.arange(0, 30)
        b.plot(n_, 1 - r.temporal_alpha ** (n_ + 1), color=CUR, lw=2, label=f"step response 1-alpha^(n+1)  alpha={r.temporal_alpha:g}")
        pc = _changed(cfg, ctx, "temporal", "synthetic")
        if pc is not None:
            b.plot(n_, 1 - pc.refine.temporal_alpha ** (n_ + 1), color=PREV, ls="--", label=f"previous alpha={pc.refine.temporal_alpha:g}")
        half = np.log(0.5) / np.log(max(r.temporal_alpha, 1e-6)) if 0 < r.temporal_alpha < 1 else 0
        b.axhline(0.5, color="#475569", lw=0.8)
        b.set_title(f"Step response  (half-life = {half:.1f} frames)" if r.temporal_enabled else "Step response (EMA off: instant)")
        b.set_xlabel("frames after a step")
        b.set_ylabel("response")
        fig._sd = {"x": x, "y": y, "step": 1 - r.temporal_alpha ** (n_ + 1)}
    else:
        t = np.arange(len(sig["x"]))
        a.plot(t, sig["x"], color="#94a3b8", marker="o", ms=3, label="input depth signal (EMA input)")
        a.plot(t, sig["y"], color=CUR, lw=2.2, marker="o", ms=3, label=f"smoothed depth (EMA out)  alpha={r.temporal_alpha:g}" + ("" if r.temporal_enabled else "  (EMA OFF)"))
        a.set_title(f"Mean depth, foreground region of frame 1  ({sig['n']} real frames)")
        a.set_xlabel("frame t")
        a.set_ylabel("mean depth")
        if sig["flicker_in"]:
            b.plot(sig["flicker_in"], color="#94a3b8", label="input |frame-to-frame change|")
            b.plot(sig["flicker_out"], color=CUR, label="output |frame-to-frame change|")
        b.set_title(f"Measured flicker  (mean in {np.mean(sig['flicker_in']):.4f} -> out {np.mean(sig['flicker_out']):.4f})" if sig["flicker_in"] else "")
        b.set_xlabel("frame pair")
        b.set_ylabel("mean |dd|")
        fig._sd = {"x": sig["x"], "y": sig["y"], "flicker_in": sig["flicker_in"], "flicker_out": sig["flicker_out"]}
    _leg(a)
    _leg(b)
    return _finish(fig, "temporal", cfg, ctx, kind)


# --------------------------------------------------------------------------------------------- registry
GRAPHS = {  # display name (unchanged from v1) -> (callable, needs)
    "Depth -> disparity (linear vs non-linear)": (depth_vs_disparity, "cfg"),
    "Disparity exponent comparison": (exponent_comparison, "cfg"),
    "Convergence adjustment": (convergence_comparison, "cfg"),
    "Gaussian kernels (depth cascade + splat taps)": (gaussian_kernels, "cfg"),
    "Splat weight function": (splat_weights, "cfg"),
    "Depth histogram": (depth_histogram, "result"),
    "Disparity histogram": (disparity_histogram, "result"),
    "Foreground enhancement": (foreground_enhancement, "cfg+result"),
    "Temporal stabilisation": (temporal_stabilization, "cfg+seq"),
}
NAME_TO_ID = dict(zip(GRAPHS, R.GRAPH_IDS))
ID_TO_NAME = {v: k for k, v in NAME_TO_ID.items()}


def make_graph(name: str, cfg, result=None, seq=None, ctx: Optional[GraphContext] = None):
    if name in R.GRAPH_IDS:
        name = ID_TO_NAME[name]
    fn, needs = GRAPHS[name]
    global CUR, PREV
    CUR, PREV = GRAPH_PALETTES.get(NAME_TO_ID[name], ("#2563eb", "#ea580c"))
    if ctx is None:
        ctx = GraphContext()
    if result is not None and ctx.result is None:
        ctx = copy.copy(ctx)
        ctx.result = result
    return {"cfg": lambda: fn(cfg, ctx), "result": lambda: fn(result, cfg, ctx), "cfg+result": lambda: fn(cfg, result, ctx),
            "cfg+seq": lambda: fn(cfg, seq, ctx)}[needs]()


def equations_md(cfg: SmartDepthConfig) -> str:
    """Kept for backward compatibility; the dashboard uses dashboard.equations.equation_block per graph."""
    from ..dashboard.equations import all_equations_md
    return all_equations_md(cfg)


def fig_to_array(fig, dpi: int = 100) -> np.ndarray:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white", edgecolor="white")
    plt.close(fig)
    buf.seek(0)
    from PIL import Image
    return np.array(Image.open(buf).convert("RGB"))

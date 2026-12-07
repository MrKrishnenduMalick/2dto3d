"""
Live equations: for every graph, the general (symbolic) equation, the CURRENT equation with this configuration's numbers
substituted, the parameter values, a plain-language glossary and a short explanation. Values are read from the same config
(and, where noted, measured on the processed frame), so the text can never disagree with the engine.
"""
from typing import List, Optional

import numpy as np

from ..config import SmartDepthConfig
from ..core.disparity import _F, effective_D, transfer_curve
from ..core.stereo import _gauss_taps
from . import reactive as R


def _n(x, p=4):
    return f"{float(x):.{p}g}"


def _rw(cfg, ctx):
    from ..research.graphs import _width
    return _width(cfg, ctx)


def _F_tex(d):
    a, k, g = d.log_weight, d.log_k, d.exponent
    if a == 0:
        return f"F(x)=x^{{{_n(g)}}}"
    if a == 1:
        return f"F(x)=\\frac{{\\ln(1+{_n(k)}x)}}{{\\ln(1+{_n(k)})}}"
    return (f"F(x)={_n(a)}\\,\\frac{{\\ln(1+{_n(k)}x)}}{{\\ln(1+{_n(k)})}}+{_n(1 - a)}\\,x^{{{_n(g)}}}")


def _disp_current(cfg, ctx):
    d = cfg.disparity
    w = _rw(cfg, ctx)
    De = effective_D(d, w)
    m = max(d.convergence, 1 - d.convergence)
    Fm = float(_F(np.float32(m), d.log_weight, d.log_k, d.exponent))
    K = (De / 2) / (Fm + 1e-8)
    hi, lo = float(2 * transfer_curve(np.float32(1.0), d, w)), float(2 * transfer_curve(np.float32(0.0), d, w))
    tex = (f"{_F_tex(d)}\\\\m=\\max({_n(d.convergence)},{_n(1 - d.convergence)})={_n(m)},\\ F(m)={_n(Fm)}\\\\"
           f"s(d)=\\operatorname{{sign}}(d-{_n(d.convergence)})\\cdot\\frac{{{_n(De)}}}{{2}}\\cdot\\frac{{F(|d-{_n(d.convergence)}|)}}{{{_n(Fm)}}}\\\\"
           f"=\\operatorname{{sign}}(d-{_n(d.convergence)})\\cdot{_n(K)}\\cdot F(|d-{_n(d.convergence)}|)")
    scale = (f"**D_eff = D x w / w_ref = {_n(d.max_disparity)} x {w} / {d.reference_width} = {_n(De)} px** (this frame is {w}px wide; D is defined at {d.reference_width}px).  "
             if d.reference_width and w and w != d.reference_width else "")
    extra = scale + f"relative parallax = 2s:  **{hi:+.2f} px** at d = 1 (nearest),  **{lo:+.2f} px** at d = 0 (farthest),  0 px at d = {_n(d.convergence)}."
    return tex, extra, De, w


def _current(gid, cfg, ctx):
    """(latex, extra markdown) with current numbers."""
    r, s = cfg.refine, cfg.stereo
    if gid in ("depth_disparity", "exponent", "convergence"):
        tex, extra, De, w = _disp_current(cfg, ctx)
        if gid == "exponent":
            extra += f"  The graph varies only g (now {_n(cfg.disparity.exponent)}); D, c, a, k stay at the values above."
        if gid == "convergence":
            extra += f"  The graph varies only c (now {_n(cfg.disparity.convergence)}); D, g, a, k stay at the values above."
        return tex, extra
    if gid == "gaussian":
        if not r.enabled or not r.gaussian_kernels:
            g = "Gaussian cascade: **off**"
            tex = "\\text{(no depth Gaussian applied)}"
        else:
            sig = [0.3 * ((k - 1) * 0.5 - 1) + 0.8 for k in r.gaussian_kernels]
            tex = ("\\\\".join(f"k_{{{i + 1}}}={k}\\Rightarrow\\sigma_{{{i + 1}}}=0.3\\left(\\frac{{{k}-1}}{{2}}-1\\right)+0.8={_n(sg)}"
                                for i, (k, sg) in enumerate(zip(r.gaussian_kernels, sig))) +
                   f"\\\\\\sigma_{{tot}}=\\sqrt{{{'+'.join(_n(x * x) for x in sig)}}}={_n(np.sqrt(sum(x * x for x in sig)))}")
            g = ""
        bil = (f"Bilateral: d={r.bilateral_d} (radius {r.bilateral_d // 2}), sigma_s={_n(r.bilateral_sigma_space)}, sigma_c={_n(r.bilateral_sigma_color)}"
               if r.enabled and r.bilateral else "Bilateral: **off**")
        return tex, f"{g}  {bil}.  Splat taps sigma={_n(s.splat_sigma)}, r={s.splat_radius}."
    if gid == "splat":
        o, g = _gauss_taps(float(s.splat_sigma), int(s.splat_radius))
        wz = (f"w(d)=0.5+0.5d" if s.splat_weight == "legacy" else f"w(d)=e^{{{_n(s.splat_depth_sharpness)}(d-1)}}")
        tex = (f"g(o)=\\frac{{e^{{-o^2/(2\\cdot{_n(s.splat_sigma)}^2)}}}}{{Z}},\\quad o\\in\\{{{-s.splat_radius},\\dots,{s.splat_radius}\\}}\\Rightarrow "
               f"g=[{',\\,'.join(_n(v, 3) for v in g)}]\\\\{wz},\\qquad \\text{{hole if }}\\textstyle\\sum g<{_n(s.hole_threshold)}")
        return tex, f"Active warp mode: **{s.warp_mode}**" + ("" if s.warp_mode == "soft" else " (the soft-splat kernel is not used in this mode).")
    if gid == "depth_hist":
        tex = f"d_n=\\left(\\frac{{d_f-\\min d_f}}{{\\max d_f-\\min d_f}}\\right)^{{{_n(r.depth_gamma)}}}"
        ex = ""
        if ctx is not None and ctx.result is not None:
            ex = (f"Measured on this frame: refined depth range [{ctx.result.depth_refined.min():.3f}, {ctx.result.depth_refined.max():.3f}] "
                  f"before renormalisation; final mean {ctx.result.depth_final.mean():.3f}.")
        return tex, ex
    if gid == "disp_hist":
        De = effective_D(cfg.disparity, _rw(cfg, ctx))
        crop = int(De * s.edge_crop_ratio)
        z = None
        if ctx is not None and ctx.result is not None:
            z = ctx.result.crop_zoom
            w = ctx.result.depth_final.shape[1]
        w = _rw(cfg, ctx) or 0
        tex = (f"p_{{rel}}=2\\,s(d_{{final}})\\,z\\\\z=\\frac{{w}}{{w-2\\lfloor D_{{eff}}\\rho\\rfloor}}\\\\D_{{eff}}={_n(De)},\\ \\rho={_n(s.edge_crop_ratio)},"
               f"\\ \\lfloor D_{{eff}}\\rho\\rfloor={crop}" + (f",\\ z={_n(z)}" if z else ""))
        return tex, "Disparity map smoothed with a %d-px Gaussian before the histogram." % cfg.disparity.smooth_kernel if cfg.disparity.smooth_kernel else ""
    if gid == "foreground":
        P = None
        if ctx is not None and ctx.result is not None:
            P = float(np.percentile(ctx.result.depth_normalized, r.foreground_percentile))
        tex = (f"P=\\text{{percentile}}_{{{_n(r.foreground_percentile)}}}(d)" + (f"={_n(P)}" if P is not None else "") +
               f"\\\\m(d)=\\operatorname{{clip}}\\!\\left(\\frac{{d-P}}{{1-P}},0,1\\right)\\\\d'=d+(G_{{{r.foreground_mask_blur}}}*m)\\,({_n(r.foreground_boost)}-1)\\,d")
        return tex, "Boost is **off** (B = 1)." if r.foreground_boost <= 1 else ""
    if gid == "temporal":
        a = r.temporal_alpha
        half = np.log(0.5) / np.log(a) if 0 < a < 1 else 0
        tex = f"y_t={_n(a)}\\,y_{{t-1}}+{_n(1 - a)}\\,x_t,\\qquad y_0=x_0" + ("" if r.temporal_enabled else "\\quad(\\text{EMA is OFF: } y_t=x_t)")
        return tex, f"Half-life of a step: {half:.1f} frames; weight on the newest frame: {_n(1 - a)}."
    raise KeyError(gid)


GENERAL = {
    "depth_disparity": "s(d)=\\operatorname{sign}(d-c)\\,\\frac{D}{2}\\,\\frac{F(|d-c|)}{F(m)},\\quad F(x)=a\\frac{\\ln(1+kx)}{\\ln(1+k)}+(1-a)x^{g},\\quad m=\\max(c,1-c),\\quad p_{rel}=2s",
    "exponent": "p_{rel}(d)=2\\,s(d;\\,g),\\quad F(x)=a\\frac{\\ln(1+kx)}{\\ln(1+k)}+(1-a)x^{g}",
    "convergence": "p_{rel}(d)=2\\,s(d;\\,c),\\quad s=\\operatorname{sign}(d-c)\\frac{D}{2}\\frac{F(|d-c|)}{F(m)}",
    "gaussian": "G(x)=\\frac{1}{\\sigma\\sqrt{2\\pi}}e^{-x^2/2\\sigma^2},\\ \\sigma_{tot}=\\sqrt{\\textstyle\\sum\\sigma_i^2};\\quad I'(p)=\\frac{\\sum_q I(q)\\,w_s w_r}{\\sum_q w_s w_r},\\ w_s=e^{-\\|p-q\\|^2/2\\sigma_s^2},\\ w_r=e^{-(I_p-I_q)^2/2\\sigma_c^2}",
    "splat": "C(x)=\\frac{\\sum_i w(d_i)\\,g(o_i)\\,c_i}{\\sum_i w(d_i)\\,g(o_i)},\\quad g(o)=\\frac{e^{-o^2/2\\sigma^2}}{Z},\\quad \\text{hole if }\\textstyle\\sum_i g(o_i)<\\tau",
    "depth_hist": "d_n=\\left(\\frac{d_f-\\min d_f}{\\max d_f-\\min d_f}\\right)^{\\gamma},\\quad H(b)=\\#\\{p:\\ d(p)\\in\\text{bin }b\\}",
    "disp_hist": "p_{rel}=2\\,s(d_{final})\\,z,\\quad z=\\frac{w}{w-2\\lfloor D_{eff}\\rho\\rfloor},\\quad D_{eff}=D\\,\\frac{w}{w_{ref}}",
    "foreground": "m(d)=\\operatorname{clip}\\!\\left(\\frac{d-P}{1-P},0,1\\right),\\quad d'=d+(G*m)(B-1)\\,d",
    "temporal": "y_t=\\alpha\\,y_{t-1}+(1-\\alpha)\\,x_t",
}

GLOSSARY = {
    "depth_disparity": [("d", "normalised depth of a pixel (0 = farthest, 1 = nearest)"), ("c", "convergence: the depth that sits exactly on the screen (zero parallax)"),
                        ("D", "maximum parallax between the two eyes, in pixels at the reference width"), ("g", "exponent of the power-law part (<1 boosts small depth differences)"),
                        ("a, k", "blend (0 = power only, 1 = log only) and steepness of the logarithmic part"), ("p_rel", "left-eye minus right-eye shift; positive = pops out")],
    "gaussian": [("k", "kernel size in pixels"), ("sigma", "Gaussian width OpenCV derives from k when sigma = 0"), ("sigma_s, sigma_c", "bilateral spatial and intensity (range) widths"),
                 ("w_s, w_r", "spatial and range weights: nearby, similar-depth pixels count more")],
    "splat": [("o", "distance in pixels between the splat centre and a destination pixel"), ("g(o)", "Gaussian tap weight"), ("w(d)", "depth weight: nearer pixels win occlusions"),
              ("tau", "hole threshold: a pixel receiving less total coverage is treated as a hole and inpainted")],
    "depth_hist": [("d_f", "depth after the filters"), ("gamma", "depth gamma (contrast)"), ("H(b)", "number of pixels in histogram bin b")],
    "disp_hist": [("s", "per-eye shift from the disparity mapping"), ("z", "zoom caused by cropping the borders after warping"), ("D_eff", "D scaled to this frame's width")],
    "foreground": [("P", "depth value of the chosen percentile (what counts as foreground)"), ("m", "foreground mask 0-1"), ("G*m", "mask blurred to avoid halos"), ("B", "foreground boost factor")],
    "temporal": [("x_t", "depth signal entering the EMA at frame t"), ("y_t", "smoothed depth leaving the EMA"), ("alpha", "weight of the previous frame (higher = smoother, slower)")],
}
GLOSSARY["exponent"] = GLOSSARY["convergence"] = GLOSSARY["depth_disparity"]

EXPLAIN = {
    "depth_disparity": "Shows how each depth value is turned into pixel parallax by the real mapping function. Right of the convergence point depth pops out (positive), left of it recedes (negative).",
    "exponent": "The same mapping drawn for several exponents g with everything else fixed. The highlighted curve is the one in use; exponents below 1 steepen the curve near convergence.",
    "convergence": "The same mapping for several convergence values c. Moving c slides the zero-parallax point and changes how much of the scene pops out versus recedes.",
    "gaussian": "The actual 1-D kernels the depth smoothing applies (and their combined width), the bilateral spatial/range weights, and the splat taps. Large sigma_c means the bilateral filter barely distinguishes depth edges.",
    "splat": "How a source pixel's colour is spread over destination pixels (kernel profile), how depth decides who wins when pixels overlap, a worked contribution example, and when a gap becomes a hole.",
    "depth_hist": "Histogram of the depth maps of the processed frame at three stages. Real pixel counts; changes whenever a depth-processing parameter changes.",
    "disp_hist": "Histogram of the actual relative parallax of every pixel of the processed frame, in pixels. Shows how much of the disparity budget is really used.",
    "foreground": "Depth before/after the foreground boost on the processed frame and the transfer function that produced the change, with the percentile measured on this frame.",
    "temporal": "The temporal EMA applied to the depth signal. With a video loaded this uses the real depth of consecutive frames; otherwise a synthetic step is used and labelled as such.",
}


def data_source_md(gid, kind, ctx) -> str:
    return {"analytical": "**Data source:** analytical - the formula evaluated with the current configuration (no image data).",
            "frame": "**Data source:** processed frame" + (f" ({ctx.frame_label})" if ctx and ctx.frame_label else "") + " - real pipeline output.",
            "video": "**Data source:** real consecutive video frames through the real refiner.",
            "synthetic": "**Analytical Demonstration - Synthetic Signal.** No video is loaded; this is *not* experimental data.",
            "none": "**Data source:** none yet - load an image or video."}[kind]


def equation_parts(gid: str, cfg: SmartDepthConfig, ctx=None, kind: Optional[str] = None):
    """(short, detail) markdown. short = data source + CURRENT equation (always visible); detail = general equation,
    change history, parameter values, glossary and explanation."""
    from ..research.graphs import params_line
    has_frame = ctx is not None and ctx.result is not None
    has_video = ctx is not None and ctx.signals is not None
    kind = kind or R.data_kind(gid, has_frame, has_video)
    cur, extra = _current(gid, cfg, ctx)
    short = [data_source_md(gid, kind, ctx), "", "**Current equation**", "", f"$${{\\small\\begin{{gathered}}{cur}\\end{{gathered}}}}$$"]
    if extra:
        short += ["", extra]
    det = ["**General equation**", "", f"$$ {GENERAL[gid]} $$"]
    if ctx is not None and ctx.prev_cfg is not None:
        deps = R.graph_deps(gid, kind)
        ch = [(p, ctx.prev_cfg.get(p), cfg.get(p)) for p in sorted(deps) if ctx.prev_cfg.get(p) != cfg.get(p)]
        if ch:
            pc, _ = _current(gid, ctx.prev_cfg, None)
            det += ["", "**Equation changed:** " + ", ".join(f"`{p.split('.')[-1]}` {a} -> {b}" for p, a, b in ch), "",
                    f"Previous: $${{\\small\\begin{{gathered}}{pc}\\end{{gathered}}}}$$"]
    det += ["", "**Current parameter values**", "", "```", params_line(gid, cfg, kind), "```", "", "**What the symbols mean**", ""]
    det += [f"- `{sym}` - {meaning}" for sym, meaning in GLOSSARY[gid]]
    det += ["", f"**What the graph shows.** {EXPLAIN[gid]}"]
    return "\n".join(short), "\n".join(det)


def equation_block(gid: str, cfg: SmartDepthConfig, ctx=None, kind: Optional[str] = None) -> str:
    short, det = equation_parts(gid, cfg, ctx, kind)
    return short + "\n\n" + det


def all_equations_md(cfg: SmartDepthConfig) -> str:
    return f"**Config fingerprint `{cfg.fingerprint()}`**\n\n" + "\n\n---\n\n".join(
        f"### {R.TITLES[g]}\n\n" + equation_block(g, cfg) for g in R.GRAPH_IDS)

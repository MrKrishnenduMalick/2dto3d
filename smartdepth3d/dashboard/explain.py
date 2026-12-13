"""
Mathematics Exploration Mode text. Static sentences explain WHY a parameter behaves as it does (textbook reasoning);
every number in the output is MEASURED by running the pipeline before and after the change.
"""
from typing import Dict, List, Optional

import numpy as np

# path -> meaning, then (increase, decrease) variants of: math effect, image effect, downside
PARAM_DOCS: Dict[str, Dict] = {
    "disparity.max_disparity": dict(
        meaning="D: maximum parallax between the two eyes (pixels at the reference width). Scales the whole depth->disparity curve.",
        math=("The curve expands vertically: every parallax value is multiplied by the same factor.", "The curve flattens: every parallax value shrinks proportionally."),
        image=("Stereo separation increases; near objects pop out more.", "Stereo separation decreases; the scene looks flatter."),
        down=("More disocclusion (holes to inpaint) and possible viewing discomfort.", "Weaker 3D effect.")),
    "disparity.convergence": dict(
        meaning="c: the depth value placed exactly on the screen plane (zero parallax).",
        math=("The zero crossing moves right: more of the depth range gets negative (receding) parallax.", "The zero crossing moves left: more of the depth range gets positive (pop-out) parallax."),
        image=("The scene shifts behind the screen; fewer objects pop out.", "The scene shifts toward the viewer; more objects pop out."),
        down=("Foreground may lose its pop-out.", "Objects at the screen edge may leave the window (edge violations) and strain the eyes.")),
    "disparity.exponent": dict(
        meaning="g: exponent of the power-law part of F(x). Below 1 it exaggerates small depth differences near convergence.",
        math=("The curve becomes more linear/convex: less boost near the convergence point.", "The curve gets steeper near the convergence point and flatter far from it."),
        image=("Depth looks more evenly distributed.", "Subtle depth differences near the focal plane are emphasised."),
        down=("Less separation between close layers.", "Disparity changes abruptly around convergence, which can look unnatural or layered.")),
    "disparity.log_weight": dict(
        meaning="a: blend between the power curve (0) and the logarithmic curve (1).",
        math=("The curve follows the logarithm more: faster rise near convergence, saturation far away.", "The curve follows the power law more."),
        image=("Foreground detail pops, far background is compressed.", "Depth is spread more uniformly."),
        down=("Compressed background depth.", "Less foreground emphasis.")),
    "disparity.log_k": dict(
        meaning="k: steepness of the logarithmic part (only matters when a > 0).",
        math=("The log term saturates sooner (steeper start).", "The log term approaches a straight line."),
        image=("Stronger pop-out of the nearest layers.", "Gentler, more linear depth."),
        down=("Layers can look flattened into the far plane.", "Less foreground emphasis.")),
    "disparity.reference_width": dict(
        meaning="w_ref: frame width at which D is defined. Effective D = D * frame_width / w_ref (0 disables scaling).",
        math=("D_eff shrinks for the same frame width: the curve contracts.", "D_eff grows for the same frame width: the curve expands."),
        image=("Stereo separation decreases for this frame.", "Stereo separation increases for this frame."),
        down=("Weaker effect.", "Stronger effect, same risks as raising D.")),
    "disparity.smooth_kernel": dict(
        meaning="Gaussian blur applied to the disparity map before warping.",
        math=("The disparity map is spatially smoothed more; the histogram's tails shrink.", "Sharper disparity transitions; histogram tails grow."),
        image=("Fewer jagged edges and holes, softer object boundaries.", "Crisper boundaries but more tearing."),
        down=("Depth edges bleed into backgrounds (halos).", "More visible stair-stepping and holes.")),
    "refine.depth_gamma": dict(
        meaning="gamma: power applied to the normalised depth, d^gamma.",
        math=("Depth values are pushed toward 0: the depth histogram shifts toward far.", "Depth values are pushed toward 1: the histogram shifts toward near."),
        image=("The scene looks deeper/farther overall; foreground separates more.", "More of the scene moves toward the viewer."),
        down=("Mid-range detail is compressed.", "Background pops forward and loses depth separation.")),
    "refine.foreground_boost": dict(
        meaning="B: multiplier that raises the depth of the foreground region (above the chosen percentile).",
        math=("The transfer curve rises above the identity line for d above the percentile.", "The boost vanishes (B = 1 is the identity)."),
        image=("Foreground subjects stand out more from the background.", "Foreground and background separate less."),
        down=("Possible halo/shear at the foreground boundary.", "Subject looks less separated.")),
    "refine.foreground_percentile": dict(
        meaning="P: depth percentile above which pixels count as foreground.",
        math=("The boost starts at a higher depth: the mask covers fewer pixels.", "The boost starts at a lower depth: the mask covers more pixels."),
        image=("Only the nearest objects are enhanced.", "More of the scene is enhanced."),
        down=("Mid-depth objects get no boost.", "Less selective enhancement.")),
    "refine.temporal_alpha": dict(
        meaning="alpha: weight of the previous frame in the temporal EMA.",
        math=("The EMA has a longer half-life: slower, smoother response.", "The EMA responds faster: shorter half-life."),
        image=("Depth flicker decreases (video).", "Depth follows the current frame more closely (video)."),
        down=("Depth lags behind fast motion (ghosting).", "More flicker.")),
    "refine.bilateral_sigma_color": dict(
        meaning="sigma_c: depth-difference width of the bilateral range weight.",
        math=("The range weight flattens: the filter averages across larger depth differences.", "The range weight narrows: the filter preserves depth edges."),
        image=("Smoother depth with softer edges.", "Sharper depth edges."),
        down=("Depth edges blur into neighbours.", "Noise is smoothed less.")),
    "refine.bilateral_sigma_space": dict(
        meaning="sigma_s: spatial width of the bilateral filter.",
        math=("The spatial weight decays slower: farther pixels contribute.", "The spatial weight decays faster: only close pixels contribute."),
        image=("Smoother depth.", "Less smoothing."),
        down=("Loss of fine depth detail.", "More noise.")),
    "refine.bilateral_d": dict(
        meaning="d: bilateral window diameter (radius d/2).",
        math=("The spatial weight is evaluated over a wider window.", "The window shrinks."),
        image=("Smoother depth.", "Less smoothing."),
        down=("Slower, more blur.", "More noise.")),
    "refine.sharpen_amount": dict(
        meaning="Unsharp-mask strength applied to the depth map (edge-preserving mode).",
        math=("Depth edges are amplified: d + amount*(d - blur(d)).", "Less edge amplification."),
        image=("Crisper object boundaries in depth.", "Softer boundaries."),
        down=("Ringing and noise amplification.", "Blurry depth edges.")),
    "stereo.splat_sigma": dict(
        meaning="sigma: width of the Gaussian splat taps.",
        math=("The kernel profile widens; the tap weights flatten.", "The kernel narrows toward a single-pixel splat."),
        image=("Smoother view synthesis with fewer small holes.", "Sharper but more holes."),
        down=("Slight blur of textures.", "More holes and aliasing.")),
    "stereo.splat_radius": dict(
        meaning="r: number of taps on each side (2r+1 taps).",
        math=("More taps are used; coverage extends farther.", "Fewer taps; coverage shrinks."),
        image=("Smaller holes are filled by splatting.", "More holes are left for inpainting."),
        down=("More blur/slower.", "More inpainting artifacts.")),
    "stereo.splat_depth_sharpness": dict(
        meaning="beta in w(d) = exp(beta (d - 1)): how strongly nearer pixels win overlaps.",
        math=("The depth weight curve gets steeper (log scale): near pixels dominate more.", "The depth weight flattens toward legacy blending."),
        image=("Foreground occludes background cleanly.", "Background colours can bleed through foreground edges."),
        down=("Hard occlusion edges may look aliased.", "Ghosting at edges.")),
    "stereo.hole_threshold": dict(
        meaning="tau: coverage below which a pixel is treated as a hole.",
        math=("The threshold line rises: more pixels count as holes.", "The threshold line falls: fewer pixels count as holes."),
        image=("More area is inpainted.", "Under-covered pixels keep splatted colour."),
        down=("Inpainting replaces valid data.", "Dark or smeared gaps may remain.")),
    "stereo.edge_crop_ratio": dict(
        meaning="rho: fraction of D cropped from each border, then rescaled.",
        math=("The zoom factor z grows, so measured parallax grows slightly.", "z shrinks toward 1."),
        image=("Border artifacts are removed but the frame zooms in.", "More of the original frame is kept."),
        down=("Loss of image borders.", "Border holes may be visible.")),
    "anaglyph.brightness_boost": dict(
        meaning="beta: final brightness multiplier of the anaglyph (matrix output is multiplied by beta).",
        math=("Output = clip(M_L C_L + M_R C_R) * beta scales up.", "Output scales down."),
        image=("Brighter anaglyph.", "Darker anaglyph."),
        down=("Clipping in highlights.", "Dim image through coloured glasses.")),
    "anaglyph.saturation_boost": dict(
        meaning="Saturation multiplier applied to both eye images before the matrices.",
        math=("C_L and C_R become more saturated before M_L C_L + M_R C_R.", "C_L and C_R move toward grey."),
        image=("More vivid colours.", "More muted colours."),
        down=("Stronger retinal rivalry / ghosting.", "Washed-out colours.")),
    "refine.gaussian_kernels": dict(
        meaning="Sizes of the Gaussian cascade applied to the depth map; sigma_tot = sqrt(sum sigma_i^2).",
        math=("The combined kernel widens (larger sigma_tot).", "The combined kernel narrows."),
        image=("Smoother, more CGI-like depth.", "More depth detail."),
        down=("Blurry depth edges, halos.", "Noisy or wavy depth contours.")),
}


def _pct(a, b):
    return f"{100 * (b - a) / a:+.0f}%" if abs(a) > 1e-9 else "n/a"


def measured_summary(old, new) -> List[str]:
    """Numbers measured on the two real StageResults."""
    from ..research.metrics import stage_metrics
    a, b = stage_metrics(old), stage_metrics(new)
    diff = float(np.abs(old.anaglyph.astype(np.float32) - new.anaglyph.astype(np.float32)).mean())
    out = [f"relative parallax range **{a['rel_parallax_range_px']:.1f} -> {b['rel_parallax_range_px']:.1f} px** ({_pct(a['rel_parallax_range_px'], b['rel_parallax_range_px'])})",
           f"comfort ratio {a['comfort_ratio_vs_w30']} -> **{b['comfort_ratio_vs_w30']}** (1.0 = width/30 rule of thumb)",
           f"holes (L+R)/2 {100 * (a['hole_fraction_left'] + a['hole_fraction_right']) / 2:.2f}% -> **{100 * (b['hole_fraction_left'] + b['hole_fraction_right']) / 2:.2f}%**",
           f"depth smoothness {a['depth_smoothness_final']} -> {b['depth_smoothness_final']}",
           f"mean |anaglyph difference| = **{diff:.2f}** / 255"]
    return out


def explain_change(changes, old_res, new_res, doc_override: Optional[Dict] = None) -> str:
    """changes: list of (path, old, new). Educational markdown: parameter, from, to, math effect, image effect, downside."""
    if not changes:
        return "_No parameter has changed yet._"
    blocks = []
    for path, a, b in changes[:3]:
        doc = PARAM_DOCS.get(path)
        up = None
        try:
            if isinstance(a, (list, tuple)):
                up = float(np.sqrt(sum(((0.3 * ((k - 1) * 0.5 - 1) + 0.8) ** 2) for k in b)) if b else 0) > \
                     float(np.sqrt(sum(((0.3 * ((k - 1) * 0.5 - 1) + 0.8) ** 2) for k in a)) if a else 0)
            elif isinstance(b, bool) or isinstance(a, bool):
                up = bool(b)
            else:
                up = b > a
        except Exception:
            up = None
        i = 0 if up else 1
        lines = [f"**Parameter:** `{path}`" + (f" - {doc['meaning']}" if doc else ""), "",
                 f"**Changed from:** {a}    **Changed to:** {b}", ""]
        if doc and up is not None:
            lines += [f"**Mathematical effect:** {doc['math'][i]}", "", f"**Image effect:** {doc['image'][i]}", "",
                      f"**Potential downside:** {doc['down'][i]}", ""]
        elif doc is None:
            lines += ["_No curated explanation for this parameter; see the measured effect below._", ""]
        blocks.append("\n".join(lines))
    meas = ["**Measured on this frame (real pipeline, before -> after):**", ""] + [f"- {m}" for m in measured_summary(old_res, new_res)]
    from ..research.metrics import stage_metrics
    m = stage_metrics(new_res)
    flags = []
    if m["comfort_ratio_vs_w30"] > 1.0:
        flags.append(f"parallax now exceeds the width/30 comfort rule of thumb ({m['comfort_ratio_vs_w30']}x)")
    if (m["hole_fraction_left"] + m["hole_fraction_right"]) / 2 > 0.02:
        flags.append("more than 2% of pixels are holes that must be inpainted")
    if flags:
        meas += ["", "**Measured warning:** " + "; ".join(flags) + "."]
    return "\n\n---\n\n".join(blocks) + "\n\n" + "\n".join(meas)

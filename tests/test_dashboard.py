"""Live Mathematical Graph Dashboard: dependency map verified EMPIRICALLY, graph data == engine data, matrices == code."""
import copy
import itertools

import cv2
import numpy as np
import pytest

from smartdepth3d.app_state import AppState
from smartdepth3d.config import CHOICES, PARAM_SPECS, SmartDepthConfig
from smartdepth3d.core.anaglyph import DUBOIS_L, DUBOIS_R, AnaglyphCreator
from smartdepth3d.core.depth_estimator import DepthEstimator
from smartdepth3d.core.disparity import disparity_map, transfer_curve
from smartdepth3d.core.pipeline import SmartDepthPipeline
from smartdepth3d.core.refiner import DepthRefiner, ema_update
from smartdepth3d.core.stereo import _gauss_taps, soft_splat, splat_depth_weight
from smartdepth3d.dashboard import equations, explain, matrices
from smartdepth3d.dashboard import reactive as R
from smartdepth3d.dashboard.state import DashboardState
from smartdepth3d.research import graphs
from smartdepth3d.research.graphs import GraphContext

SKIP = {"depth.model", "depth.half_precision"}


# ----------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def frames():
    rng = np.random.RandomState(7)
    f = cv2.GaussianBlur((rng.rand(180, 320, 3) * 255).astype(np.float32), (0, 0), 2.5)
    f = np.clip((f - f.min()) / (f.max() - f.min()) * 255, 0, 255).astype(np.uint8)
    cv2.circle(f, (120, 90), 40, (30, 60, 220), -1)
    g = np.roll(f, 7, axis=1)
    est = DepthEstimator("pseudo")
    return [f, g], [est.estimate(f), est.estimate(g)]


def base_cfg():
    c = SmartDepthConfig()
    c.refine.guided, c.refine.sharpen_amount, c.disparity.log_weight = True, 0.8, 0.4      # every feature active
    c.refine.gaussian_kernels = [31, 15]
    return c


def perturb(cfg, path):
    c = cfg.clone()
    v = cfg.get(path)
    if path == "refine.gaussian_kernels":
        c.set(path, [41, 21])
    elif path == "stereo.hole_threshold":
        c.set(path, 0.2)                      # coverage is discrete (0, g(2)=.14, g(1)=.23 ...): small changes do nothing
    elif isinstance(v, bool):
        c.set(path, not v)
    elif isinstance(v, str):
        c.set(path, [x for x in CHOICES[path] if x != v][0])
    else:
        sp = PARAM_SPECS.get(path)
        nv = v * 1.6 if v else 0.3
        if sp:
            nv = min(max(nv, sp["min"]), sp["max"])
            if abs(nv - v) < 1e-9:
                nv = max(sp["min"], v * 0.5)
        c.set(path, int(round(nv)) if isinstance(v, int) else float(nv))
    c.validate()
    assert c.get(path) != cfg.get(path), path
    return c


def run2(cfg, frames_, raws):
    """two consecutive frames through ONE pipeline (so temporal params act); returns the 2nd StageResult"""
    p = SmartDepthPipeline(cfg, None)
    p.run(frames_[0], raw_depth=raws[0])
    return p.run(frames_[1], raw_depth=raws[1])


def fresh(cfg, frames_, raws):
    return SmartDepthPipeline(cfg, None).run(frames_[0], raw_depth=raws[0])


def render(gid, cfg, frames_, raws, kind):
    ctx = GraphContext(annotate=False)
    res = None
    if kind == "frame":
        res = fresh(cfg, frames_, raws)
        ctx = GraphContext(annotate=False, result=res, frame_width=res.depth_final.shape[1])
    elif kind == "video":
        ctx = GraphContext(annotate=False, signals=graphs.temporal_signals(cfg, raws))
    elif kind == "analytical":
        ctx = GraphContext(annotate=False, frame_width=frames_[0].shape[1])
    fig = graphs.make_graph(gid, cfg, res, None, ctx)
    return graphs.fig_to_array(fig, dpi=45)


CTX_KINDS = {gid: [k for k in R.DEPS[gid]] for gid in R.GRAPH_IDS}


# -------------------------------------------------------------------- 1. the dependency map is TRUE
def test_dependency_map_is_empirically_correct(frames):
    fr, raws = frames
    cfg0 = base_cfg()
    paths = [p for p in R.ALL_PATHS if p not in SKIP]
    base = {(g, k): render(g, cfg0, fr, raws, k) for g in R.GRAPH_IDS for k in CTX_KINDS[g]}
    errors = []
    for path in paths:
        cfg1 = perturb(cfg0, path)
        for (g, k), b in base.items():
            changed = not np.array_equal(b, render(g, cfg1, fr, raws, k))
            declared = path in R.graph_deps(g, k)
            if changed and not declared:
                errors.append(f"MISSED UPDATE: {g}[{k}] changes with {path} but is not declared")
            if declared and not changed:
                errors.append(f"OVER-DECLARED: {g}[{k}] declares {path} but nothing changed")
    assert not errors, "\n".join(errors)


def test_image_flag_is_empirically_correct(frames):
    fr, raws = frames
    cfg0 = base_cfg()
    ref = run2(cfg0, fr, raws).anaglyph
    errors = []
    for path in [p for p in R.ALL_PATHS if p not in SKIP and p not in HOLE_PARAMS]:
        changed = not np.array_equal(ref, run2(perturb(cfg0, path), fr, raws).anaglyph)
        if changed != R.affects_image(path):
            errors.append(f"{path}: image changed={changed} but declared {R.affects_image(path)}")
    assert not errors, "\n".join(errors)


HOLE_PARAMS = ["stereo.hole_threshold", "stereo.fill_holes", "stereo.inpaint_method", "stereo.inpaint_radius"]


def test_hole_parameters_change_the_image_when_disocclusions_exist():
    """needs a scene that really has holes: sharp depth step, big parallax, no depth filtering"""
    f = cv2.GaussianBlur((np.random.RandomState(5).rand(180, 320, 3) * 255).astype(np.float32), (0, 0), 2).astype(np.uint8)
    d = np.zeros((180, 320), np.float32)
    cv2.circle(d, (160, 90), 50, 1.0, -1)
    cfg0 = SmartDepthConfig()
    cfg0.refine.enabled, cfg0.refine.foreground_boost, cfg0.refine.temporal_enabled = False, 1.0, False
    cfg0.disparity.max_disparity, cfg0.disparity.smooth_kernel, cfg0.stereo.edge_crop_ratio = 80, 0, 0.0
    ref = SmartDepthPipeline(cfg0, None).run(f, raw_depth=d)
    assert ref.hole_fraction["left"] > 0.01
    for path in HOLE_PARAMS:
        out = SmartDepthPipeline(perturb(cfg0, path), None).run(f, raw_depth=d)
        assert not np.array_equal(ref.anaglyph, out.anaglyph), path


def test_non_pipeline_sections_do_not_change_output(frames):
    fr, raws = frames
    a = fresh(base_cfg(), fr, raws).anaglyph
    c = base_cfg()
    c.video.max_dimension, c.video.transition_frames, c.output.output_dir = 320, 3, "elsewhere"
    assert np.array_equal(a, fresh(c, fr, raws).anaglyph)
    assert not R.affects_image("video.max_dimension") and not R.affects_image("output.output_dir")


def test_equation_text_changes_exactly_with_declared_params(frames):
    fr, raws = frames
    cfg0 = base_cfg()
    res = fresh(cfg0, fr, raws)
    for gid in R.GRAPH_IDS:
        for kind in CTX_KINDS[gid]:
            ctx = GraphContext(result=res if kind == "frame" else None, frame_width=320,
                               signals={} if kind == "video" else None)
            base_txt = equations.equation_block(gid, cfg0, ctx, kind)
            for path in [p for p in R.ALL_PATHS if p not in SKIP]:
                txt = equations.equation_block(gid, perturb(cfg0, path), ctx, kind)
                declared = path in R.graph_deps(gid, kind)
                assert (txt != base_txt) == declared or (txt != base_txt and declared), (gid, kind, path)
                if not declared:
                    assert txt == base_txt, (gid, kind, path)


# ------------------------------------------------------------------ 2. graph data == engine data
def test_g1_curve_is_the_pipeline_disparity():
    cfg = base_cfg()
    cfg.disparity.smooth_kernel = 0
    ramp = np.tile(np.linspace(0, 1, 501, dtype=np.float32), (3, 1))
    s = disparity_map(ramp, cfg.disparity)[1]
    fig = graphs.depth_vs_disparity(cfg, GraphContext(frame_width=501, annotate=False))
    assert np.allclose(fig._sd["current"], 2 * s, atol=1e-5)
    f2 = graphs.exponent_comparison(cfg, GraphContext(frame_width=501, annotate=False))
    f3 = graphs.convergence_comparison(cfg, GraphContext(frame_width=501, annotate=False))
    assert np.allclose(f2._sd["curves"][cfg.disparity.exponent], 2 * s, atol=1e-5)
    assert np.allclose(f3._sd["curves"][cfg.disparity.convergence], 2 * s, atol=1e-5)


def test_g1_reacts_to_reference_width_and_shows_previous():
    cfg = SmartDepthConfig()
    a = graphs.depth_vs_disparity(cfg, GraphContext(frame_width=640))._sd["current"]
    cfg2 = cfg.with_overrides({"disparity.reference_width": 640})
    b = graphs.depth_vs_disparity(cfg2, GraphContext(frame_width=640))._sd["current"]
    assert np.allclose(b, 2 * a, atol=1e-4)                               # D_eff doubles when reference width halves
    fig = graphs.depth_vs_disparity(cfg2, GraphContext(frame_width=640, prev_cfg=cfg))
    assert any("previous" in (l.get_label() or "") for l in fig.axes[0].lines)


def test_g1_mapping_mode_label():
    d = SmartDepthConfig().disparity
    assert "power" in graphs.mapping_mode(d)
    d.log_weight = 1
    assert "logarithmic" in graphs.mapping_mode(d)
    d.log_weight = 0.4
    assert "blend" in graphs.mapping_mode(d)


def test_g4_kernels_are_what_cv2_applies():
    cfg = SmartDepthConfig()
    cfg.refine.gaussian_kernels = [31, 15]
    sd = graphs.gaussian_kernels(cfg, GraphContext(annotate=False))._sd
    for k, prof in sd["kernels"].items():
        img = np.zeros((3 * k, 3 * k), np.float32)                         # big enough that borders do not matter
        img[3 * k // 2, 3 * k // 2] = 1.0
        row = cv2.GaussianBlur(img, (k, k), 0)[3 * k // 2, 3 * k // 2 - k // 2: 3 * k // 2 + k // 2 + 1]   # the exact call the refiner makes
        assert np.allclose(row / prof[k // 2], prof, atol=1e-5)
        assert sd["kernel_sigma"][k] == pytest.approx(0.3 * ((k - 1) * 0.5 - 1) + 0.8)
    ana = np.sqrt(sum(v ** 2 for v in sd["kernel_sigma"].values()))
    assert sd["cascade_sigma"] == pytest.approx(ana, rel=0.03)


def test_g4_bilateral_weights_reproduce_cv2_bilateral():
    rng = np.random.RandomState(0)
    img = cv2.GaussianBlur((rng.rand(40, 40) * 255).astype(np.float32), (0, 0), 1.2).astype(np.uint8)
    d, sc, ss = 5, 30.0, 2.0
    ref = cv2.bilateralFilter(img, d, sc, ss)
    cfg = SmartDepthConfig()
    cfg.refine.bilateral_d, cfg.refine.bilateral_sigma_color, cfg.refine.bilateral_sigma_space = d, sc, ss
    sd = graphs.gaussian_kernels(cfg, GraphContext(annotate=False))._sd
    rr, ws = sd["bil_space"]
    di, wr = sd["bil_range"]
    out = np.zeros_like(img, dtype=float)
    R_ = d // 2
    for y in range(R_, 40 - R_):
        for x in range(R_, 40 - R_):
            num = den = 0.0
            for dy, dx in itertools.product(range(-R_, R_ + 1), repeat=2):
                r = np.hypot(dy, dx)
                if r > R_:                                            # OpenCV's bilateral window is a CIRCLE of radius d/2
                    continue
                w = np.exp(-r ** 2 / (2 * ss ** 2)) * wr[abs(int(img[y + dy, x + dx]) - int(img[y, x]))]
                num += w * img[y + dy, x + dx]
                den += w
            out[y, x] = num / den
    inner = (slice(R_, 40 - R_),) * 2
    assert np.abs(out[inner] - ref[inner]).max() <= 1.5
    assert np.allclose(ws, np.exp(-rr ** 2 / (2 * ss ** 2)))


def test_g5_taps_weights_and_holes_match_the_splat_code():
    cfg = SmartDepthConfig()
    cfg.stereo.splat_sigma, cfg.stereo.splat_radius, cfg.stereo.hole_threshold = 1.4, 3, 0.08
    sd = graphs.splat_weights(cfg, GraphContext(annotate=False))._sd
    o, g = _gauss_taps(1.4, 3)
    assert np.allclose(sd["taps"][1], g)
    assert np.allclose(sd["w_z"], splat_depth_weight(graphs.X, cfg.stereo))
    # one single source pixel lands at x0; everything else is thrown out of frame -> coverage == taps
    h, w = 3, 40
    frame = np.full((h, w, 3), 200, np.uint8)
    depth = np.full((h, w), 0.5, np.float32)
    shift = np.full((h, w), 1000.0, np.float32)
    shift[1, 20] = 0.0
    _, cov, holes = soft_splat(frame, depth, shift, cfg.stereo)
    row = cov[1, 20 - 3:20 + 4]
    assert np.allclose(row, g, atol=1e-6)
    for off, gv in zip(o, g):
        assert holes[1, 20 + off] == (gv < cfg.stereo.hole_threshold)
    assert holes[1, 20 + 4] and holes[1, 20 - 4]                           # beyond the radius: no coverage
    # contribution example uses the same weights
    zw, lg = sd["contrib"]["z-weighted"], sd["contrib"]["legacy"]
    assert zw[0] > lg[0] and abs(sum(zw) - 100) < 1e-6


def test_g6_g7_g8_use_real_processed_data(frames):
    fr, raws = frames
    cfg = base_cfg()
    res = fresh(cfg, fr, raws)
    ctx = GraphContext(result=res, annotate=False)
    h6 = graphs.depth_histogram(res, cfg, ctx)._sd["hist"]
    for key, arr in (("raw", res.depth_raw), ("normalized", res.depth_normalized), ("final", res.depth_final)):
        assert np.array_equal(h6[key], np.histogram(arr.ravel(), bins=80, range=(0, 1))[0])
        assert h6[key].sum() == arr.size
    sd7 = graphs.disparity_histogram(res, cfg, ctx)._sd
    assert np.allclose(sd7["rel"], (2 * res.disparity * res.crop_zoom).ravel())
    sd8 = graphs.foreground_enhancement(cfg, res, ctx)._sd
    assert sd8["thr"] == pytest.approx(float(np.percentile(res.depth_normalized, cfg.refine.foreground_percentile)))
    # the graph's equation  d' = d + (G*m)(B-1) d  reproduces the engine's foreground stage
    r, d = cfg.refine, res.depth_normalized
    m = np.clip((d - sd8["thr"]) / (1 - sd8["thr"] + 1e-6), 0, 1).astype(np.float32)
    m = cv2.GaussianBlur(m, (r.foreground_mask_blur, r.foreground_mask_blur), 0)
    assert np.allclose(np.clip(d + m * (r.foreground_boost - 1) * d, 0, 1), res.depth_foreground, atol=1e-6)


def test_stale_frame_data_is_flagged(frames):
    fr, raws = frames
    cfg = base_cfg()
    res = fresh(cfg, fr, raws)
    fig = graphs.depth_histogram(res, cfg.with_overrides({"refine.depth_gamma": 2.0}), GraphContext(result=res))
    assert fig._sd["stale"] is True
    assert graphs.depth_histogram(res, cfg, GraphContext(result=res))._sd["stale"] is False


def test_graphs_needing_data_refuse(frames):
    for fn in (graphs.depth_histogram, graphs.disparity_histogram):
        with pytest.raises(ValueError):
            fn(None)
    with pytest.raises(ValueError):
        graphs.foreground_enhancement(SmartDepthConfig(), None)


def test_g9_real_signals_follow_the_ema_recurrence(frames):
    fr, raws = frames
    cfg = base_cfg()
    cfg.refine.foreground_boost, cfg.refine.depth_gamma, cfg.refine.temporal_alpha = 1.0, 1.0, 0.7   # nothing >1 -> no clipping
    raws8 = [np.clip(raws[i % 2] + 0.05 * i, 0, 1) for i in range(8)]
    sig = graphs.temporal_signals(cfg, raws8)
    a = cfg.refine.temporal_alpha
    y = [sig["x"][0]]
    for t in range(1, 8):
        y.append(float(ema_update(y[-1], sig["x"][t], a)))
    assert np.allclose(sig["y"], y, atol=1e-6)
    fig = graphs.temporal_stabilization(cfg, None, GraphContext(signals=sig, annotate=False))
    assert fig._sd["kind"] == "video" and np.allclose(fig._sd["y"], sig["y"])


def test_g9_matches_full_pipeline_sequence(frames):
    fr, raws = frames
    cfg = base_cfg()
    seq = []
    p = SmartDepthPipeline(cfg, None)
    for f, d in [(fr[0], raws[0]), (fr[1], raws[1]), (fr[0], raws[0])]:
        seq.append(p.run(f, raw_depth=d))
    a = graphs.signals_from_sequence(seq)
    b = graphs.temporal_signals(cfg, [raws[0], raws[1], raws[0]])
    assert np.allclose(a["y"], b["y"], atol=1e-6)


def test_g9_synthetic_is_labelled_and_responds_to_alpha():
    cfg = SmartDepthConfig()
    fig = graphs.temporal_stabilization(cfg, None, GraphContext(annotate=True))
    assert fig._sd["kind"] == "synthetic"
    assert any("SYNTHETIC" in t.get_text() for t in fig.texts)
    cfg2 = cfg.with_overrides({"refine.temporal_alpha": 0.5})
    y1, y2 = fig._sd["y"], graphs.temporal_stabilization(cfg2, None, GraphContext())._sd["y"]
    assert not np.allclose(y1, y2)
    off = graphs.temporal_stabilization(cfg.with_overrides({"refine.temporal_enabled": False}), None, GraphContext())._sd
    assert np.allclose(off["y"], off["x"])


def test_every_figure_has_title_axes_badge_and_params(frames):
    fr, raws = frames
    cfg = base_cfg()
    res = fresh(cfg, fr, raws)
    for gid in R.GRAPH_IDS:
        kind = "frame" if "frame" in R.DEPS[gid] else ("synthetic" if gid == "temporal" else "analytical")
        fig = graphs.make_graph(gid, cfg, res if kind == "frame" else None, None, GraphContext(result=res if kind == "frame" else None))
        axes = [a for a in fig.axes if a.axison]
        assert all(a.get_title() for a in axes), gid
        assert all((a.get_xlabel() or a.images) and (a.get_ylabel() or a.images) or a.images for a in axes), gid
        txt = " ".join(t.get_text() for t in fig.texts)
        assert any(w in txt for w in ("ANALYTICAL", "PROCESSED", "VIDEO", "SYNTHETIC")), gid
        assert graphs.params_line(gid, cfg, kind).split()[0] in txt, gid
        assert len(graphs.GRAPHS) == 9


# ----------------------------------------------------------------------------------- 3. matrices
@pytest.mark.parametrize("method", ["dubois", "optimized", "gray", "color", "true"])
@pytest.mark.parametrize("sat,bright", [(1.0, 1.05), (1.4, 1.2)])
def test_matrix_calculation_equals_actual_pixels(method, sat, bright):
    rng = np.random.RandomState(3)
    L = (rng.rand(24, 24, 3) * 255).astype(np.uint8)
    Rr = (rng.rand(24, 24, 3) * 255).astype(np.uint8)
    cfg = SmartDepthConfig()
    cfg.anaglyph.method, cfg.anaglyph.saturation_boost, cfg.anaglyph.brightness_boost = method, sat, bright
    actual = AnaglyphCreator(cfg.anaglyph).create(L, Rr)
    errs = [matrices.pixel_calc(cfg, L, Rr, actual, x, y)["max_err_255"] for x, y in rng.randint(0, 24, (25, 2))]
    assert max(errs) <= 2.5, (method, max(errs))


def test_dubois_matrices_are_the_code_constants_and_marked_fixed():
    ML, MR, exact = matrices.effective_matrices("dubois")
    assert exact and np.array_equal(ML, DUBOIS_L) and np.array_equal(MR, DUBOIS_R)
    cfg = SmartDepthConfig()
    z = np.zeros((4, 4, 3), np.uint8)
    calc = matrices.pixel_calc(cfg, z, z, z, 1, 1)
    md = matrices.matrix_md(calc)
    for v in list(DUBOIS_L.ravel()) + list(DUBOIS_R.ravel()):
        assert f"{v:.4f}" in md
    assert "fixed constants" in md.lower() or "not parameters" in md.lower()
    assert matrices.fig_matrix(calc)._sd["exact"]


def test_probed_matrices_are_flagged():
    _, _, exact = matrices.effective_matrices("gray")
    assert not exact


# ------------------------------------------------------------------ 4. state manager / reactivity
@pytest.fixture()
def ds(two_scene_video, tmp_path):
    st = AppState(SmartDepthConfig(), 320)
    st.load_model("pseudo")
    st.load_media(two_scene_video)
    return DashboardState(st, clip_len=5)


def test_only_affected_graphs_are_redrawn_and_pipeline_runs_only_when_needed(ds):
    cfg = ds.st.cfg.clone()
    o = ds.update(cfg, 0)
    assert o["redraw"] == R.GRAPH_IDS
    runs = ds.stats["pipeline_runs"]
    o = ds.update(cfg.with_overrides({"anaglyph.brightness_boost": 1.3}), 0)
    assert o["redraw"] == [] and o["matrix"] and o["ran_pipeline"]
    cfg2 = cfg.with_overrides({"disparity.max_disparity": 48})
    o = ds.update(cfg2, 0)
    assert o["redraw"] == ["depth_disparity", "exponent", "convergence", "disp_hist"]
    o = ds.update(cfg2.with_overrides({"refine.temporal_alpha": 0.5}), 0)
    assert o["redraw"] == ["temporal"] and not o["changes"].image is False   # alpha is an image parameter for video
    o = ds.update(cfg2.with_overrides({"refine.temporal_alpha": 0.5}), 0)
    assert o["redraw"] == [] and not o["ran_pipeline"]                       # nothing changed -> nothing runs


def test_depth_network_is_never_rerun_by_parameter_changes(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    ds.st.estimator.estimate = lambda f: (_ for _ in ()).throw(AssertionError("depth network re-ran"))
    ds._clip_raw.clear()
    for ov in ({"disparity.max_disparity": 50}, {"refine.depth_gamma": 1.0}, {"stereo.splat_sigma": 2.5}, {"anaglyph.method": "gray"}):
        ds.update(cfg.with_overrides(ov), 0)
        for g in R.GRAPH_IDS[:8]:
            ds.render_graph(g, cfg.with_overrides(ov), 0)


def test_graph_cache_and_reuse(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    a = ds.render_graph("depth_disparity", cfg, 0)
    b = ds.render_graph("depth_disparity", cfg, 0)
    assert not a[3] and b[3] and np.array_equal(a[0], b[0])


def test_previous_and_pinned_comparison(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    b, a, cap = ds.compare("Anaglyph", "Previous change")
    assert b is None and "No previous" in cap                                # never fabricates a 'before'
    assert ds.compare("Anaglyph", "Pinned baseline")[0] is None
    ds.pin()
    ds.update(cfg.with_overrides({"disparity.max_disparity": 60}), 0)
    b, a, cap = ds.compare("Anaglyph", "Previous change")
    assert b is not None and not np.array_equal(b, a) and "max_disparity" in cap
    bp, ap, _ = ds.compare("Left eye", "Pinned baseline")
    assert bp is not None and not np.array_equal(bp, ap)
    nb, na, _ = ds.compare("Normal eye (original)", "Previous change")
    assert np.array_equal(nb, na)                                            # the original image does not change with D


def test_explanation_is_measured(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    ds.update(cfg.with_overrides({"disparity.max_disparity": 60}), 0)
    md = ds.explain()
    assert "Changed from" in md and "36" in md and "60" in md and "Mathematical effect" in md and "Potential downside" in md
    m0, m1 = (ds.prev_result, ds.cur_result)
    from smartdepth3d.research.metrics import stage_metrics
    assert f"{stage_metrics(m1)['rel_parallax_range_px']:.1f}" in md
    assert "comfort ratio" in md


def test_every_documented_param_has_all_explanations():
    for p, d in explain.PARAM_DOCS.items():
        assert p in R.ALL_PATHS, p
        assert all(len(d[k]) == 2 for k in ("math", "image", "down")) and d["meaning"]


def test_temporal_graph_uses_real_video_frames(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    assert ds.is_video and R.data_kind("temporal", True, True) == "video"
    arr, short, det, _ = ds.render_graph("temporal", cfg, 0)
    assert "real consecutive video frames" in short
    ds.use_video = False
    arr2, short2, _, _ = ds.render_graph("temporal", cfg, 0)
    assert "Synthetic Signal" in short2


def test_image_media_uses_synthetic_temporal_label(tmp_path):
    p = str(tmp_path / "i.png")
    cv2.imwrite(p, (np.random.RandomState(0).rand(120, 200, 3) * 255).astype(np.uint8))
    st = AppState(SmartDepthConfig(), 320)
    st.load_model("pseudo")
    st.load_media(p)
    d = DashboardState(st)
    d.update(st.cfg.clone(), 0)
    assert not d.is_video and "Synthetic Signal" in d.render_graph("temporal", st.cfg, 0)[1]


def test_responsiveness_budget(ds):
    import time
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    for g in R.GRAPH_IDS:
        ds.render_graph(g, cfg, 0)
    cfg2 = cfg.with_overrides({"disparity.max_disparity": 48})
    t = time.perf_counter()
    o = ds.update(cfg2, 0)
    for g in o["redraw"]:
        ds.render_graph(g, cfg2, 0)
    ds.matrix(cfg2, 50, 50)
    assert time.perf_counter() - t < 3.0                                     # 1 pipeline run + 4 graphs + matrix at 320 px, 1 CPU core
    assert len(o["redraw"]) == 4


def test_effects_table_consistent_with_declarations():
    tab = {r["path"]: r for r in R.effects_table()}
    assert tab["disparity.max_disparity"]["graphs"] == ["depth_disparity", "exponent", "convergence", "disp_hist"]
    assert tab["anaglyph.brightness_boost"]["matrix"] and tab["anaglyph.brightness_boost"]["image"]
    assert tab["refine.temporal_alpha"]["graphs"] == ["temporal"]
    assert tab["disparity.eye_balance"]["graphs"] == [] and tab["disparity.eye_balance"]["image"]


def test_previous_comparison_reuses_selected_video_frame(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    ds.update(cfg.with_overrides({"disparity.max_disparity": 52}), 0)
    # Scrubbing must rebuild the old-configuration image from the newly selected frame.
    ds.update(cfg.with_overrides({"disparity.max_disparity": 52}), 1)
    assert ds.prev_result is not None
    assert np.array_equal(ds.prev_result.original, ds.cur_result.original)
    before, after, _ = ds.compare("Anaglyph", "Previous change")
    assert before.shape == after.shape


def test_pinned_baseline_reprocesses_same_frame_after_scrub(ds):
    cfg = ds.st.cfg.clone()
    ds.update(cfg, 0)
    ds.pin()
    ds.update(cfg.with_overrides({"disparity.max_disparity": 52}), 1)
    before, after, _ = ds.compare("Anaglyph", "Pinned baseline")
    assert before.shape == after.shape
    assert np.array_equal(ds.pinned["result"].original, ds.cur_result.original)
    assert ds.pinned["frame_key"] == ds.cur_key

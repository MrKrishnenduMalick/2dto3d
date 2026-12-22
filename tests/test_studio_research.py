import json
import os

import cv2
import numpy as np
import pytest

from smartdepth3d.app_state import AppState
from smartdepth3d.config import PARAM_SPECS, SmartDepthConfig
from smartdepth3d.presets import REFINE_MODES, SCENE_BASELINES, STUDIO_PRESETS, kernels_to_level, level_to_kernels
from smartdepth3d.research import experiments as ex
from smartdepth3d.research import graphs, metrics, surface
from smartdepth3d.studio import analyzer
from smartdepth3d.studio.calibrator import SmartCalibrator
from smartdepth3d.studio.controls import ALL_PATHS, cfg_values, values_to_cfg
from smartdepth3d.studio.reference import fingerprint, fit_strength, heuristic_overrides


@pytest.fixture()
def st(two_scene_video, tmp_path):
    s = AppState(SmartDepthConfig(), 320)
    s.cfg.output.output_dir = str(tmp_path / "out")
    s.load_model("pseudo")
    s.load_media(two_scene_video)
    return s


# ---------------------------------------------------------------- Studio
def test_every_control_maps_to_a_real_config_field():
    cfg = SmartDepthConfig()
    for p in ALL_PATHS:
        cfg.get(p)


def test_slider_values_roundtrip_and_reach_engine(st):
    vals = cfg_values(st.cfg)
    vals[ALL_PATHS.index("disparity.max_disparity")] = 55
    vals[ALL_PATHS.index("anaglyph.method")] = "gray"
    cfg = values_to_cfg(st.cfg, vals)
    a, b = st.preview(0, st.cfg), st.preview(0, cfg)
    assert b.config["disparity"]["max_disparity"] == 55 and b.config["anaglyph"]["method"] == "gray"
    assert np.abs(a.anaglyph.astype(int) - b.anaglyph.astype(int)).mean() > 1
    assert a.config_fingerprint != b.config_fingerprint


def test_custom_kernels_survive_roundtrip(st):
    st.cfg.refine.gaussian_kernels = [79, 41, 21]
    assert values_to_cfg(st.cfg, cfg_values(st.cfg)).refine.gaussian_kernels == [79, 41, 21]


def test_presets_valid_and_levels():
    for name, ov in STUDIO_PRESETS.items():
        SmartDepthConfig().with_overrides(ov)
    for sec in REFINE_MODES.values():
        SmartDepthConfig().with_overrides(sec)
    assert kernels_to_level(level_to_kernels(4)) == 4 and level_to_kernels(4) == [101, 61, 31]


def test_depth_cache_avoids_second_inference(st):
    st.preview(0)                                           # first run: network (pseudo) executes and is cached
    def boom(f):
        raise AssertionError("network re-ran although only a slider changed")
    st.estimator.estimate = boom
    st.preview(0, st.cfg.with_overrides({"disparity.max_disparity": 50}))   # must hit the cache


def test_image_upload_and_render(tmp_path):
    p = str(tmp_path / "i.webp")
    cv2.imwrite(p, (np.random.RandomState(0).rand(200, 300, 3) * 255).astype(np.uint8))
    s = AppState(SmartDepthConfig(), 320)
    s.cfg.output.output_dir = str(tmp_path / "o")
    s.cfg.output.save_left_right = s.cfg.output.save_depth_map = True
    s.load_model("pseudo")
    assert s.load_media(p).kind == "image"
    out = s.render(False)
    assert len(out["files"]) == 5 and all(os.path.exists(f) for f in out["files"])


def test_studio_video_render_global_and_scenes(st):
    st.cfg.video.min_scene_frames = 5
    st.load_media(st.media.path)
    assert len(st.media.scenes) == 2
    st.scene_overrides[1] = {"disparity.max_disparity": 60}
    g, sc = st.render(False), st.render(True)
    assert g["files"][0].endswith("_3d_anaglyph.mp4") and sc["files"][0].endswith("_3d_scenes.mp4")
    assert "audio" in g["summary"]


def test_analyzer_depth_and_risk_are_measured(st):
    r = st.preview(0)
    prof = analyzer.analyze([r.original], [r.depth_raw], r)
    d = prof["depth"]
    assert 0 <= d["foreground_ratio"] <= 1 and 0 <= d["depth_entropy_norm"] <= 1
    assert prof["artifact_risk"]["risk"] in ("low", "medium", "high")
    # risk must respond to a real parameter: crank disparity -> comfort ratio rises
    r2 = st.preview(0, st.cfg.with_overrides({"disparity.max_disparity": 100}))
    assert analyzer.artifact_risk(r2)["comfort_ratio"] > analyzer.artifact_risk(r)["comfort_ratio"]


def test_depth_profile_known_geometry():
    d = np.zeros((100, 200), np.float32)
    d[20:80, 120:180] = 1.0
    p = analyzer.depth_profile(d)
    assert p["foreground_ratio"] == pytest.approx(0.18, abs=0.01) and p["subject_position"].startswith("right")


def test_calibrator_explains_and_stays_in_bounds(st):
    res = SmartCalibrator(st.estimator).calibrate(st.media.frames[:6])
    o = res.overrides
    assert 20 <= o["disparity.max_disparity"] <= 56 and 0.28 <= o["disparity.convergence"] <= 0.52
    assert len(res.notes) >= 4 and all(k in PARAM_SPECS or k == "refine.gaussian_kernels" for k in o)
    SmartDepthConfig().with_overrides(o)           # must be a valid config


def test_reference_fit_moves_strength_toward_target(st):
    frame = st.media.frames[0]
    raw = st.raw_depth(frame)
    from smartdepth3d.core.pipeline import SmartDepthPipeline
    render = lambda ov: SmartDepthPipeline(st.cfg.with_overrides(ov), None).run(frame, raw_depth=raw, keep_stages=False).anaglyph
    target = fingerprint(render({"disparity.max_disparity": 70}))
    start = {"disparity.max_disparity": 20.0}
    fit = fit_strength(render, start, target, iters=4)
    h = fit["history"]
    assert abs(h[-1]["strength"] - target["strength"]) < abs(h[0]["strength"] - target["strength"])
    assert fit["overrides"]["disparity.max_disparity"] > 20


# ---------------------------------------------------------------- Research
@pytest.mark.parametrize("name", list(graphs.GRAPHS))
def test_every_graph_renders(st, name):
    r = st.preview(0)
    seq = st.run_sequence(st.load_clip(0, 5))
    arr = graphs.fig_to_array(graphs.make_graph(name, st.cfg, r, seq))
    assert arr.ndim == 3 and arr.shape[0] > 100


def test_result_graphs_refuse_without_data(st):
    with pytest.raises(ValueError):
        graphs.depth_histogram(None)


def test_graph_curve_equals_pipeline_disparity(st):
    """The plotted curve and the pipeline use the same function with the same parameters."""
    cfg = st.cfg.with_overrides({"disparity.smooth_kernel": 0, "disparity.log_weight": 0.4, "disparity.log_k": 3.0})
    r = st.preview(0, cfg)
    from smartdepth3d.core.disparity import transfer_curve
    expect = transfer_curve(r.depth_final, cfg.disparity, r.depth_final.shape[1])
    assert np.abs(expect - r.disparity).max() < 1e-5
    fig = graphs.depth_vs_disparity(cfg)
    line = fig.axes[0].lines[0].get_ydata()
    ref_w = cfg.disparity.reference_width
    assert np.allclose(line, 2 * transfer_curve(graphs.X, cfg.disparity, ref_w), atol=1e-4)


def test_equations_show_active_values(st):
    st.cfg.disparity.max_disparity = 47
    md = graphs.equations_md(st.cfg)
    assert "D=47px" in md and st.cfg.fingerprint() in md


def test_surface_is_the_actual_depth(st):
    r = st.preview(0)
    fig = surface.depth_surface([("raw", r.depth_raw)], r.original, 40, 0.5, textured=False)
    z = np.array(fig.data[0].z)
    ref = cv2.resize(r.depth_raw, (40, z.shape[0]), interpolation=cv2.INTER_AREA) * 0.5
    assert np.allclose(z, ref, atol=1e-6)
    fig2 = surface.depth_surface([("raw", r.depth_raw), ("final", r.depth_final)], r.original, 40, textured=True)
    assert len(fig2.data) == 2 and fig2.to_json()


def test_metrics_consistent_with_result(st):
    r = st.preview(0)
    m = metrics.stage_metrics(r)
    assert m["rel_parallax_near_px"] == pytest.approx(2 * r.disparity.max() * r.crop_zoom, abs=0.01)
    assert m["hole_fraction_left"] == pytest.approx(r.hole_fraction["left"], abs=1e-4)
    assert metrics.temporal_flicker([r])["temporal"].startswith("n/a")


def test_experiments_run_and_save(st, tmp_path):
    frames = st.load_clip(2, 6)
    depths = [st.raw_depth(f) for f in frames]
    names = ["complete_smartdepth3d", "naive_baseline", "no_temporal_stabilization", "hard_shifting", "no_hole_filling"]
    out = ex.run_experiments(st.cfg, names, frames, depths, "clip.mp4", str(tmp_path / "e"), "pseudo")
    root = out["root"]
    for n in names:
        for f in ("config.json", "metrics.json", "anaglyph.png", "stages.npz", "input.png"):
            assert os.path.exists(os.path.join(root, n, f)), (n, f)
    rows = {r["variant"]: r for r in out["rows"]}
    # real, physically meaningful differences:
    assert rows["no_temporal_stabilization"]["flicker_depth_final"] > rows["complete_smartdepth3d"]["flicker_depth_final"]
    assert rows["hard_shifting"]["hole_fraction_left"] > rows["complete_smartdepth3d"]["hole_fraction_left"]
    assert json.load(open(os.path.join(root, "naive_baseline", "config.json")))["config"]["stereo"]["warp_mode"] == "hard"
    assert os.path.exists(ex.zip_experiment(root))
    for k in ("summary.csv", "summary.json", "comparison_grid.png", "meta.json"):
        assert os.path.exists(os.path.join(root, k))


def test_experiments_require_explicit_complete_reference(st, tmp_path):
    frame = st.media.frames[0]
    with pytest.raises(ValueError, match="complete_smartdepth3d"):
        ex.run_experiments(st.cfg, ["naive_baseline"], [frame], [st.raw_depth(frame)],
                           "x.png", str(tmp_path), "pseudo")


def test_single_image_temporal_metric_is_na(st, tmp_path):
    f = st.media.frames[:1]
    out = ex.run_experiments(st.cfg, ["complete_smartdepth3d"], f, [st.raw_depth(f[0])], "x.png", str(tmp_path), "pseudo")
    assert str(out["rows"][0]["temporal"]).startswith("n/a")


def test_parameter_sweep_monotonic(st):
    f = st.media.frames[0]
    rows = ex.parameter_sweep(st.cfg, "disparity.max_disparity", [20, 40, 60], f, st.raw_depth(f))
    rng = [r["rel_parallax_range_px"] for r in rows]
    assert rng[0] < rng[1] < rng[2]

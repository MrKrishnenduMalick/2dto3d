"""Core engine: math equivalence with the original codebases, parallax sign, occlusion, stages."""
import cv2
import numpy as np
import pytest

from smartdepth3d.config import SmartDepthConfig
from smartdepth3d.core.depth_estimator import DepthEstimator
from smartdepth3d.core.disparity import disparity_map, eye_shifts, transfer_curve
from smartdepth3d.core.pipeline import SmartDepthPipeline
from smartdepth3d.core.refiner import DepthRefiner
from smartdepth3d.core.stereo import StereoRenderer


def zip_a_disparity(depth, D=36, c=0.48):
    """Verbatim ZIP A StereoGenerator._depth_to_disparity."""
    d = depth - c
    d_nl = np.sign(d) * np.power(np.abs(d), 0.85)
    half = D / 2.0
    d_max = max(abs(np.power(1.0 - c, 0.85)), abs(np.power(c, 0.85)))
    disp = (d_nl * half / (d_max + 1e-6)).astype(np.float32)
    return cv2.GaussianBlur(disp, (7, 7), 0)


def zip_b_disparity(depth, D=42, c=0.42, k=2.5, g=0.82, a=0.6):
    """Verbatim ZIP B StereoGenerator._compute_disparity (v5)."""
    d_c = depth.astype(np.float32) - c
    abs_d, sign = np.abs(d_c), np.sign(d_c)
    F = a * np.log1p(k * abs_d) / (np.log1p(k) + 1e-8) + (1 - a) * np.power(np.clip(abs_d, 0, 1), g)
    m = max(1.0 - c, c)
    Fm = a * np.log1p(k * m) / (np.log1p(k) + 1e-8) + (1 - a) * np.power(m, g)
    return cv2.GaussianBlur((sign * F * ((D / 2.0) / (Fm + 1e-8))).astype(np.float32), (3, 3), 0)


def test_disparity_matches_zip_a(cfg):
    d = np.random.RandomState(0).rand(120, 200).astype(np.float32)
    assert np.abs(disparity_map(d, cfg.disparity) - zip_a_disparity(d)).max() < 1e-3


def test_disparity_matches_zip_b(cfg):
    d = np.random.RandomState(0).rand(120, 200).astype(np.float32)
    c = cfg.disparity
    c.max_disparity, c.convergence, c.log_weight, c.exponent, c.log_k, c.smooth_kernel = 42, 0.42, 0.6, 0.82, 2.5, 3
    assert np.abs(disparity_map(d, c) - zip_b_disparity(d)).max() < 1e-3


def test_disparity_signed_and_zero_at_convergence(cfg):
    c = cfg.disparity
    assert abs(float(transfer_curve(np.float32(c.convergence), c))) < 1e-6
    assert transfer_curve(np.float32(1.0), c) > 0 > transfer_curve(np.float32(0.0), c)
    assert abs(float(transfer_curve(np.float32(1.0), c)) - c.max_disparity / 2 * 1) < c.max_disparity / 2 + 1e-3


def test_max_relative_parallax_equals_D(cfg):
    c = cfg.disparity
    far_end = abs(float(transfer_curve(np.float32(1.0 if c.convergence < .5 else 0.0), c)))
    assert 2 * far_end == pytest.approx(c.max_disparity, rel=1e-4)


def test_resolution_independence():
    c = SmartDepthConfig().disparity           # reference_width=1280
    d = np.linspace(0, 1, 100, dtype=np.float32)
    a, b = transfer_curve(d, c, 640), transfer_curve(d, c, 1280)
    assert np.allclose(2 * a, b, atol=1e-5)    # half the width -> half the pixels


def _locate(img, tex, org):
    core = tex[30:90, 30:90]
    r = cv2.matchTemplate(img, core, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return loc[0] - (org[1] + 30), mx


@pytest.mark.parametrize("mode", ["soft", "hard", "backward"])
def test_parallax_sign_is_crossed(scene, cfg, mode):
    """Near object must be displaced RIGHT in the left-eye image and LEFT in the right-eye image
    (crossed disparity = pops out). ZIP B's backward warp had the opposite sign."""
    frame, depth, tex, org, _ = scene
    cfg.stereo.warp_mode, cfg.stereo.edge_crop_ratio, cfg.disparity.smooth_kernel = mode, 0.0, 0
    s = disparity_map(depth, cfg.disparity)
    sl, sr = eye_shifts(s, cfg.disparity)
    L, R = StereoRenderer(cfg).render(frame, depth, sl, sr)
    (xl, cl), (xr, cr) = _locate(L["final"], tex, org), _locate(R["final"], tex, org)
    assert cl > 0.8 and cr > 0.8
    assert xl > 0 > xr and xl - xr > 0.8 * cfg.disparity.max_disparity * 0.5


def test_eye_balance_keeps_total_parallax(cfg):
    cfg.disparity.eye_balance = 0.3
    s = np.full((4, 4), 5.0, np.float32)
    sl, sr = eye_shifts(s, cfg.disparity)
    assert float(sl[0, 0] - sr[0, 0]) == pytest.approx(10.0)
    assert sl[0, 0] > -sr[0, 0]


def test_zweighted_splat_reduces_background_bleed(scene, cfg):
    """Foreground must occlude background. Measure colour contamination of a flat-red foreground."""
    frame, depth, tex, (y0, x0), n = scene
    frame = frame.copy()
    frame[y0:y0 + n, x0:x0 + n] = (0, 0, 255)                 # pure red foreground
    errs = {}
    for wmode in ("legacy", "zweighted"):
        cfg.stereo.splat_weight, cfg.stereo.edge_crop_ratio, cfg.disparity.smooth_kernel = wmode, 0.0, 0
        s = disparity_map(depth, cfg.disparity)
        sl, sr = eye_shifts(s, cfg.disparity)
        L, _ = StereoRenderer(cfg).render(frame, depth, sl, sr)
        shift = int(round(float(sl[y0 + 10, x0 + 10])))
        reg = L["final"][y0 + 10:y0 + n - 10, x0 + shift + 4:x0 + shift + n - 4].astype(int)
        errs[wmode] = float(np.abs(reg - np.array([0, 0, 255])).mean())
    assert errs["zweighted"] < errs["legacy"] * 0.5, errs
    assert errs["zweighted"] < 3.0


def test_hole_detection_and_fill(scene, cfg):
    frame, depth, tex, org, _ = scene
    cfg.stereo.edge_crop_ratio, cfg.disparity.smooth_kernel = 0.0, 0
    s = disparity_map(depth, cfg.disparity)
    sl, sr = eye_shifts(s, cfg.disparity)
    cfg.stereo.fill_holes = True
    L, _ = StereoRenderer(cfg).render(frame, depth, sl, sr)
    assert L["hole_fraction"] > 0 and L["holes"].any()
    assert (L["pre"][L["holes"]] == 0).all()                      # holes black before filling
    assert (L["final"][L["holes"]].sum(axis=-1) > 0).mean() > 0.9  # filled afterwards


def test_refiner_stage_order_and_ranges():
    d = np.random.RandomState(2).rand(90, 160).astype(np.float32)
    r = DepthRefiner(SmartDepthConfig().refine)
    out, st = r.process(d, True)
    assert list(st) == ["refined", "normalized", "foreground", "final"]
    assert st["normalized"].min() >= 0 and st["normalized"].max() <= 1 + 1e-6
    assert out.min() >= 0 and out.max() <= 1


def test_refiner_kernel_setting_is_applied():
    """Regression for ZIP B: gaussian kernels were stored but never used."""
    d = np.random.RandomState(2).rand(120, 200).astype(np.float32)
    c1, c2 = SmartDepthConfig().refine, SmartDepthConfig().refine
    c1.gaussian_kernels, c2.gaussian_kernels = [11], [101, 61, 31]
    c1.temporal_enabled = c2.temporal_enabled = False
    a, b = DepthRefiner(c1).process(d), DepthRefiner(c2).process(d)
    assert np.abs(a - b).mean() > 0.01


def test_temporal_ema_is_exact():
    d1, d2 = np.zeros((20, 30), np.float32), np.ones((20, 30), np.float32)
    c = SmartDepthConfig().refine
    c.enabled, c.foreground_boost, c.depth_gamma, c.temporal_alpha = False, 1.0, 1.0, 0.8
    r = DepthRefiner(c)
    r._prev = d1.copy()
    d2[0, 0] = 0.0
    out = r.process(d2)                        # renorm leaves a 0..1 image; interior = 1
    assert out[10, 10] == pytest.approx(0.2, abs=1e-5)       # 0.8*0 + 0.2*1


def test_depth_quality_units():
    """ZIP B compared a [0,1] Sobel to 0-255 thresholds; edge_tightness is now in 0-255 units."""
    d = np.zeros((50, 50), np.float32)
    d[:, 25:] = 1.0
    q = DepthRefiner.quality_check(d)
    assert q["edge_tightness_255"] > 10


def test_pipeline_end_to_end_and_stage_set(cfg):
    img = (np.random.RandomState(3).rand(144, 256, 3) * 255).astype(np.uint8)
    p = SmartDepthPipeline(cfg, DepthEstimator("pseudo"))
    r = p.run(img)
    for f in ("depth_raw", "depth_refined", "depth_normalized", "depth_foreground", "depth_final", "disparity", "left_pre",
              "right_pre", "left", "right", "anaglyph"):
        assert getattr(r, f) is not None, f
    assert r.anaglyph.shape == img.shape and r.config_fingerprint == cfg.fingerprint()


def test_pipeline_parameter_changes_output(cfg):
    img = (np.random.RandomState(3).rand(144, 256, 3) * 255).astype(np.uint8)
    est = DepthEstimator("pseudo")
    a = SmartDepthPipeline(cfg, est).run(img).anaglyph
    b = SmartDepthPipeline(cfg.with_overrides({"disparity.max_disparity": 70}), est).run(img).anaglyph
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 0.5


@pytest.mark.parametrize("method", ["dubois", "optimized", "gray", "color", "true"])
def test_anaglyph_methods_shapes(method):
    from smartdepth3d.core.anaglyph import AnaglyphCreator
    cfg = SmartDepthConfig()
    cfg.anaglyph.method = method
    l = np.full((8, 8, 3), 100, np.uint8)
    assert AnaglyphCreator(cfg.anaglyph).create(l, l).shape == l.shape


def test_config_roundtrip_and_legacy(tmp_path):
    c = SmartDepthConfig()
    c.disparity.max_disparity = 50
    c.save(str(tmp_path / "c.yaml"))
    assert SmartDepthConfig.load(str(tmp_path / "c.yaml")).fingerprint() == c.fingerprint()
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text("stereo: {max_disparity: 36, convergence: 0.48, warp_mode: soft, soft_warp_sigma: 1.8, inpaint_method: telea,"
                      " inpaint_radius: 4, edge_crop_ratio: 0.5}\ndepth_postprocess: {bilateral_d: 25, bilateral_sigma_color: 200,"
                      " bilateral_sigma_space: 200, contrast_gamma: 1.3, foreground_boost: 1.1, gaussian_blur_1: 101,"
                      " gaussian_blur_2: 61, gaussian_blur_3: 31, temporal_alpha: 0.82, temporal_enabled: true}\n")
    L = SmartDepthConfig.load(str(legacy))
    assert L.refine.gaussian_kernels == [101, 61, 31] and L.disparity.reference_width == 0


def test_config_validation_clamps_and_makes_odd():
    c = SmartDepthConfig()
    c.disparity.convergence = 5.0
    c.refine.gaussian_kernels = [10, 20]
    c.validate()
    assert c.disparity.convergence <= 0.95 and all(k % 2 for k in c.refine.gaussian_kernels)

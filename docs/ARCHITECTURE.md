# Architecture

```
app.py / main.py                      launchers (UI / CLI)
smartdepth3d/
  config.py        SmartDepthConfig (typed) + PARAM_SPECS (ranges/labels) + legacy yaml loader   <- ONLY place numbers live
  presets.py       studio presets, scene baselines, blur levels, refine modes (as config overrides)
  app_state.py     AppState: ONE config, ONE depth estimator + cache, loaded media, scene overrides, render()
  viz.py           colourisers + the 13 stage images
  core/            ---- the engine (authoritative implementations) ----
    depth_estimator.py   DA2 -> MiDaS -> pseudo
    refiner.py           bilateral/guided/unsharp/Gaussians -> normalise+gamma -> foreground -> temporal EMA
    disparity.py         signed non-linear mapping (+ resolution independence)
    stereo.py            soft/hard splatting, backward baseline, hole detect/fill, crop
    anaglyph.py          dubois | optimized | gray | color | true
    pipeline.py          SmartDepthPipeline.run() -> StageResult (every intermediate + timings + fingerprint)
    scenes.py            cut detection
    video.py             streaming conversion
  dashboard/       reactive.py state.py equations.py matrices.py explain.py ui.py   (live math dashboard, see docs/DASHBOARD.md)
  studio/          analyzer.py  calibrator.py  reference.py  controls.py  ui.py
  research/        metrics.py  graphs.py  surface.py  experiments.py  ui.py
tests/             104 tests
```

Studio, Research, CLI, video and experiments all construct `SmartDepthPipeline` (tests assert there is exactly one implementation of
each core function and that UI modules contain no image-processing primitives). A config **fingerprint** (hash of every parameter) is
shown in both modes, stored in each exported video/image `.config.json`, and in every experiment.

## Pipeline order (dictated by data dependencies)

`frame -> depth -> [bilateral][guided][unsharp][Gaussian cascade] = refined -> min-max + gamma = normalized -> foreground boost -> temporal EMA = final -> s(d) -> eye shifts -> splat -> holes (coverage < thr) -> inpaint -> edge crop -> anaglyph`

Normalisation needs the filtered depth; the foreground mask needs normalised depth; the EMA must see the final per-frame depth;
hole detection needs splat coverage; cropping must follow inpainting.

## Equations (also rendered live with the current values in Research > Mathematical graphs)

```
d_c  = depth - c
F(x) = a ln(1+kx)/ln(1+k) + (1-a) x^g
s(d) = sign(d_c) (D/2) F(|d_c|)/F(m),   m = max(c, 1-c),   D scaled by width/reference_width
left shift = s(1+b), right shift = -s(1-b)          (b = stereo balance)
soft splat: dst = round(x + shift) + o, weight = gauss(o; sigma) * w(d),  w = exp(beta(d-1))  [legacy: 0.5+0.5d]
hole: sum of gauss taps landing on a pixel < hole_threshold
```
Maximum relative parallax between eyes is exactly `D` (tested). `a=0, g=0.85` reproduces ZIP A; ZIP B's formula is the general case.

## Documented deviations from the original equations
Splat weight default (z-weighted), `reference_width` scaling, hard-warp hole mask not eroded, `backward` sign corrected, `quality_check` units.
`splat_weight: legacy` + `reference_width: 0` reproduce ZIP A exactly (legacy yaml files load with those settings).

# Audit of the two ZIPs (Stage 1) and merge decisions (Stage 2)

Both ZIPs are **Python + OpenCV + (Gradio)**. Neither has a web front-end framework, so the merged project stays Python/Gradio.
`depth_estimator.py`, `video_processor.py`, `anaglyph_creator.py`, `utils.py` and the 35 reference frames are byte-identical in both.

| | ZIP A `anaglyph-v3-tuned` (772 lines) | ZIP B `anaglyph-3d-studio` (2 931 lines) |
|---|---|---|
| UI | none (CLI `main.py`) | `studio.py` (Gradio, 3 modes), older `preview_tuner.py` |
| Stereo synthesis | **forward soft splatting** (5-tap Gaussian), hard warp fallback, hole detect + inpaint, edge crop | **backward warp** (`cv2.remap`), no holes, no occlusion handling |
| Disparity | signed power curve, exponent hard-coded 0.85 | signed **log + power blend** (a, k, g) - formula written in 3 places |
| Depth refinement | bilateral + 3 Gaussians + gamma + **foreground boost** + temporal EMA | bilateral + guided filter + unsharp + one 21px Gaussian + gamma + temporal EMA (no fg boost) |
| Smart features | - | SceneAnalyzer, SmartCalibrator, reference matching, SceneSplitter, per-scene editor, presets |
| Video | frame loop, no audio | same loop; Studio muxes audio via `subprocess` ffmpeg |
| Config | flat yaml, tuned to a "dino" stereo reference | flat yaml; Studio **rewrites config.yaml and shells out to main.py** |

## Measured findings (these drove the decisions)

All numbers from `tests/` and the audit script run on the original source files.

1. **Disparity maths: ZIP A is a special case of ZIP B's formula.** `a = 0, g = 0.85` reproduces A to 1.6e-5 px; B's generator matches the unified function to 1.9e-6 px. -> one function, `core/disparity.py`.
2. **Parallax sign differs.** Template-matching a near object between eyes: ZIP A `L-R = +34 px` (crossed, pops out, correct). ZIP B's backward warp `L-R = -40 px` (uncrossed = **inverted depth** with the standard red-left/cyan-right convention). -> A's convention is authoritative; the `backward` mode now samples `src(x - s)`.
3. **ZIP A's "painter's order" does nothing.** Pixels are sorted far->near but accumulated additively, so far pixels bleed through near ones. -> new `splat_weight="zweighted"` (default, `w = exp(beta(d-1))`); `"legacy"` restores A. Test: background contamination of a flat foreground drops > 2x.
4. **ZIP A's splat is slow** (`np.add.at`). Vectorised with `np.bincount`: identical output in legacy mode (mean abs diff 0.001), ~2.5x faster.
5. **ZIP B's Blur slider and the calibrator's blur kernels were dead:** `DepthSmoother` stored `gaussian_blur_1..3` and never used them. -> every kernel is applied (regression test).
6. **ZIP B's `quality_check` always says "too soft"**: it compares a [0,1] Sobel mean (0.01) to thresholds meant for 0-255 data (8/20). Unit fixed, no invented pass/fail.
7. **ZIP B's scene strip cannot be clicked:** `onclick='selectScene()'` inside `gr.HTML` has no handler. -> `gr.Gallery` with a select event.
8. **ZIP B's "FG/BG px" status** was computed from red-minus-cyan colour differences of the anaglyph, which depends on image colour, not disparity. -> real disparity statistics from the engine.
9. **Preview != export resolution.** `max_disparity` is absolute pixels: a 640px preview and a 1280px render have different relative parallax (both ZIPs). -> `disparity.reference_width` (new).
10. ZIP B had **two incompatible blur-level tables** (`main.py` vs `studio.py`), **two preset tables** with different numbers, and `AdaptiveDisparity` was never used by the pipeline. -> `presets.py`.
11. ZIP A's hard-warp eroded the hole mask (leaving isolated black pixels). -> fixed.
12. Dead config: `target.*`, `depth.input_size`. Dropped. `depth.half_precision` was never wired -> wired (fp16 on CUDA).

## Decisions

| Area | Authoritative source | Action |
|---|---|---|
| Stereo synthesis, hole handling, edge crop | **A** | merged/vectorised (`core/stereo.py`) |
| Disparity mapping | **B's generalised formula** (contains A) | single function |
| Depth refinement | **A's chain as default**, B's guided/unsharp as optional preset | merged (`core/refiner.py`) |
| Anaglyph, depth estimator | identical | kept |
| UI, scene analyzer, calibrator, reference matching, scene editor, presets | **B** | ported, bugs fixed, wired to the engine, image upload added |
| Video | A loop + B ffmpeg audio | rewritten streaming (`core/video.py`): cancel, progress, scene ramps, temporal reset at cuts |
| Research mode, experiments, metrics, graphs, 3D surface | new | built on the engine |
| `preview_tuner.py` | superseded by Studio | removed |
| subprocess/config.yaml rewriting | - | removed (in-process engine) |

## New (not in either ZIP) - flagged because they are additions, not merges
`eye_balance` (stereo balance), `splat_weight=zweighted`, `disparity.reference_width`, depth-based scene analysis and artifact-risk indicators, closed-loop strength fit for reference matching, Research mode, experiment runner.

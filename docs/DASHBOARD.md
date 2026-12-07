# Live Mathematical Graph Dashboard and Mathematics Exploration Mode

Where: **Studio > Math dashboard** and **Studio > Mathematics exploration** (all parameters live in the persistent Studio sidebar, so every tab and every graph reads the same
`SmartDepthConfig`). Screenshots of the real running UI (headless Chromium, `scripts/take_screenshots.py`) are in `docs/screenshots/`.

```
sidebar slider  ->  AppState.cfg  ->  DashboardState.update()  ->  classify_change()  (dashboard/reactive.py)
                                         |  image parameter?  -> SmartDepthPipeline.run() on the CACHED depth map (network never re-run)
                                         |  affected graphs   -> redraw only those, others receive gr.skip()
                                         +  equations          -> regenerated from the same config (+ measured values from the real result)
```

## What was added (files)
| New | Purpose |
|---|---|
| `smartdepth3d/dashboard/reactive.py` | the single parameter -> graph/equation/image dependency map + `classify_change()` |
| `smartdepth3d/dashboard/state.py` | `DashboardState`: current/previous/pinned configs and results, graph cache, before/after comparison, temporal clip data |
| `smartdepth3d/dashboard/equations.py` | general equation, current equation with numbers substituted, previous->current, glossary, explanation (LaTeX) |
| `smartdepth3d/dashboard/matrices.py` | Dubois matrix display, pixel calculation, comparison with the real anaglyph pixel |
| `smartdepth3d/dashboard/explain.py` | Exploration mode: parameter meanings + measured before/after summary |
| `smartdepth3d/dashboard/ui.py` | Gradio components (3x3 grid, compare slider, matrix panel, exploration tab) |
| `tests/test_dashboard.py` | 40 tests (below) |
| `scripts/take_screenshots.py`, `scripts/gen_dependency_docs.py`, `notebooks/SmartDepth3D_Colab.ipynb` | screenshots, doc tables generated from code, Colab notebook |

| Modified | Change |
|---|---|
| `research/graphs.py` | the same 9 graphs, upgraded in place: `GraphContext` (previous config/result, frame width, signals), previous-configuration overlays, data-source badge, parameter box, stale-data warning, real-video temporal graph, bilateral weights, depth-weight/contribution/hole-coverage panels, Gaussian kernels from `cv2.getGaussianKernel`. Display names and `make_graph()` API unchanged |
| `core/stereo.py`, `core/refiner.py` | tiny refactor: `splat_depth_weight()` and `ema_update()` extracted so the graphs call the **same functions** the pipeline calls (no behaviour change; all 64 old tests unchanged) |
| `studio/ui.py`, `studio/controls.py` | parameters moved into a persistent sidebar; added the previously missing controls (reference width, bilateral sigmas/diameter, foreground percentile, splat radius/depth sharpness, hole threshold, guided/unsharp, filter on/off switches, splat weight mode, Gaussian kernel list); one reactive update handler |
| `research/ui.py` | Research graph tab shows the new per-graph equation block |
| `config.py` | `PARAM_SPECS` for the new controls |
| `app.py` | CSS for equations/header |

## The 9 graphs (unchanged meaning) and the parameters that update them
Graphs 1-5 are analytical (formula + current config). 6-8 use the real processed frame. 9 uses real consecutive video frames when a video is loaded, otherwise a synthetic step
labelled **"Analytical Demonstration - Synthetic Signal"**. 1-3 mapping: `s(d) = sign(d-c) (D/2) F(|d-c|)/F(m)`, `F(x) = a ln(1+kx)/ln(1+k) + (1-a) x^g`, the code's own function.

## The 9 graphs and what updates them

| # | Graph | Data | Redrawn when any of these change |
|---|---|---|---|
| 1 | Depth -> disparity | analytical (formula) | `disparity.convergence`, `disparity.exponent`, `disparity.log_k`, `disparity.log_weight`, `disparity.max_disparity`, `disparity.reference_width` |
| 2 | Disparity exponent comparison | analytical (formula) | `disparity.convergence`, `disparity.exponent`, `disparity.log_k`, `disparity.log_weight`, `disparity.max_disparity`, `disparity.reference_width` |
| 3 | Convergence adjustment | analytical (formula) | `disparity.convergence`, `disparity.exponent`, `disparity.log_k`, `disparity.log_weight`, `disparity.max_disparity`, `disparity.reference_width` |
| 4 | Gaussian / bilateral kernels | analytical (formula) | `refine.bilateral`, `refine.bilateral_d`, `refine.bilateral_sigma_color`, `refine.bilateral_sigma_space`, `refine.enabled`, `refine.gaussian_kernels`, `refine.guided`, `refine.guided_eps`, `refine.guided_radius`, `refine.sharpen_amount`, `refine.sharpen_sigma`, `stereo.splat_radius`, `stereo.splat_sigma` |
| 5 | Forward-splat weights | analytical (formula) | `stereo.hole_threshold`, `stereo.splat_depth_sharpness`, `stereo.splat_radius`, `stereo.splat_sigma`, `stereo.splat_weight`, `stereo.warp_mode` |
| 6 | Depth histogram | processed frame | `refine.bilateral`, `refine.bilateral_d`, `refine.bilateral_sigma_color`, `refine.bilateral_sigma_space`, `refine.depth_gamma`, `refine.enabled`, `refine.foreground_boost`, `refine.foreground_mask_blur`, `refine.foreground_percentile`, `refine.gaussian_kernels`, `refine.guided`, `refine.guided_eps`, `refine.guided_radius`, `refine.sharpen_amount`, `refine.sharpen_sigma` |
| 7 | Disparity histogram | processed frame | `disparity.convergence`, `disparity.exponent`, `disparity.log_k`, `disparity.log_weight`, `disparity.max_disparity`, `disparity.reference_width`, `disparity.smooth_kernel`, `refine.bilateral`, `refine.bilateral_d`, `refine.bilateral_sigma_color`, `refine.bilateral_sigma_space`, `refine.depth_gamma`, `refine.enabled`, `refine.foreground_boost`, `refine.foreground_mask_blur`, `refine.foreground_percentile`, `refine.gaussian_kernels`, `refine.guided`, `refine.guided_eps`, `refine.guided_radius`, `refine.sharpen_amount`, `refine.sharpen_sigma`, `stereo.edge_crop_ratio` |
| 8 | Foreground enhancement | processed frame | `refine.bilateral`, `refine.bilateral_d`, `refine.bilateral_sigma_color`, `refine.bilateral_sigma_space`, `refine.depth_gamma`, `refine.enabled`, `refine.foreground_boost`, `refine.foreground_mask_blur`, `refine.foreground_percentile`, `refine.gaussian_kernels`, `refine.guided`, `refine.guided_eps`, `refine.guided_radius`, `refine.sharpen_amount`, `refine.sharpen_sigma` |
| 9 | Temporal EMA | synthetic demo (no video) | `refine.temporal_alpha`, `refine.temporal_enabled` |
| 9 | Temporal EMA | real video frames | `refine.bilateral`, `refine.bilateral_d`, `refine.bilateral_sigma_color`, `refine.bilateral_sigma_space`, `refine.depth_gamma`, `refine.enabled`, `refine.foreground_boost`, `refine.foreground_mask_blur`, `refine.foreground_percentile`, `refine.gaussian_kernels`, `refine.guided`, `refine.guided_eps`, `refine.guided_radius`, `refine.sharpen_amount`, `refine.sharpen_sigma`, `refine.temporal_alpha`, `refine.temporal_enabled` |

Anaglyph matrix panel: `anaglyph.brightness_boost`, `anaglyph.method`, `anaglyph.saturation_boost`

## Every parameter: equations / graphs / image

| Parameter | Updates equation | Redraws graphs | Re-runs pipeline (image) |
|---|---|---|---|
| `refine.enabled` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.bilateral` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.bilateral_d` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.bilateral_sigma_color` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.bilateral_sigma_space` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.guided` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.guided_radius` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.guided_eps` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.sharpen_amount` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.sharpen_sigma` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.gaussian_kernels` | yes | 4, 6, 7, 8, 9 | yes |
| `refine.depth_gamma` | yes | 6, 7, 8, 9 | yes |
| `refine.foreground_boost` | yes | 6, 7, 8, 9 | yes |
| `refine.foreground_percentile` | yes | 6, 7, 8, 9 | yes |
| `refine.foreground_mask_blur` | yes | 6, 7, 8, 9 | yes |
| `refine.temporal_enabled` | yes | 9 | yes |
| `refine.temporal_alpha` | yes | 9 | yes |
| `disparity.max_disparity` | yes | 1, 2, 3, 7 | yes |
| `disparity.convergence` | yes | 1, 2, 3, 7 | yes |
| `disparity.exponent` | yes | 1, 2, 3, 7 | yes |
| `disparity.log_weight` | yes | 1, 2, 3, 7 | yes |
| `disparity.log_k` | yes | 1, 2, 3, 7 | yes |
| `disparity.smooth_kernel` | yes | 7 | yes |
| `disparity.eye_balance` | no | - | yes |
| `disparity.reference_width` | yes | 1, 2, 3, 7 | yes |
| `stereo.warp_mode` | yes | 5 | yes |
| `stereo.splat_sigma` | yes | 4, 5 | yes |
| `stereo.splat_radius` | yes | 4, 5 | yes |
| `stereo.splat_weight` | yes | 5 | yes |
| `stereo.splat_depth_sharpness` | yes | 5 | yes |
| `stereo.hole_threshold` | yes | 5 | yes |
| `stereo.fill_holes` | no | - | yes |
| `stereo.inpaint_method` | no | - | yes |
| `stereo.inpaint_radius` | no | - | yes |
| `stereo.edge_crop_ratio` | yes | 7 | yes |
| `anaglyph.method` | yes | - | yes |
| `anaglyph.brightness_boost` | yes | - | yes |
| `anaglyph.saturation_boost` | yes | - | yes |

Notes: "Stereo strength" in the request is `disparity.max_disparity` (labelled *Disparity strength D*); "depth normalization" is the fixed min-max step (its only parameter is
`depth_gamma`); temporal parameters do not affect graphs 6-8 because a single frame has no history. `eye_balance` changes the image but no graph (relative parallax is
independent of it). `video.*` / `output.*` never affect the pipeline output (tested).

## Behaviour you can rely on (all verified by tests)
* **The dependency map is verified empirically** (`test_dependency_map_is_empirically_correct`): every parameter is perturbed and every graph re-rendered in every data context.
  A graph never changes for an undeclared parameter, and every declared parameter really changes it. Same for the `image` flag and for the equation text.
* **Graph data = engine data:** curve 1-3 equals the pipeline's disparity on a depth ramp; the Gaussian profiles equal what `cv2.GaussianBlur` applies; the bilateral weights reproduce
  `cv2.bilateralFilter` (max 1.5 grey levels); splat taps equal the coverage the splatter produces and hole decisions match the threshold; histograms equal `np.histogram` of the
  real stage arrays; the foreground equation reproduces the engine's foreground stage; the temporal signal follows `y_t = a y_(t-1) + (1-a) x_t` exactly and matches the full pipeline.
* **Dubois matrices are the code constants** (`core/anaglyph.py`, imported, never copied) and are labelled *FIXED CONSTANTS - not configurable*. For other methods the effective
  matrices are probed from the real code. The panel computes `M_L C_L + M_R C_R` for a chosen pixel and compares it with the pipeline's actual pixel (<= 2.5/255 in tests, all 5 methods,
  with and without saturation/brightness). Only brightness, saturation and the method are configurable.
* **Performance:** the depth network is never re-run by a parameter change (counted: 8 calls for the 8 clip frames, 0 for 7 subsequent slider changes). Sliders update on release.
  Measured on 1 CPU core, 640 px preview, pseudo-depth: first full draw (pipeline + 9 graphs + 8 real video frames + matrix) 3.4 s; a max_disparity change (pipeline + graphs 1,2,3,7) ~1.0 s;
  brightness (pipeline + matrix, no graph) 0.4 s. With a GPU depth model the network cost is paid once per frame.
* **Stale data is flagged:** a frame-based graph drawn from a result produced with another configuration shows a red STALE warning (Research tab used to be able to do this silently).

## Mathematics Exploration Mode
Pick one of 23 parameters, read its meaning, see the current equation (with `D_eff = D x w / w_ref` spelled out), move the slider (applied on release to the shared config, so
the sidebar, dashboard and image all follow) and get: *Parameter / Changed from / Changed to / Mathematical effect / Image effect / Potential downside*, the graph most affected
(previous configuration dashed), a sensitivity family, a BEFORE|AFTER anaglyph slider and a table of measured before/after numbers (parallax range, comfort ratio, hole
fractions, depth smoothness). The explanatory sentences are curated text; **every number is measured** by re-running the real pipeline.

## Tests
`python -m pytest tests -q` -> **104 passed** (64 from before + 40 dashboard). `python tests/e2e_gradio_client.py` drives a live Gradio server (now also asserts that a
`max_disparity` change redraws exactly graphs 1,2,3,7). The screenshots were produced by driving the same UI with Chromium.

## Known limitations
* **Real depth networks were not available in the build sandbox** (no torch / Hugging Face): every screenshot and number here uses the heuristic pseudo-depth (the UI says so). The dashboard
  code is independent of the depth backend, but check on your machine that the status line says `da2`.
* **Google Colab and GPU were not tested** (no access). The notebook only uses `pip install -r requirements.txt`, `app.build_app()` and `share=True`; Colab's preinstalled torch/Gradio versions may need
  a `pip install -U gradio`. Tested here: Python 3.12, Gradio 6.x, Chromium.
* Typing a number into a slider box commits on blur (press **Tab**), not Enter - a Gradio behaviour.
* Equations are KaTeX-rendered in the browser; very long ones scroll horizontally in the narrow 3-column cells (click a graph to enlarge it).
* Graph 9 with a video decodes `N` consecutive frames once (default 8, slider 3-24) and runs the depth network on each the first time; later changes reuse the cache.
* Graphs are static images (matplotlib), not hover-interactive; the 3D depth surface in Research remains interactive (plotly).
* The default bilateral parameters (sigma 200/200) make the bilateral filter almost flat (graph 4 shows weight 0.44 even at the largest depth difference): the smoothing is effectively done by the Gaussians.
  This is the project's tuned default and was left unchanged; the dashboard simply makes it visible.
* Hole threshold only has an effect once it crosses a discrete coverage step (0.14 / 0.23 / ... for sigma 1.8): tiny changes legitimately change nothing.

## Run in Google Colab
1. Open `notebooks/SmartDepth3D_Colab.ipynb` in Colab (File > Upload notebook), choose a GPU runtime (optional).
2. Run the cells in order: check GPU/ffmpeg -> upload `SmartDepth3D.zip` -> `pip install -r requirements.txt` -> (optional model pre-download) -> (optional tests) -> launch.
3. Open the printed `https://....gradio.live` link, upload an image/video, press **Load**, open **Math dashboard**.
Local: `python app.py` (or `python app.py --share`).

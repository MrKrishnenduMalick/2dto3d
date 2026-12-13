# SmartDepth3D

Monocular 2D -> stereoscopic conversion (depth map -> disparity -> left/right views -> red/cyan anaglyph) with **one engine** and two front-ends:

* **3D Movie Editor** - creative tool: image/video upload, live sliders, presets, scene analyzer, auto-calibration, reference matching, per-scene editing, export.
* **Research Studio** - analysis tool: all 13 pipeline stages side by side, graphs of the equations actually executed, interactive 3D depth surface, ablation experiments, parameter sweeps, metrics, reproducible export.

Both call `smartdepth3d.core.pipeline.SmartDepthPipeline` with the same `SmartDepthConfig` (shown as a *fingerprint* in both modes and stored with every export).
See [docs/AUDIT.md](docs/AUDIT.md) for what was merged from the two ZIPs and why, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the maths.

## Run in Google Colab (single ZIP)
Upload `SmartDepth3D_Final.zip` directly into a Colab runtime, then run:

```python
from google.colab import files
uploaded = files.upload()
```

```bash
!unzip -q SmartDepth3D_Final.zip -d /content/SmartDepth3D
%cd /content/SmartDepth3D
!bash launch_colab.sh
```

The launcher installs FFmpeg when needed, installs `requirements-colab.txt` without deliberately replacing Colab's PyTorch, reports CUDA availability, and starts the two-mode Gradio application. Full instructions are in [README_COLAB.md](README_COLAB.md).
* **Models**: Depth Anything V2 (small/base/large) downloads from Hugging Face on first use, or run `python scripts/download_models.py small base`.
* **GPU**: CUDA/MPS are auto-detected (`device: auto`; fp16 on CUDA). **CPU fallback** works (engine ~0.8 s per 720p frame on one core, plus network time).
  If no depth network can load, the app falls back to a **heuristic pseudo-depth and says so loudly** (it is not a depth estimator).

## Run
```bash
python app.py                    # 3D Movie Editor + Research Studio, http://127.0.0.1:7860
python app.py --mode studio      # or --mode research ; --share for a public link
python main.py clip.mp4                       # CLI, config.yaml as-is (reproducible)
python main.py clip.mp4 --auto                # SmartCalibrator
python main.py clip.mp4 --per-scene           # detect scenes, calibrate each, ramp parameters between them
python main.py photo.jpg --preset Portrait --disparity 40 --blur 4 --save-lr
python main.py clip.mp4 --reference assets/reference_anaglyphs/frame_010.png   # heuristic reference matching
```
Wear red (left) / cyan (right) glasses.

### 3D Movie Editor
1. Pick model, upload JPG/PNG/WebP/BMP/TIFF or MP4/MOV/AVI/MKV/WebM -> **Load**.
2. **Live editor**: sliders (disparity strength, convergence, exponent, log/power blend, stereo balance, disparity smoothing, depth smoothing level, foreground enhancement, depth gamma, temporal stability, crop, splat sigma, anaglyph type/brightness/saturation) update the preview on release. Depth is cached, so sliders never re-run the network.
3. **Auto-calibrate** fills the sliders and prints *why* each value moved (hand-tuned rules from measurements; you can override everything). **Reference matching** takes a red/cyan anaglyph (e.g. `assets/reference_anaglyphs/`) and is explicitly an approximation.
4. **Scenes (video)**: click a scene, tune, *Save sliders to scene*; green timeline bars = overridden scenes. Rendering resets temporal state at each cut and ramps parameters over `video.transition_frames`. Press *Use current sliders as GLOBAL settings* first to define the baseline that scene overrides are measured against.
5. Export (cancellable). Output: `outputs/<name>_3d_anaglyph.mp4|png` + `.config.json` (full config, scenes, overrides).

### Live mathematical dashboard (Studio > Math dashboard) and exploration mode
All parameters sit in a persistent Studio sidebar. Change one (drag + release, or type + **Tab**) and the equations, only the graphs that depend on it, and the normal / left / right / anaglyph views update together; compare against the previous change or a pinned baseline with a before/after slider. **Mathematics exploration** explains each parameter's cause and effect with measured numbers. Details, the parameter -> graph dependency tables, tests and Colab instructions: [docs/DASHBOARD.md](docs/DASHBOARD.md); screenshots in `docs/screenshots/`.

### Research Studio
* **Pipeline stages** - original, raw/refined/normalised/foreground/stabilised depth, disparity, splatted L/R (holes black), hole mask, final L/R, anaglyph; compare any two; measured metrics.
* **Mathematical graphs** - depth->disparity (linear vs non-linear vs log vs power), exponent and convergence families, Gaussian cascade (measured vs analytic sigma) and splat taps, splat weights, depth/disparity histograms, foreground boost, temporal EMA (measured flicker when a clip was processed). Curves call the same `transfer_curve()` the pipeline runs (tested). A graph that needs data refuses instead of drawing a placeholder.
* **3D depth surface** - the actual depth map as an interactive surface (rotate/zoom, resolution, exaggeration, textured or not, raw vs refined vs ... side by side with the image).
* **Experiments & ablations** - 12 variants (naive baseline, no refinement, no foreground, no temporal, linear/log disparity, hard shift, backward warp, legacy splat weights, no hole filling, edge-preserving depth...) on a single frame or N *consecutive* frames. Saves config, input, outputs, metrics, timings, intermediate stages (`stages.npz`), summary CSV/JSON, comparison grid, environment `meta.json`, zip.
* **Parameters** - edit by `path=value`; save/load exact configuration presets as JSON, with the selected-frame preview, nine graphs/equations and linked editor controls refreshed on load.

## Parameters
`config.yaml` maps 1:1 to `smartdepth3d/config.py`; ranges/labels live in `PARAM_SPECS` (also drives Studio sliders and validation). ZIP A/B flat yaml files load automatically
(`reference_width: 0`, i.e. absolute pixels, to reproduce them). Key defaults (ZIP A "v3-tuned"): `D=36 px @1280`, `c=0.48`, `g=0.85`, `a=0`, depth Gaussians `101/61/31`, gamma 1.3, foreground 1.1, EMA 0.82, soft splat sigma 1.8.

## Tests
```bash
pip install -r requirements-dev.txt && python -m pytest tests -q      # full suite (one empirical dependency-map test is very slow)
python tests/e2e_gradio_client.py                                    # drives a live Gradio server
```
See [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Known limitations (read these)
* **Real depth networks were not exercised in the build environment** (no torch / Hugging Face access). `DepthEstimator` is behaviourally identical to the ZIPs' code (+ fp16 wiring), but every test and result here used the heuristic pseudo-depth or synthetic geometry. First thing to do on your machine: load `depth-anything-v2-small` and check the status line says backend `da2`.
* No GPU run was performed. The UIs were driven through a live Gradio server and API client, not visually in a browser (3D/plot rendering validated structurally, one stage montage inspected by eye).
* Depth is min-max normalised per frame by the networks and again after filtering, which can still pump in video; the EMA reduces it (measured) but does not remove it. No batched inference; long videos stream frame by frame.
* Scene detection finds hard cuts (luminance difference), not fades/dissolves.
* Scene type, SmartCalibrator and reference matching are **heuristic** (hand-tuned thresholds; skin-tone/sky-colour proxies; reference statistic mixes colour and parallax). Artifact-risk thresholds are rules of thumb.
* New defaults differ from ZIP A's look (z-weighted splatting; width-relative disparity). `splat_weight: legacy` and `reference_width: 0` restore A exactly.
* ZIP A's "color" anaglyph mode takes G from the left image (differs from the textbook R-left / GB-right); kept unchanged.
* Single-user local app (one global `AppState`).

## Timeline editor and Colab launcher

The app has exactly two top-level modes: **3D Movie Editor** and **Research Studio**. The timeline includes non-destructive video, overlay and audio tracks; source/timeline trims; split, move, duplicate, replace, delete and ripple delete; track lock/mute/solo/visibility; undo/redo; selected-clip preview and quick timeline preview; project save/open with optional companion-folder media packaging, saved SmartDepth3D export configuration and crash-recovery autosave; text overlays; clip effects; overlapping alpha crossfades; audio fades/mixing (including embedded video audio when present); and FFmpeg timeline export with optional SmartDepth3D processing. Keyframe interpolation is wired to opacity, volume, brightness, contrast, saturation, position, scale and rotation in the renderer; disparity and convergence keyframes are applied frame-by-frame through the shared SmartDepth3D pipeline during 3D timeline export.

The timeline engine is in `smartdepth3d/editor/`. Its renderer can optionally invoke the existing SmartDepth3D pipeline per video frame through the shared `AppState` callback. The export path applies the original depth estimator and pipeline before timeline composition; this is computationally expensive and has not yet been validated with the real Depth Anything V2 network in a live Colab GPU session.

The release is one ZIP package with a shell launcher; there is no separate desktop build or separate notebook edition. The visual timeline currently provides a time-scaled track overview, while clip editing uses explicit controls rather than direct drag-and-drop. Audio waveform plots are decoded from the selected source media through FFmpeg.

**Not yet complete or verified:** direct drag-and-drop clip manipulation, a full transport-control playback experience, advanced title animation beyond opacity/position keyframes, keyframes for every possible effect, comprehensive visual alignment regression across all crop/disparity settings, and a real Colab GPU runtime. Research Studio graph/equation refresh is wired to the selected frame and its research controls. The existing nine research graphs and original processing/research modules are retained. Do not treat the unverified items as finished features.

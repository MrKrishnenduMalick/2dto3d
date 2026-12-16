# SmartDepth3D Research Studio

SmartDepth3D is a research-focused implementation for monocular 2D-to-stereoscopic conversion. The Gradio entry point is intentionally limited to academic experimentation and data collection. Commercial timeline/editor UI is not part of this application.

## Research workflow

1. **Load input and backend** — upload an image or video and explicitly select the depth backend. The interface shows whether a real depth network or heuristic pseudo-depth is active.
2. **Run pipeline stages** — inspect original input, intermediate depth maps, disparity, stereo views, hole mask and anaglyph. Compare stages and inspect measured pipeline metrics.
3. **Analyse equations and algorithms** — inspect the existing nine research graphs and their equations. Analytical curves are labelled as analytical; image/video-derived plots require processed data.
4. **Control parameters** — alter disparity, convergence, exponent, log/power blend and log strength. The disparity equation and production transfer function are sampled on a common domain and compared numerically.
5. **Run experiments** — use ablations and parameter sweeps on actual input frames. Temporal measurements require consecutive video frames.
6. **Export evidence** — download the selected graph's X/Y values as CSV and the graph as PNG. Existing graph workbooks, experiment archives and paper-oriented PDF export remain available where exposed by the Research UI.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860.

Optional development dependencies and tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
python tests/e2e_gradio_client.py
```

## Reproducibility and interpretation

- The core algorithms in `smartdepth3d/core/` are the source of execution behaviour. Research graphs reuse those functions or actual `StageResult` values.
- Each run must be interpreted with its configuration fingerprint, selected frame/input, depth backend, and environment.
- Analytical equation curves are not experimental image-quality measurements.
- Temporal stability is meaningful only for consecutive frames from a video. Synthetic EMA signals must remain explicitly labelled as demonstrations.
- MAE/RMSE between an independently evaluated mathematical expression and the production implementation verify numerical agreement for that equation; they do not establish visual depth accuracy or perceptual 3D quality.
- Pseudo-depth is a heuristic fallback, not a trained depth-estimation network. Do not report pseudo-depth runs as results from Depth Anything V2.
- Existing automated tests are software-validation evidence and do not replace evaluation on real inputs or ground-truth depth datasets.

## Project structure

- `smartdepth3d/core/` — depth estimation, refinement, disparity, stereo rendering, anaglyph and pipeline.
- `smartdepth3d/research/` — research UI, equations/graphs, experiments, metrics, X/Y data and exports.
- `smartdepth3d/dashboard/` — equation descriptions and parameter/graph dependencies reused by research views.
- `smartdepth3d/studio/` — backend controls and calibration utilities used by the shared engine; not exposed as a separate commercial editor in the research app.
- `smartdepth3d/editor/` — retained legacy commercial editor implementation; not imported by the research Gradio entry point.

The editor source is retained to avoid removing potentially reusable code. It is not part of the launched Research Studio workflow.

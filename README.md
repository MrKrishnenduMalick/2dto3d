# SmartDepth3D Research Studio

SmartDepth3D is a research-oriented implementation for monocular 2D-to-stereoscopic conversion. The Gradio application is designed for collecting reproducible algorithm and experiment data. The commercial timeline editor is not part of the research application.

## Research workflow

1. **Load data and backend** — upload an image or video and select the depth backend. Confirm whether a trained depth network or the heuristic pseudo-depth fallback is active.
2. **Run the pipeline** — inspect original input, depth stages, disparity, stereo views, hole masks and anaglyph output. Pipeline metrics are calculated from the actual StageResult.
3. **Explore graphs** — select one of the research graphs, adjust relevant parameters and update the plot. Analytical curves, processed-frame measurements, video measurements and synthetic demonstrations are labelled by source.
4. **Check equation/code agreement** — the disparity transfer has an independently evaluated equation-versus-production-function check with an overlay, error curve, MAE, RMSE and maximum absolute error. Other graph series are exported as plotted data but are not represented as independent parity checks unless an evaluator is explicitly implemented.
5. **Run experiments** — perform ablations and parameter sweeps against actual uploaded frames. Temporal measurements require consecutive video frames.
6. **Export evidence** — download graph coordinates as CSV, graph PNG, experiment metadata JSON, complete ablation archive, graph workbook, graph PNG archive and paper-oriented PDF report.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860.

Optional development checks:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
python tests/e2e_gradio_client.py
```

## Interpreting research output

- Core execution behaviour is defined in `smartdepth3d/core/`.
- Equations and graphs use the same configuration values as the pipeline where they are linked to production functions.
- Every exported result should be interpreted with its input name, frame index, backend, configuration fingerprint and environment.
- An analytical curve describes a mathematical function. It is not an image-quality measurement.
- A synthetic temporal signal is a demonstration only. It is not video evidence.
- Numerical equation/code agreement verifies implementation consistency for the checked equation; it does not establish depth accuracy or perceptual quality.
- Pseudo-depth is a heuristic fallback. It must not be reported as inference from a trained Depth Anything model.
- Automated tests validate software behaviour. They do not replace experiments on real images/videos or evaluation against ground-truth depth datasets.

## Project structure

- `smartdepth3d/core/` — depth estimation, refinement, disparity, stereo synthesis, anaglyph and pipeline.
- `smartdepth3d/research/` — Research Studio UI, graphs, experiment runner, metrics and exports.
- `smartdepth3d/dashboard/` — mathematical equation descriptions and graph dependency metadata reused by research tools.
- `smartdepth3d/studio/` — shared engine calibration and analysis utilities.
- `smartdepth3d/editor/` — legacy commercial editor source retained in the repository but not imported or exposed by the research Gradio application.

# SmartDepth3D Research Studio

SmartDepth3D is a research-oriented implementation for monocular 2D-to-stereoscopic conversion. The Gradio application supports pipeline inspection, graph generation, equation/implementation checks, ablations, parameter-sensitivity experiments, and evidence export. The commercial timeline editor is not part of the research application.

## For the research-paper reviewer

**Start here:** [Research Paper and Repository Crosswalk](docs/RESEARCH_PAPER_CROSSWALK.md). It maps paper topics to implementation files and experiment evidence, explains all nine graphs, gives the recorded experiment provenance, and highlights limitations that must be respected when interpreting results.

Recommended review order:

1. Research paper — problem, method, equations, and claims.
2. [Research Paper and Repository Crosswalk](docs/RESEARCH_PAPER_CROSSWALK.md) — paper-to-code/evidence map.
3. [Research dataset README](research_dataset/README.md) — published evidence inventory and provenance.
4. [Graph generation and interpretation guide](research_dataset/GRAPH_GENERATION_AND_INTERPRETATION.md) — graph axes, series, generation, and interpretation.
5. [Research notebook](notebooks/SmartDepth3D_Research_Experiments.ipynb) — experiment execution and exports.
6. Relevant implementation under `smartdepth3d/core/` and `smartdepth3d/research/`.

The graph numbers in the repository are not necessarily the figure numbers in the paper. Use the paper's own numbering when cross-referencing it.

## Research workflow

1. **Load data and backend** — upload an image or video and select the depth backend. Confirm whether a trained depth network or the heuristic pseudo-depth fallback is active.
2. **Run the pipeline** — inspect original input, depth stages, disparity, stereo views, hole masks and anaglyph output. Pipeline metrics are calculated from the actual StageResult.
3. **Explore graphs** — select one of the research graphs, adjust relevant parameters and update the plot. Analytical curves, processed-frame measurements, video measurements and synthetic demonstrations are labelled by source.
4. **Check equation/code agreement** — the disparity transfer has an independently evaluated equation-versus-production-function check with an overlay, error curve, MAE, RMSE and maximum absolute error. Other graph series are exported as plotted data but are not represented as independent parity checks unless an evaluator is explicitly implemented.
5. **Run experiments** — perform ablations and parameter sweeps against actual uploaded frames. Ablations require the `complete_smartdepth3d` reference variant; it is always run first. Temporal measurements require consecutive video frames. The anaglyph pixel-MAE comparison is only a difference from that reference output, not ground-truth accuracy or perceptual quality.
6. **Export evidence** — download selected graph coordinates as CSV, graph PNG and metadata JSON; export all graph data to an XLSX workbook (one sheet per graph plus configuration metadata); export all graph PNGs as a ZIP; and generate a paper-oriented PDF graph report. Ablation runs also produce per-variant configurations, metrics, stage images, NPZ depth arrays, summary CSV/JSON, metadata and a comparison grid.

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
- Ablation `pixel_mae_vs_complete_anaglyph` measures pixel-wise output difference from the complete configuration; it is not a quality score.
- The current evidence does not provide metric ground-truth depth or PSNR/SSIM results.

## Project structure

- `smartdepth3d/core/` — depth estimation, refinement, disparity, stereo synthesis, anaglyph and pipeline.
- `smartdepth3d/research/` — Research Studio UI, graphs, experiment runner, metrics and exports.
- `smartdepth3d/dashboard/` — mathematical equation descriptions and graph dependency metadata reused by research tools.
- `smartdepth3d/studio/` — shared engine calibration and analysis utilities.
- `smartdepth3d/editor/` — legacy commercial editor source retained in the repository but not imported or exposed by the research Gradio application.

## Evidence integrity

See [research_dataset/README.md](research_dataset/README.md) and [SOURCE_ARCHIVE_PROVENANCE.md](research_dataset/SOURCE_ARCHIVE_PROVENANCE.md) for the exact published files, source provenance, checksums, and outstanding archive items. Do not treat an item listed in the original source ZIP as published unless it is visible in the GitHub repository.

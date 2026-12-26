# SmartDepth3D — Professor's Execution and Research Reproduction Guide

This guide documents only the execution paths and research workflow already present in this repository. It does not introduce a new pipeline, substitute model, or additional experiment.

## 1. Choose the intended review path

There are two existing ways to work with this repository:

- **Run the Research Studio application locally** to inspect the application and use its interactive research interface.
- **Run the research experiment notebook in Google Colab** to reproduce the video-driven research workflow and export experiment evidence.

The Colab research notebook is the appropriate path for reproducing the recorded video experiments, ablations, parameter sensitivity runs, graph exports, and numerical datasets.

## 2. Run the Research Studio locally

### Requirements

Use Python and the dependencies already declared by the repository in `requirements.txt`. FFmpeg may be required by video workflows.

### Commands

From a terminal:

```bash
git clone https://github.com/MrKrishnenduMalick/2dto3d.git
cd 2dto3d
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\\Scripts\\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the repository requirements and start the application:

```bash
pip install -r requirements.txt
python app.py
```

Open the local address printed by Gradio; the default is:

```text
http://127.0.0.1:7860
```

The current `app.py` builds the **SmartDepth3D Research Studio** interface. It is not the commercial timeline editor.

## 3. Reproduce the video-driven research experiments in Google Colab

Open the existing notebook:

`notebooks/SmartDepth3D_Research_Experiments.ipynb`

Open it in Google Colab, select a GPU runtime when available, and run the notebook cells from top to bottom.

The notebook itself:
1. Clones or updates this repository in `/content/2dto3d`.
2. Installs the repository's `requirements-colab.txt`.
3. Prints the commit, Python, OpenCV, PyTorch, CUDA and GPU information.
4. Requests at least one original video upload. Still images are optional supplementary inputs.
5. Configures the requested model as `depth-anything-v2-small` and the `da2` backend.
6. Stops with an error if the real DA2 model did not load; it does not allow the pseudo-depth fallback to be reported as DA2 inference.
7. Processes video frames consecutively (up to 120 frames per video by default).
8. Runs the repository's ablation and parameter-sensitivity experiment functions on the processed results.
9. Exports graph, numerical, image, metadata and experiment evidence under `/content/SmartDepth3D_Research_Results`.

**Important:** Run the notebook cells in order. The ablation and parameter-sensitivity sections depend on the successful video-processing section and its retained consecutive frame sequence. If an earlier cell fails, do not continue and interpret later outputs as a complete run.

### Input data

- Upload at least one supported original video: `.mp4`, `.mov`, `.avi`, `.mkv`, or `.m4v`.
- Optional supplementary images may use `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp`.
- Temporal measurements require consecutive video frames. Still images alone do not provide temporal evidence.

### Research outputs described by the notebook

The notebook writes its results to `/content/SmartDepth3D_Research_Results`. Depending on successful execution, the outputs include:

- Image and video pipeline-stage exports.
- `video_frame_metrics.csv` and temporal metrics.
- Ablation summaries and per-variant evidence.
- Parameter-sensitivity outputs, configurations and graph exports.
- Research graph PNGs and native X/Y data.
- Equation snapshots and equation-versus-production checks.
- Experiment metadata, input hashes and manifests.
- Consolidated workbook and downloadable result archive.

The notebook includes download/export cells at the end. Use those cells to retrieve the generated results from the Colab runtime before it expires.

## 4. Existing single-package Colab application launcher

The repository also contains `README_COLAB.md` and `launch_colab.sh` for launching the application from the complete `SmartDepth3D_Final.zip` package in Colab. This is an application-launch route, not a replacement for the video-driven research notebook above.

The documented sequence is:

1. Open a new Google Colab notebook and select a GPU runtime.
2. Upload the complete `SmartDepth3D_Final.zip` using `google.colab.files.upload()`.
3. Extract and launch it using the existing launcher:

```bash
!unzip -q SmartDepth3D_Final.zip -d /content/SmartDepth3D
%cd /content/SmartDepth3D
!bash launch_colab.sh
```

4. Open the Gradio public URL printed by the running cell.

The launcher installs FFmpeg if needed, installs `requirements-colab.txt`, reports CUDA availability and starts `app.py` with the research application.

## 5. Run the existing software tests

After installing the project requirements (and development requirements), run:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The repository README also documents the Gradio client end-to-end check:

```bash
python tests/e2e_gradio_client.py
```

Tests check software behaviour. They do not establish metric depth accuracy or perceptual quality.

## 6. How to read and verify the research evidence

Use these existing repository documents alongside the paper:

1. `docs/RESEARCH_PAPER_CROSSWALK.md` — maps paper topics to code and evidence.
2. `research_dataset/README.md` — lists evidence currently published in GitHub.
3. `research_dataset/GRAPH_GENERATION_AND_INTERPRETATION.md` — explains graph axes, series, generation and interpretation.
4. `research_dataset/SOURCE_ARCHIVE_PROVENANCE.md` — records source archive provenance.

The graph names/numbers in the repository are not necessarily the figure numbers used in the paper. Cross-reference using the paper's own figure numbering.

## 7. Scientific interpretation limits

- Depth output is relative depth, not metric ground-truth depth.
- The pseudo-depth fallback is heuristic and must not be described as learned Depth Anything inference.
- The research notebook explicitly stops if the DA2 backend is not active.
- Temporal measurements require consecutive video frames.
- Ablation `pixel_mae_vs_complete_anaglyph` is a pixel-difference measure against the complete configuration, not a quality or perceptual score.
- Equation/implementation agreement checks consistency for the checked equation; it does not prove depth accuracy.
- Interpolated graph points are not additional algorithm measurements.
- Do not claim PSNR, SSIM, ground-truth depth error, FPS, human comfort, or perceptual superiority unless a suitable measurement protocol and results are actually provided.
- The parameter sensitivity study measures effects of bounded parameter changes; it is not a global optimisation procedure.

## 8. Reproducibility record

For a new run, retain the notebook's generated metadata and manifest with the outputs. They record the repository commit, software/runtime information, input file hashes, model/backend and experiment configuration. These records allow the run to be distinguished from previously published evidence.

**Do not assume that a new run reproduces the previously recorded results exactly.** Use the recorded commit, input video, backend, device and configuration when comparing runs.

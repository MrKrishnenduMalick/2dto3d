# SmartDepth3D — Research Paper and Repository Crosswalk

This guide is the entry point for an academic reviewer. It explains where to find the implementation, numerical evidence, graph explanations, and experiment provenance, and how those materials relate to the SmartDepth3D research paper.

> **Important:** Use the exact terminology, equations, parameter values, and claims in the submitted paper. This repository guide explains the available implementation and evidence; it does not replace the paper or introduce new experimental claims.

## 1. Recommended reading order

1. Read the research paper to understand the problem statement, proposed method, equations, and claimed contributions.
2. Read the root [README](../README.md) for the software architecture and how to run the application.
3. Read [research_dataset/README.md](../research_dataset/README.md) for the published evidence inventory and provenance warnings.
4. Read [GRAPH_GENERATION_AND_INTERPRETATION.md](../research_dataset/GRAPH_GENERATION_AND_INTERPRETATION.md) before interpreting any plot.
5. Inspect the graph images and their numerical coordinates, then inspect the experiment metadata and summary tables.
6. Open the research notebook to understand the experiment execution and export workflow.

## 2. Paper-to-repository evidence map

| Research-paper topic | Repository location | What the reviewer can verify |
|---|---|---|
| System overview / proposed pipeline | `smartdepth3d/core/` | Implementation of the depth, refinement, disparity, stereo synthesis, anaglyph, and pipeline stages |
| Configuration and parameter definitions | `smartdepth3d/config.py`, `config.yaml`, `experiment_metadata.json` | Parameter values used by the recorded experiment |
| Depth-to-disparity formulation | `smartdepth3d/core/disparity.py`; Graphs 1–3; `disparity_equation_verification.json` | Transfer-curve behaviour and the checked equation-versus-production-function comparison |
| Refinement and spatial weighting | `smartdepth3d/core/refiner.py`, `smartdepth3d/core/stereo.py`; Graphs 4–5 | Implemented kernels and splat-weight behaviour |
| Processed depth/disparity behaviour | Graphs 6–8; native X–Y export when published | Histograms and foreground-enhancement curves generated from processed arrays |
| Temporal stabilisation | Graph 9; `video_frame_metrics.csv` when published | Temporal signal behaviour; confirm whether the plotted series are real consecutive-frame measurements or an analytical demonstration |
| Ablation study | `ablation_summary.csv` | Exported measurements for the listed pipeline variants |
| Parameter sensitivity | `parameter_impact_vs_baseline.csv` | One-parameter-at-a-time deltas against the baseline |
| Demonstration examples | `algorithm_demonstration_manifest.csv` and associated frame images when published | Which sampled frames and pipeline stages were exported |
| Reproducibility and input provenance | `experiment_metadata.json`, `SOURCE_ARCHIVE_PROVENANCE.md` | Run timestamp, input identity, backend, device, configuration, source commit, and checksums |
| Experiment execution | `notebooks/SmartDepth3D_Research_Experiments.ipynb` | Notebook workflow used to run and export the research evidence |

The paper's own section and equation numbers should be added to this table only after checking the final submitted paper. Do not assume that graph number and paper figure number are identical.

## 3. Nine-graph guide

The graph inventory is in [graph_inventory.csv](../research_dataset/graph_inventory.csv). The detailed axes, series, generation process, and limitations are in [GRAPH_GENERATION_AND_INTERPRETATION.md](../research_dataset/GRAPH_GENERATION_AND_INTERPRETATION.md).

| Graph | Subject | Evidence class | Main interpretation |
|---:|---|---|---|
| 1 | Depth-to-disparity: linear vs non-linear | Analytical/configuration | Shows the configured depth-to-parallax transfer |
| 2 | Disparity exponent comparison | Analytical/configuration | Shows how exponent changes the transfer curve |
| 3 | Convergence adjustment | Analytical/configuration | Shows how convergence shifts the zero-parallax reference |
| 4 | Gaussian kernels and splat taps | Analytical/configuration | Shows filter and spatial-weight shapes |
| 5 | Splat weight function | Analytical/configuration | Shows soft-splat weighting and coverage behaviour |
| 6 | Depth histogram | Processed-frame | Compares depth distributions at pipeline stages |
| 7 | Disparity histogram | Processed-frame | Summarises the generated disparity distribution |
| 8 | Foreground enhancement | Mixed: analytical transfer and processed-frame distributions | Shows the enhancement mapping and before/after distributions |
| 9 | Temporal stabilisation | Video/temporal or synthetic analytical demonstration | Must be interpreted using the actual series provenance |

Graphs 1–5 are not independent measurements of scene depth. Graphs 6–8 use processed-frame arrays. Graph 9 requires special attention: real temporal evidence requires consecutive-frame signals; a synthetic analytical demonstration must not be presented as measured video performance.

## 4. Recorded experiment at a glance

The supplied metadata records the following for the baseline run:

- Input video: `vid1.mp4`
- Input dimensions and rate: 1920 × 1080 at 30 FPS
- Video sample: 120 consecutive frames
- Requested depth model: `depth-anything-v2-small`
- Actual baseline backend recorded: `da2`
- Compute device: CUDA
- Source code commit recorded in metadata: `1cafd9dc69872b7ceb3fe1363682e24718a5caaf`
- Run timestamp: `2026-12-23T16:07:18Z`

The recorded depth is relative depth, not metric distance. The ablation/parameter-sensitivity runs use short samples of up to five frames, rather than the complete 120-frame baseline sequence.

## 5. Important limitations and items requiring explicit disclosure

These are not optional footnotes; they affect what can scientifically be concluded from the supplied results.

1. **No metric ground-truth depth:** the current evidence does not establish metric depth accuracy.
2. **No PSNR/SSIM evidence:** the supplied image-metrics export is empty; do not report PSNR or SSIM values.
3. **Anaglyph pixel MAE:** this is a pixel-wise difference from the complete/reference anaglyph, not a perceptual-quality score or depth-accuracy metric.
4. **Backend provenance mismatch:** the baseline metadata records `da2`, while the ablation CSV labels its backend as `external`. Preserve and disclose this mismatch until independently resolved.
5. **No-hole-filling ablation anomaly:** the no-hole-filling row reports the same hole fractions and zero pixel MAE as the complete output. Verify this before making any claim about the effect of hole filling.
6. **Temporal evidence:** do not call a synthetic signal a real-video measurement. Verify the Graph 9 source series.
7. **Parameter search scope:** parameter sensitivity is one-parameter-at-a-time, not a global optimisation or proof of an optimal setting.
8. **Model request vs actual backend:** report the actual backend from metadata, not only the requested model label.

## 6. How to reproduce and cross-check

- Check out the source commit recorded in `experiment_metadata.json` when reproducing the exact recorded code state.
- Follow the instructions in the research notebook and ensure the learned depth backend actually loads. Do not accept a heuristic pseudo-depth fallback as evidence of learned-model inference.
- Compare the active configuration with the metadata snapshot before running.
- For each figure, compare the PNG with its corresponding native X–Y series and graph inventory entry.
- For equation/code consistency, inspect the 501-point disparity comparison and its summary metrics.
- For ablations, check the complete configuration reference and inspect each variant's exported measurements before drawing conclusions.

## 7. Publication status

The repository contains implementation code and a selected set of numerical summaries and provenance documents. The complete large numerical archive and all graph image files are not yet confirmed as committed to GitHub. See [research_dataset/README.md](../research_dataset/README.md) for the exact current inventory and remaining publication items.

A reviewer should not assume that a file mentioned in the original source archive is already available in this repository. Only files visible in the GitHub directory are published.

## 8. Suggested viva explanation

- **Why are there analytical graphs?** They explain the mathematical response of configured functions and parameter changes; they are not presented as accuracy measurements.
- **How are the graph coordinates obtained?** The graph functions expose the plotted arrays, and the graph-data exporter writes the finite X/Y pairs into tables.
- **What does equation verification establish?** It checks numerical agreement between a selected equation and its production implementation, not correctness of estimated scene depth.
- **What is the role of the video experiment?** It provides processed-frame and temporal evidence from the recorded input sequence, subject to the backend and sampling provenance in metadata.
- **What is still needed for a stronger accuracy claim?** A suitable ground-truth depth benchmark and a clearly defined evaluation protocol; those are not supplied by the current evidence archive.

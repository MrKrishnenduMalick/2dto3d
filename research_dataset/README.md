# SmartDepth3D Research Dataset

This directory contains selected numerical evidence and documentation exported from the SmartDepth3D research experiment.

## Published files

| File | Contents |
|---|---|
| `ablation_summary.csv` | Eight pipeline variants and their exported measurements |
| `mathematical_verification.csv` | Seven equation/implementation consistency checks |
| `algorithm_demonstration_manifest.csv` | Four sampled frames and the pipeline stages exported for each |
| `GRAPH_GENERATION_AND_INTERPRETATION.md` | Detailed explanation of all nine graphs, axes, series, data sources, formulas/workflow, and interpretation limits |
| `graph_inventory.csv` | Graph names, native row counts, series counts, image filenames, and source classes |
| `experiment_metadata.json` | Run provenance and full active configuration snapshot |

## Graph generation: what is included and where the code lives

The graph guide explains each of the nine plots. The graph code is in:
- `smartdepth3d/research/graphs.py` — creates the figures and exposes the plotted arrays.
- `smartdepth3d/research/graph_data.py` — exports the plotted X/Y coordinates and Excel/PNG packages.
- `smartdepth3d/research/experiments.py` — runs ablations and parameter sweeps.
- `notebooks/SmartDepth3D_Research_Experiments.ipynb` — runs the experiment and exports the evidence.

The graph inventory distinguishes analytical/configuration plots (graphs 1–5) from processed-frame/video plots (graphs 6–9). They must not all be described as independent ground-truth measurements.

## Experiment provenance

The metadata records:
- Input: `vid1.mp4`
- 120 consecutive frames, 1920 × 1080, 30 FPS
- Requested model: Depth Anything V2 Small
- Actual baseline backend: `da2`
- Device: CUDA
- Source repository commit: `1cafd9dc69872b7ceb3fe1363682e24718a5caaf`

The ablation table itself labels its backend as `external`. This differs from the baseline metadata and is intentionally retained rather than silently reconciled.

## Reading the evidence carefully

- Mathematical checks validate consistency between selected equations and implementation; they do not establish depth accuracy or perceptual quality.
- The four demonstration frames are actual pipeline exports. Depth is relative, not metric distance.
- Ablation and parameter results are based on the experiment's selected five-frame samples, not the complete 120-frame baseline sequence.
- The no-hole-filling ablation reports the same hole fractions and zero pixel MAE as the complete output. This anomaly requires investigation before claiming hole filling is unnecessary.
- No PSNR/SSIM result is provided; do not infer these metrics.

## Reproduction

Open [the SmartDepth3D research notebook](../notebooks/SmartDepth3D_Research_Experiments.ipynb). Use the experiment's saved configuration and metadata when reproducing results. The notebook's graph outputs are generated from the repository's graph functions and actual pipeline results; the guide explains the evidence class and construction of each graph.

## Remaining archive files

The original ZIP also contains native and dense graph-coordinate exports, the 501-point equation comparison, per-frame metrics, parameter-sweep graph overlays, graph PNGs, and an XLSX workbook. Those large/remaining exports are not all included in this Git directory yet. The 403 MB combined `graph_xy_datasets.csv` should not be committed as a normal Git blob; use Git LFS or a versioned GitHub Release. Until those raw coordinate and sweep files are added, this is a documented partial publication, not the complete experiment archive.

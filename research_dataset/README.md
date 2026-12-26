# SmartDepth3D Research Dataset

This directory contains selected numerical evidence and documentation exported from the SmartDepth3D research experiment.

## Published files

| File | Contents |
|---|---|
| `ablation_summary.csv` | Eight pipeline variants and their exported measurements |
| `mathematical_verification.csv` | Seven equation/implementation consistency checks |
| `mathematical_verification.json` | Full numerical verification metrics for all seven checks |
| `algorithm_demonstration_manifest.csv` | Four sampled frames and the pipeline stages exported for each |
| `GRAPH_GENERATION_AND_INTERPRETATION.md` | Detailed explanation of all nine graphs, axes, series, data sources, formulas/workflow, and interpretation limits |
| `graph_inventory.csv` | Graph names, native row counts, series counts, image filenames, and source classes |
| `experiment_metadata.json` | Run provenance and active configuration snapshot |
| `disparity_equation_verification.json` | 501-point disparity equation/implementation comparison summary |
| `parameter_impact_vs_baseline.csv` | Parameter-sensitivity numerical deltas against the baseline configuration |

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

## Remaining numerical archive files

The original ZIP also contains:
- `07_research_graphs/all_graphs_native_xy.csv` (about 840 KB)
- `07_research_graphs/all_graphs_dense_201_xy.csv` (about 1.06 MB)
- `07_research_graphs/disparity_equation_vs_algorithm_501_points.csv` (about 33 KB)
- `video_frame_metrics.csv` (about 25 KB)
- `research_summary.xlsx` (about 901 KB)
- many per-parameter graph-comparison CSVs and per-value graph exports
- a combined `graph_xy_datasets.csv` of about 403 MB.

These files are still not all committed to this Git directory. The 403 MB combined CSV should not be committed as a normal Git blob; use Git LFS or a versioned GitHub Release. This remains a partial publication until the native X–Y data and remaining sweep exports are added.


## Source archive and integrity

The expanded source archive used for this dataset is documented in [SOURCE_ARCHIVE_PROVENANCE.md](SOURCE_ARCHIVE_PROVENANCE.md). It records the source ZIP's SHA-256 and exact SHA-256 checksums for key numerical exports. This lets a reviewer distinguish archive compression from data alteration and verify the extracted core files byte-for-byte.

The source ZIP is 70.75 MiB. Its `graph_xy_datasets.csv` entry is 403,192,580 bytes when extracted and 38,310,017 bytes compressed inside the ZIP. The larger number is the uncompressed size of that one CSV, not the compressed archive size.

**Compression policy:** use lossless ZIP compression. Do not downsample graph coordinates, round values, interpolate points, or relabel analytical curves as measurements from the input video. The graph inventory and experiment metadata determine whether a series is analytical/configuration-based or derived from processed video frames.

**Publication status:** provenance and checksum documentation have been added. The full 70.75 MiB archive and all 2,949 source entries are not yet stored in this Git directory; this repository therefore remains a partial publication of the full source archive.

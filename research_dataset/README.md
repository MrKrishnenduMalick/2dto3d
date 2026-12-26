# SmartDepth3D Research Dataset

This directory contains selected numerical evidence and documentation exported from the SmartDepth3D research experiment. It is intended to let a reviewer trace figures and numerical claims back to their data source and implementation.

**Reviewer entry point:** [Research Paper and Repository Crosswalk](../docs/RESEARCH_PAPER_CROSSWALK.md).

## Files currently published in this directory

| File | Contents |
|---|---|
| `README.md` | This evidence inventory and interpretation notes |
| `GRAPH_GENERATION_AND_INTERPRETATION.md` | Detailed explanation of all nine graphs, axes, series, data sources, formulas/workflow, and interpretation limits |
| `SOURCE_ARCHIVE_PROVENANCE.md` | Source archive provenance and checksum information |
| `ablation_summary.csv` | Eight pipeline variants and their exported measurements |
| `algorithm_demonstration_manifest.csv` | Four sampled frames and pipeline stages exported for each |
| `disparity_equation_verification.json` | 501-point disparity equation/implementation comparison summary |
| `experiment_metadata.json` | Run provenance and active configuration snapshot |
| `graph_inventory.csv` | Graph names, native row counts, series counts, image filenames, and source classes |
| `mathematical_verification.csv` | Seven equation/implementation consistency checks |
| `mathematical_verification.json` | Full numerical verification metrics for all seven checks |
| `parameter_impact_vs_baseline.csv` | Parameter-sensitivity numerical deltas against the baseline configuration |

Only files visible in this GitHub directory are considered published. The original source archive contains additional exports that are not yet confirmed as committed here.

## Graph generation: implementation and evidence

The graph code is in:
- `smartdepth3d/research/graphs.py` — creates figures and exposes plotted arrays.
- `smartdepth3d/research/graph_data.py` — exports plotted X/Y coordinates and Excel/PNG packages.
- `smartdepth3d/research/experiments.py` — runs ablations and parameter sweeps.
- `notebooks/SmartDepth3D_Research_Experiments.ipynb` — runs the experiment and exports evidence.

The graph inventory distinguishes analytical/configuration plots (Graphs 1–5) from processed-frame/video plots (Graphs 6–9). These are not nine independent ground-truth measurements. See [GRAPH_GENERATION_AND_INTERPRETATION.md](GRAPH_GENERATION_AND_INTERPRETATION.md) for the complete graph-by-graph explanation.

## Experiment provenance

The supplied metadata records:
- Input: `vid1.mp4`
- 120 consecutive frames, 1920 × 1080, 30 FPS
- Requested model: `depth-anything-v2-small`
- Actual baseline backend: `da2`
- Device: CUDA
- Source repository commit: `1cafd9dc69872b7ceb3fe1363682e24718a5caaf`
- Run timestamp: `2026-12-23T16:07:18Z`

The ablation table labels its backend as `external`. This differs from the baseline metadata and is retained as recorded; it has not been silently reconciled.

## Reading the evidence correctly

- Mathematical checks validate consistency between selected equations and implementation; they do not establish depth accuracy or perceptual quality.
- The four demonstration frames are actual pipeline exports. Depth is relative, not metric distance.
- Ablation and parameter results are based on selected five-frame samples, not the complete 120-frame baseline sequence.
- The no-hole-filling ablation reports the same hole fractions and zero pixel MAE as the complete output. Independently verify this anomaly before claiming hole filling is unnecessary.
- No PSNR/SSIM result is provided; do not infer these metrics.
- Anaglyph pixel MAE is a pixel-wise difference from the complete/reference output, not a perceptual-quality score or depth-accuracy metric.
- Graph 9 must be checked for real consecutive-frame signals versus a synthetic analytical demonstration before making temporal-performance claims.

## Reproduction

Open [the SmartDepth3D research notebook](../notebooks/SmartDepth3D_Research_Experiments.ipynb). Use the saved configuration and metadata when reproducing results. Ensure the learned depth backend actually loads; do not treat a heuristic pseudo-depth fallback as learned-model inference.

For the exact recorded code state, check out the source commit identified in `experiment_metadata.json`. Compare the active configuration with the metadata snapshot before running. For each figure, compare its image, graph inventory entry, and corresponding numerical X/Y export.

## Additional source-archive exports not yet confirmed in this Git directory

The original source archive includes additional numerical and visual outputs, including:
- `all_graphs_native_xy.csv` (about 840 KB)
- `all_graphs_dense_201_xy.csv` (about 1.06 MB)
- `disparity_equation_vs_algorithm_501_points.csv` (about 33 KB)
- `video_frame_metrics.csv` (about 25 KB)
- `research_summary.xlsx` (about 901 KB)
- per-parameter graph-comparison CSVs and per-value graph exports
- graph PNGs, including the nine main research plots
- a combined `graph_xy_datasets.csv` of about 403 MB uncompressed

These are not listed above as published files because they are not currently confirmed in this directory. The large combined CSV should not be committed as a normal Git blob; use Git LFS or a versioned GitHub Release. A split archive can be transferred in parts, but the parts must be reconstructed before being used as the original compressed file.

## Source archive and integrity

The source archive used for this dataset is documented in [SOURCE_ARCHIVE_PROVENANCE.md](SOURCE_ARCHIVE_PROVENANCE.md). It records source provenance and checksums for key numerical exports, allowing a reviewer to distinguish archive compression from data alteration and verify extracted files byte-for-byte.

**Compression policy:** use lossless compression. Do not downsample graph coordinates, round values, interpolate points, or relabel analytical curves as measurements from the input video. The graph inventory and experiment metadata determine whether a series is analytical/configuration-based or derived from processed video frames.

**Publication status:** this repository contains the implementation, selected numerical summaries, and provenance/interpretation documentation. It is not yet a complete mirror of the full source archive. Do not describe it as containing all 2,949 source entries or all graph exports until those files have actually been committed.

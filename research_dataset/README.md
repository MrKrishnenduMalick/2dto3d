# SmartDepth3D Research Dataset

This directory contains selected numerical evidence exported by the SmartDepth3D research experiment.

## Published files

| File | Contents |
|---|---|
| `ablation_summary.csv` | Eight pipeline variants and their exported measurements |
| `mathematical_verification.csv` | Seven equation/implementation consistency checks |
| `algorithm_demonstration_manifest.csv` | Four sampled frames and the pipeline stages exported for each |

## Experiment provenance

The source archive is `SmartDepth3D_Research_Results.zip`, generated from the research notebook in this repository. Its metadata records:
- Input: `vid1.mp4`
- 120 consecutive frames, 1920 × 1080, 30 FPS
- Requested model: Depth Anything V2 Small
- Actual baseline backend: `da2`
- Device: CUDA
- Source repository commit: `1cafd9dc69872b7ceb3fe1363682e24718a5caaf`

The ablation table itself labels its backend as `external`. This differs from the baseline metadata and is intentionally retained rather than silently reconciled.

## Reading the evidence carefully

- The mathematical checks validate consistency between selected equations and implementation; they do not establish depth accuracy or perceptual quality.
- The four demonstration frames are actual pipeline exports. Depth is relative, not metric distance.
- Ablation and parameter results are based on the experiment's selected five-frame samples, not the complete 120-frame baseline sequence.
- The no-hole-filling ablation reports the same hole fractions and zero pixel MAE as the complete output. This anomaly requires investigation before claiming hole filling is unnecessary.
- No PSNR/SSIM result is provided; do not infer these metrics.

## Reproduction

Open [the SmartDepth3D research notebook](../notebooks/SmartDepth3D_Research_Experiments.ipynb). Use the experiment's saved configuration and metadata when reproducing results.

## Archive completeness

This commit publishes the three compact CSV evidence files listed above. The original ZIP also contains larger frame-level metrics, parameter-sweep graph-coordinate files, configuration JSON files, images, and an XLSX summary. Those files are **not yet included** in this Git directory. They should be added in a follow-up using Git LFS or a versioned GitHub Release for large assets. The dataset should therefore be treated as a partial publication, not the complete experiment archive.

# SmartDepth3D Video-Driven Research Experiments (Google Colab)

Open `notebooks/SmartDepth3D_Research_Experiments.ipynb` in Google Colab, select a GPU runtime, and run cells top-to-bottom. Upload at least one original video; 3–5 varied images are optional supplementary inputs.

The notebook downloads this repository, installs `requirements-colab.txt`, loads the actual shared `SmartDepthPipeline`, and verifies that Depth Anything V2 Small is the active learned estimator. It stops if the backend falls back to pseudo-depth.

## Evidence collected

- Consecutive video-frame processing (default cap: 120 frames per video).
- Raw, refined, normalized, foreground-enhanced and final depth maps.
- Disparity, left/right shifts, pre-fill views, hole masks, final eye views and anaglyphs.
- Numeric stage arrays in compressed NPZ files.
- Per-frame processing timings, hole coverage, disparity/parallax diagnostics and temporal flicker measurements.
- Controlled ablations using shared precomputed raw depth maps.
- Parameter sensitivity runs for bounded numeric algorithm parameters. Each tested setting reprocesses the same consecutive frames and exports its configuration/fingerprint, frame-level metrics, temporal metrics, numeric stage arrays, all nine Research Studio graph PNGs and the corresponding native X/Y CSV data.
- Per-parameter baseline-versus-variant comparisons: active equation snapshots and text diffs, equation-versus-production checks for disparity/Gaussian splat kernel/depth splat weighting, dependency/effect manifests, graph overlays, baseline/changed native graph data, and side-by-side final-depth/disparity/left-eye/right-eye/anaglyph images with pixel-difference maps and numerical image-difference summaries.
- Baseline nine-graph export, dense/native XY exports, independent disparity equation parity check, system metadata, input hashes and experiment manifest.
- Consolidated Excel workbook and downloadable ZIP.

The parameter sensitivity study tests bounded low, baseline and high settings where distinct values are available. It is intended to show measured parameter effects, not to identify a globally optimal or perceptually superior configuration. Parameters that do not feed a given graph or rendered image are explicitly identified through the repository dependency map; unchanged outputs are not described as improvements. It can be computationally intensive; the default sensitivity sequence uses up to five consecutive frames for each setting.

## Scientific safeguards

- The notebook records the actual model backend and stops if Depth Anything V2 did not load.
- Ablations and parameter variants reuse cached raw depth maps from the same input frames, isolating downstream changes.
- Temporal metrics require consecutive video frames.
- Relative depth is not metric ground truth.
- Pixel MAE between generated anaglyphs is a difference measure, not depth accuracy or perceptual quality.
- Interpolated graph points are not treated as new algorithm measurements.
- No FPS, GPU throughput, PSNR, SSIM, ground-truth depth error or human comfort claim is made unless that measurement is explicitly collected using a suitable protocol.

The notebook has not been executed in your personal Colab runtime. Run it with your original video and upload the resulting `SmartDepth3D_Research_Results.zip` here for research-paper revision.

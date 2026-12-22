# SmartDepth3D Automated Research Experiments (Google Colab)

Open notebooks/SmartDepth3D_Research_Experiments.ipynb in Google Colab. Select a GPU runtime, run cells top-to-bottom, and upload 3–5 varied original images plus a short original video when prompted. The notebook downloads this repository, installs requirements-colab.txt, loads the actual SmartDepthPipeline, runs Depth Anything V2 Small, exports intermediate maps and stereo views, processes consecutive video frames, runs the repository ablation runner and parameter sweeps, records timing/system/config/input hashes, and downloads SmartDepth3D_Research_Results.zip.

Scientific safeguards:
- The notebook checks that the loaded backend is actually Depth Anything V2 (DA2); it stops if the estimator falls back to pseudo-depth.
- Ablations share precomputed raw depth maps so downstream variants use the same estimator output.
- Temporal metrics use consecutive frames. Default video cap is 120 frames and can be increased if Colab resources allow.
- Relative depth is not metric ground truth. Pixel MAE between generated anaglyphs is not depth accuracy or perceptual quality. Benchmark accuracy requires compatible ground-truth depth labels.
- The research video sample does not remux audio.

The ZIP includes per-image stage visualizations and NPZ arrays, selected video frames and anaglyph sample, frame timing CSV, temporal metrics, ablation results, parameter sweeps, system information, experiment manifest and an Excel workbook. First run requires internet access to download dependencies and model weights. This notebook has not yet been executed in your personal Colab runtime; report any traceback for debugging.

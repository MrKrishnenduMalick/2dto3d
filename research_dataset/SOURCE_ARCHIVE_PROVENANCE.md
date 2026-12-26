# Research archive provenance and integrity

This record describes the exact source archive used for the expanded SmartDepth3D dataset publication.

## Source archive

- File: `SmartDepth3D_Research_Results(2).zip`
- Size: 74,185,330 bytes (70.75 MiB)
- SHA-256: `578edd2bd0456ebe82ca2e2b975cd22fdceb620b13af3e7e69c4e35bd9a5d105`
- Entries: 2,949
- Total uncompressed entry size: 561,727,844 bytes

## Why the 403 MB number appears

The archive contains `graph_xy_datasets.csv`, which is 403,192,580 bytes when extracted and 38,310,017 bytes inside the ZIP. This is ordinary lossless ZIP compression. The 403 MB figure is the uncompressed CSV size, not the size of the entire archive.

## Core file checksums

SHA-256 values below are calculated over the exact uncompressed bytes read from the source ZIP.

| Source archive path | Bytes | SHA-256 |
|---|---:|---|
| `graph_xy_datasets.csv` | 403192580 | `8af8f5ca80fcd5fcbadd50b9c1977278b2ba50c096b7c9657d02611d648078f2` |
| `07_research_graphs/all_graphs_native_xy.csv` | 840173 | `c89ae5908833c9d84a18e6fd3feda1f3a8b8b8daa47656cdbf79379fe81ae6fa` |
| `07_research_graphs/all_graphs_dense_201_xy.csv` | 1056354 | `a86994183acd6877d359672ad20af7b12904506d8ccd84333223c8a5633d3ade` |
| `07_research_graphs/disparity_equation_vs_algorithm_501_points.csv` | 33121 | `f084789915e9c13fb4603d465d99144e1cd8e26b50ee6cde9c11fff064b8fbf4` |
| `video_frame_metrics.csv` | 25024 | `98e420ecc53f8a40b8050eac6692c3deea642992d901986d3496c51088b69d07` |
| `research_summary.xlsx` | 901071 | `26c985572018989eef69b354a1b981fa202870a581f7be1eef5362604f319e81` |
| `ablation_summary.csv` | 2437 | `9c9b987f1da498d37bdcccc2eb31dd114a23e275e0665b95281758e7ef813d66` |
| `algorithm_demonstration_manifest.csv` | 766 | `0a527934b9f699527fec8f82ec846264142a0e85ed417cc5a418ed95342da553` |
| `experiment_metadata.json` | 2587 | `6287474a37af3e28147a2804b0e90341612b83253346ec1ff8166ca58f653de1` |
| `mathematical_verification.csv` | 1085 | `7a75223519fb4f4777977a7c8cc7253f168ad25667eea3aec07ec292fa5fc0a0` |
| `mathematical_verification.json` | 2153 | `9626bd2974616e4a82b84f60fc27e67fad119da4cf30b3b560d8c56f34b7ec3c` |
| `parameter_impact_vs_baseline.csv` | 8404 | `ba33e93ce3b764065026c14354486b898a373e6b55d329f85b43bd69e67b5edd` |

## Interpretation and audit notes

- The checksum proves byte identity against the named source archive; it does not prove that an experimental measurement is scientifically valid.
- Graph-coordinate files contain plotted X/Y values. The graph's source category must be read from the graph inventory and experiment documentation.
- Analytical/configuration plots must not be presented as direct measurements from the input video.
- Processed-frame/video plots must be traced to their corresponding pipeline outputs and frame metrics.
- Relative depth is not metric ground-truth depth. Mathematical agreement with an implementation is not a depth-accuracy benchmark.
- Lossless compression preserves all values. No downsampling, interpolation, rounding, synthetic point generation, or deletion is performed by compression.
- The full source archive contains 2,949 entries. This file publishes provenance and selected checksums; it is not a replacement for the complete archive or its per-entry manifest.

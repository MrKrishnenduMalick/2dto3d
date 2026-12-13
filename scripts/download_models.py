#!/usr/bin/env python3
"""Pre-download Depth Anything V2 weights:  python scripts/download_models.py [small|base|large ...]"""
import sys

from huggingface_hub import snapshot_download

for size in (sys.argv[1:] or ["small"]):
    repo = f"depth-anything/Depth-Anything-V2-{size.capitalize()}-hf"
    print("downloading", repo)
    print(" ->", snapshot_download(repo))

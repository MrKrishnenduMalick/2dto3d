#!/usr/bin/env bash
set -euo pipefail

# SmartDepth3D single-ZIP launcher for Google Colab.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -f app.py || ! -d smartdepth3d ]]; then
  echo "SmartDepth3D source files are incomplete. Extract the complete ZIP and retry."
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing FFmpeg..."
  apt-get -qq update
  apt-get -qq install -y ffmpeg
fi

python -m pip install --upgrade pip
# Preserve the PyTorch build already supplied by the active Colab runtime.
python -m pip install -r requirements-colab.txt

python - <<'PY'
try:
    import torch
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
except Exception as exc:
    print(f"PyTorch status: {exc}")
PY

exec python app.py --mode both --share --port 7860

# SmartDepth3D — single ZIP / Google Colab quick start

This is **one application package**, not a separate Colab edition. Upload the complete `SmartDepth3D_Final.zip` directly into a Google Colab runtime, extract it, and launch the same Python application with the command below.

## Run directly in Colab

1. Open a new Google Colab notebook and select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
2. Run this cell and select `SmartDepth3D_Final.zip` when the upload dialog appears:

```python
from google.colab import files
uploaded = files.upload()
```

3. Run this command cell (change the ZIP filename only if you renamed it):

```bash
!unzip -q SmartDepth3D_Final.zip -d /content/SmartDepth3D
%cd /content/SmartDepth3D
!bash launch_colab.sh
```

4. Keep the cell running and open the Gradio public URL printed in its output.
5. The application opens with exactly two modes: **3D Movie Editor** and **Research Studio**.

The launcher installs FFmpeg if needed, installs the dependencies listed in `requirements-colab.txt` while preserving Colab's preinstalled PyTorch, reports CUDA availability, and starts the unified application. It does not require a separate notebook file.

## Important notes

- Use a GPU runtime for neural depth estimation when available. CPU mode may be substantially slower.
- The first neural-model load may download model weights and requires internet access.
- Colab sessions are temporary. Download exported videos and save project files before disconnecting.
- This launcher is designed for Google Colab. It is not a Windows desktop installer.

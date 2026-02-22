# Local Image Upscaler (Streamlit + Real-ESRGAN NCNN)

A local-first image upscaler with:
- Default: Real-ESRGAN NCNN Vulkan executable (portable, no PyTorch required)
- Fallback: CPU resize (Lanczos/Bicubic)
- Optional future path: PyTorch engine behind optional extras

## First Run Checklist

1. Create and activate a virtual environment.
2. Install dependencies.
3. Place the Real-ESRGAN NCNN executable in `engines/realesrgan-ncnn/`.
4. Place NCNN model files in `models/realesrgan-ncnn/`.
5. Launch Streamlit.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional torch extras (not required for default flow):

```bash
pip install -e ".[torch]"
```

## Engine + Model Drop-In Contract

### Executable location

Place the executable in:
- Windows: `engines/realesrgan-ncnn/realesrgan-ncnn-vulkan.exe`
- macOS/Linux: `engines/realesrgan-ncnn/realesrgan-ncnn-vulkan`

### Model location

Place model files in:
- `models/realesrgan-ncnn/`

Expected model IDs in v1:
- `realesrgan-x4plus`
- `realesrgan-x4plus-anime`
- `realesrnet-x4plus` (optional)

Each model requires matching `.param` and `.bin` files, for example:
- `realesrgan-x4plus.param`
- `realesrgan-x4plus.bin`

Download binaries/models from the official Real-ESRGAN releases page.

## Run UI

```bash
streamlit run app/ui_streamlit.py
```

## Run CLI

```bash
python scripts/cli.py --input /path/to/image.png --engine auto --scale 4
```

Common CLI options:

```bash
python scripts/cli.py \
  --input /path/to/image.png \
  --engine ncnn \
  --model realesrgan-x4plus \
  --scale 8 \
  --scale8-mode two_pass \
  --tile-size 256 \
  --tta
```

## Output Naming

Outputs are written to `output/` as:
- `YYYYMMDD_HHMMSS__engine__model__scale.png`

## Scale Behavior

- `4x`: native NCNN run.
- `2x` in NCNN mode: `4x` then high-quality downscale to `2x`.
- `8x` in NCNN mode:
  - `two_pass`: `4x` then `4x` then downscale to `8x` (slow, higher quality)
  - `fast`: `4x` then resize to `8x` (faster, lower quality)

## Transparency

- PNG output is used by default.
- CPU path preserves transparency.
- NCNN output behavior depends on executable/model behavior; if alpha handling differs on your build, use CPU resize for strict alpha preservation.

## Troubleshooting

### Executable not found
- Confirm the binary is in `engines/realesrgan-ncnn/` or set an override path in the UI.

### Permission denied on macOS/Linux
- Ensure executable bit is set:
  ```bash
  chmod +x engines/realesrgan-ncnn/realesrgan-ncnn-vulkan
  ```

### Vulkan initialization failed
- This is common on older Intel iGPU or unsupported Vulkan stacks.
- Use CPU fallback (Lanczos/Bicubic).
- In UI, the app surfaces the exact process error and offers a CPU fallback button.

### Models not detected
- Confirm `.param` and `.bin` filenames exactly match allowed model IDs.
- Confirm files are under `models/realesrgan-ncnn/`.

## Project Layout

```text
README.md
pyproject.toml
app/
  __init__.py
  ui_streamlit.py
  settings.py
  logging_config.py
  core/
    __init__.py
    orchestrator.py
    models.py
    jobs.py
    image_io.py
  engines/
    __init__.py
    base.py
    cpu_resize.py
    realesrgan_ncnn.py
    realesrgan_torch.py
scripts/
  cli.py
models/
  .gitkeep
output/
  .gitkeep
engines_bin/
  .gitkeep
tests/
  test_model_discovery.py
```

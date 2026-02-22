from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    engines_root: Path
    ncnn_engine_dir: Path
    models_root: Path
    ncnn_models_dir: Path
    output_dir: Path
    default_ncnn_executable: Path


def _default_ncnn_executable(ncnn_engine_dir: Path) -> Path:
    if platform.system().lower().startswith("win"):
        return ncnn_engine_dir / "realesrgan-ncnn-vulkan.exe"
    return ncnn_engine_dir / "realesrgan-ncnn-vulkan"


def load_settings() -> AppSettings:
    project_root = Path(__file__).resolve().parents[1]
    engines_root = project_root / "engines"
    ncnn_engine_dir = engines_root / "realesrgan-ncnn"
    models_root = project_root / "models"

    ncnn_models_dir = Path(
        os.getenv("UPSCALER_NCNN_MODEL_DIR", str(models_root / "realesrgan-ncnn"))
    ).expanduser()
    output_dir = Path(
        os.getenv("UPSCALER_OUTPUT_DIR", str(project_root / "output"))
    ).expanduser()

    default_ncnn_executable = Path(
        os.getenv("UPSCALER_NCNN_EXECUTABLE", str(_default_ncnn_executable(ncnn_engine_dir)))
    ).expanduser()

    return AppSettings(
        project_root=project_root,
        engines_root=engines_root,
        ncnn_engine_dir=ncnn_engine_dir,
        models_root=models_root,
        ncnn_models_dir=ncnn_models_dir,
        output_dir=output_dir,
        default_ncnn_executable=default_ncnn_executable,
    )


def ensure_directories(settings: AppSettings) -> None:
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    settings.models_root.mkdir(parents=True, exist_ok=True)
    settings.ncnn_engine_dir.mkdir(parents=True, exist_ok=True)
    settings.ncnn_models_dir.mkdir(parents=True, exist_ok=True)


def detect_os_label() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"

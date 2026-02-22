from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

ALLOWED_NCNN_MODEL_IDS: tuple[str, ...] = (
    "realesrgan-x4plus",
    "realesrgan-x4plus-anime",
    "realesrnet-x4plus",
)


@dataclass(frozen=True)
class ModelRecord:
    model_id: str
    param_path: Path
    bin_path: Path
    available: bool
    reason: str | None = None


def model_file_paths(models_dir: Path, model_id: str) -> tuple[Path, Path]:
    return models_dir / f"{model_id}.param", models_dir / f"{model_id}.bin"


def discover_ncnn_models(
    models_dir: Path,
    allowed_model_ids: Iterable[str] = ALLOWED_NCNN_MODEL_IDS,
) -> list[ModelRecord]:
    records: list[ModelRecord] = []
    for model_id in allowed_model_ids:
        param_path, bin_path = model_file_paths(models_dir, model_id)
        missing: list[str] = []
        if not param_path.exists():
            missing.append(param_path.name)
        if not bin_path.exists():
            missing.append(bin_path.name)
        available = not missing
        reason = None if available else f"Missing: {', '.join(missing)}"
        records.append(
            ModelRecord(
                model_id=model_id,
                param_path=param_path,
                bin_path=bin_path,
                available=available,
                reason=reason,
            )
        )
    return records


def available_ncnn_model_ids(
    models_dir: Path,
    allowed_model_ids: Iterable[str] = ALLOWED_NCNN_MODEL_IDS,
) -> list[str]:
    return [r.model_id for r in discover_ncnn_models(models_dir, allowed_model_ids) if r.available]


def model_setup_instructions(models_dir: Path) -> str:
    return (
        "How to install models:\n"
        "1. Download the NCNN model package from the official Real-ESRGAN releases page.\n"
        f"2. Copy model .param/.bin files to: {models_dir}\n"
        "3. Supported model IDs in this app: "
        + ", ".join(ALLOWED_NCNN_MODEL_IDS)
    )


def assert_model_available(models_dir: Path, model_id: str) -> tuple[Path, Path]:
    param_path, bin_path = model_file_paths(models_dir, model_id)
    if not param_path.exists() or not bin_path.exists():
        raise FileNotFoundError(
            f"Model '{model_id}' is not available in {models_dir}. "
            f"Expected files: {param_path.name}, {bin_path.name}"
        )
    return param_path, bin_path

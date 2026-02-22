from pathlib import Path

from app.core.models import ALLOWED_NCNN_MODEL_IDS, available_ncnn_model_ids, discover_ncnn_models


def test_discovery_only_returns_allowed_and_present(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    target = "realesrgan-x4plus"
    (models_dir / f"{target}.param").write_text("param")
    (models_dir / f"{target}.bin").write_text("bin")

    (models_dir / "random-model.param").write_text("param")
    (models_dir / "random-model.bin").write_text("bin")

    available = available_ncnn_model_ids(models_dir)
    assert available == [target]

    records = discover_ncnn_models(models_dir)
    assert {r.model_id for r in records} == set(ALLOWED_NCNN_MODEL_IDS)
    assert any(r.model_id == target and r.available for r in records)

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

from PIL import Image


FILTERS = {
    "lanczos": Image.Resampling.LANCZOS,
    "bicubic": Image.Resampling.BICUBIC,
}


def load_image_from_bytes(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as src:
        return src.copy()


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as src:
        return src.copy()


def save_png(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    return path


def resize_image(image: Image.Image, width: int, height: int, method: str = "lanczos") -> Image.Image:
    resample = FILTERS.get(method.lower(), Image.Resampling.LANCZOS)
    return image.resize((width, height), resample=resample)


def scale_image(image: Image.Image, scale: int, method: str = "lanczos") -> Image.Image:
    width, height = image.size
    return resize_image(image, width * scale, height * scale, method=method)


def sanitize_token(value: str) -> str:
    token = value.strip().lower().replace(" ", "-")
    token = re.sub(r"[^a-z0-9_-]+", "", token)
    return token or "unknown"


def timestamped_output_path(
    output_dir: Path,
    engine: str,
    model: str,
    scale: int,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    engine_token = sanitize_token(engine)
    model_token = sanitize_token(model)
    scale_token = f"{scale}x"
    name = f"{ts}__{engine_token}__{model_token}__{scale_token}.png"
    return output_dir / name

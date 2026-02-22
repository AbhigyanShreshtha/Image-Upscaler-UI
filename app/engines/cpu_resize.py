from __future__ import annotations

from PIL import Image

from app.engines.base import EngineCapabilities, EngineRunResult, UpscaleRequest, UpscalerEngine


class CpuResizeEngine(UpscalerEngine):
    engine_id = "cpu"
    display_name = "CPU Resize"
    capabilities = EngineCapabilities(
        native_scales=frozenset({2, 4, 8}),
        supports_tta=False,
        supports_tiling=False,
        requires_model=False,
    )

    def is_available(self) -> tuple[bool, str | None]:
        return True, None

    def run(self, request: UpscaleRequest) -> EngineRunResult:
        resample_map = {
            "lanczos": Image.Resampling.LANCZOS,
            "bicubic": Image.Resampling.BICUBIC,
        }
        resample = resample_map.get(request.cpu_filter.lower(), Image.Resampling.LANCZOS)

        with Image.open(request.input_path) as src:
            src = src.copy()

        width, height = src.size
        out = src.resize((width * request.scale, height * request.scale), resample=resample)
        request.output_path.parent.mkdir(parents=True, exist_ok=True)
        out.save(request.output_path, format="PNG")
        return EngineRunResult(
            output_path=request.output_path,
            logs=f"CPU resize complete ({request.cpu_filter}, {request.scale}x).",
        )

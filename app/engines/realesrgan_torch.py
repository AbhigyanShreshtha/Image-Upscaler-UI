from __future__ import annotations

import importlib.util

from app.engines.base import (
    EngineCapabilities,
    EngineExecutionError,
    EngineRunResult,
    UpscaleRequest,
    UpscalerEngine,
)


def torch_is_installed() -> bool:
    return importlib.util.find_spec("torch") is not None


class RealEsrganTorchEngine(UpscalerEngine):
    engine_id = "torch"
    display_name = "Real-ESRGAN (PyTorch)"
    capabilities = EngineCapabilities(
        native_scales=frozenset({2, 4, 8}),
        supports_tta=False,
        supports_tiling=False,
        requires_model=True,
    )

    def is_available(self) -> tuple[bool, str | None]:
        if not torch_is_installed():
            return (
                False,
                "PyTorch is not installed. Install optional extras with pip install -e '.[torch]'.",
            )
        return False, "PyTorch engine is a v1 stub and not implemented yet."

    def run(self, request: UpscaleRequest) -> EngineRunResult:
        raise EngineExecutionError(
            "PyTorch engine is not implemented in v1. Install extras and implement this engine before use.",
            code="not_implemented",
        )

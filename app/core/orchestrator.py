from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from app.core.image_io import load_image, resize_image, save_png, timestamped_output_path
from app.core.jobs import JobLog
from app.core.models import available_ncnn_model_ids
from app.engines.base import EngineError, UpscaleRequest
from app.engines.cpu_resize import CpuResizeEngine
from app.engines.realesrgan_ncnn import RealEsrganNcnnEngine
from app.engines.realesrgan_torch import RealEsrganTorchEngine


@dataclass
class OrchestratorRequest:
    input_image: Image.Image
    engine: str = "auto"  # auto | ncnn | cpu | torch
    model_id: str | None = None
    scale: int = 4
    scale8_mode: str = "two_pass"  # two_pass | fast
    tile_size: int = 256
    tta: bool = False
    cpu_filter: str = "lanczos"
    output_dir: Path = Path("output")
    ncnn_executable_path: Path | None = None
    ncnn_models_dir: Path | None = None


@dataclass
class OrchestratorResult:
    output_image: Image.Image
    output_path: Path
    engine_used: str
    strategy: str
    logs: str


class UpscaleOrchestrator:
    def __init__(
        self,
        ncnn_executable_path: Path,
        ncnn_models_dir: Path,
    ) -> None:
        self.cpu_engine = CpuResizeEngine()
        self.ncnn_engine = RealEsrganNcnnEngine(
            executable_path=ncnn_executable_path,
            models_dir=ncnn_models_dir,
        )
        self.torch_engine = RealEsrganTorchEngine()

    def upscale(self, request: OrchestratorRequest) -> OrchestratorResult:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        logs = JobLog()
        with tempfile.TemporaryDirectory(prefix="upscale_job_") as tmp_dir:
            tmp = Path(tmp_dir)
            input_path = tmp / "input.png"
            save_png(request.input_image, input_path)

            resolved_engine = self._resolve_engine(request)
            model_for_name = request.model_id or "none"
            if resolved_engine != "ncnn":
                model_for_name = "none"
            output_path = timestamped_output_path(
                request.output_dir,
                engine=resolved_engine,
                model=model_for_name,
                scale=request.scale,
            )
            if resolved_engine == "cpu":
                logs.add("Resolved engine: CPU Resize")
                result = self.cpu_engine.run(
                    UpscaleRequest(
                        input_path=input_path,
                        output_path=output_path,
                        scale=request.scale,
                        cpu_filter=request.cpu_filter,
                    )
                )
                output_image = load_image(result.output_path)
                logs.add(result.logs)
                return OrchestratorResult(
                    output_image=output_image,
                    output_path=result.output_path,
                    engine_used="cpu",
                    strategy=f"cpu_{request.cpu_filter}_{request.scale}x",
                    logs=logs.as_text(),
                )

            if resolved_engine == "torch":
                logs.add("Resolved engine: PyTorch")
                result = self.torch_engine.run(
                    UpscaleRequest(
                        input_path=input_path,
                        output_path=output_path,
                        scale=request.scale,
                        model_id=request.model_id,
                    )
                )
                output_image = load_image(result.output_path)
                logs.add(result.logs)
                return OrchestratorResult(
                    output_image=output_image,
                    output_path=result.output_path,
                    engine_used="torch",
                    strategy=f"torch_{request.scale}x",
                    logs=logs.as_text(),
                )

            logs.add("Resolved engine: Real-ESRGAN NCNN")
            strategy, ncnn_output = self._run_ncnn_strategy(request, input_path, output_path, tmp, logs)
            output_image = load_image(ncnn_output)
            return OrchestratorResult(
                output_image=output_image,
                output_path=ncnn_output,
                engine_used="ncnn",
                strategy=strategy,
                logs=logs.as_text(),
            )

    def _resolve_engine(self, request: OrchestratorRequest) -> str:
        engine = request.engine.lower()
        if engine in {"cpu", "ncnn", "torch"}:
            if engine == "ncnn":
                self._assert_ncnn_ready(request)
            if engine == "torch":
                available, reason = self.torch_engine.is_available()
                if not available:
                    raise EngineError(reason or "Torch engine unavailable", code="engine_unavailable")
            return engine

        if engine != "auto":
            raise ValueError(f"Unsupported engine selection: {request.engine}")

        try:
            self._assert_ncnn_ready(request)
            return "ncnn"
        except EngineError:
            return "cpu"

    def _assert_ncnn_ready(self, request: OrchestratorRequest) -> None:
        if request.model_id is None:
            raise EngineError("NCNN engine requires a model selection.", code="model_missing")

        if request.ncnn_models_dir is not None:
            self.ncnn_engine.models_dir = request.ncnn_models_dir
        if request.ncnn_executable_path is not None:
            self.ncnn_engine.executable_path = request.ncnn_executable_path

        available, reason = self.ncnn_engine.is_available()
        if not available:
            raise EngineError(reason or "NCNN unavailable", code="engine_unavailable")

        model_ids = available_ncnn_model_ids(self.ncnn_engine.models_dir)
        if request.model_id not in model_ids:
            raise EngineError(
                f"Selected model '{request.model_id}' is missing in {self.ncnn_engine.models_dir}.",
                code="model_missing",
            )

    def _run_ncnn_strategy(
        self,
        request: OrchestratorRequest,
        input_path: Path,
        output_path: Path,
        tmp: Path,
        logs: JobLog,
    ) -> tuple[str, Path]:
        ncnn_scale = 4
        if request.scale == 4:
            result = self.ncnn_engine.run(
                UpscaleRequest(
                    input_path=input_path,
                    output_path=output_path,
                    scale=ncnn_scale,
                    model_id=request.model_id,
                    models_dir=request.ncnn_models_dir,
                    tile_size=request.tile_size,
                    tta=request.tta,
                )
            )
            logs.add(result.logs)
            return "ncnn_native_4x", result.output_path

        if request.scale == 2:
            tmp_4x = tmp / "ncnn_4x.png"
            result = self.ncnn_engine.run(
                UpscaleRequest(
                    input_path=input_path,
                    output_path=tmp_4x,
                    scale=ncnn_scale,
                    model_id=request.model_id,
                    models_dir=request.ncnn_models_dir,
                    tile_size=request.tile_size,
                    tta=request.tta,
                )
            )
            logs.add(result.logs)
            with Image.open(result.output_path) as up4:
                width, height = up4.size
                down_2x = resize_image(up4.copy(), width // 2, height // 2, request.cpu_filter)
            save_png(down_2x, output_path)
            return "ncnn_4x_then_downscale_2x", output_path

        if request.scale == 8:
            if request.scale8_mode == "fast":
                tmp_4x = tmp / "ncnn_4x.png"
                result = self.ncnn_engine.run(
                    UpscaleRequest(
                        input_path=input_path,
                        output_path=tmp_4x,
                        scale=ncnn_scale,
                        model_id=request.model_id,
                        models_dir=request.ncnn_models_dir,
                        tile_size=request.tile_size,
                        tta=request.tta,
                    )
                )
                logs.add(result.logs)
                with Image.open(result.output_path) as up4:
                    width, height = up4.size
                    fast_8x = resize_image(up4.copy(), width * 2, height * 2, request.cpu_filter)
                save_png(fast_8x, output_path)
                return "ncnn_4x_then_resize_8x_fast", output_path

            pass1 = tmp / "ncnn_pass1_4x.png"
            pass2 = tmp / "ncnn_pass2_16x.png"
            result1 = self.ncnn_engine.run(
                UpscaleRequest(
                    input_path=input_path,
                    output_path=pass1,
                    scale=ncnn_scale,
                    model_id=request.model_id,
                    models_dir=request.ncnn_models_dir,
                    tile_size=request.tile_size,
                    tta=request.tta,
                )
            )
            logs.add("Pass 1 complete (4x).")
            logs.add(result1.logs)
            result2 = self.ncnn_engine.run(
                UpscaleRequest(
                    input_path=pass1,
                    output_path=pass2,
                    scale=ncnn_scale,
                    model_id=request.model_id,
                    models_dir=request.ncnn_models_dir,
                    tile_size=request.tile_size,
                    tta=request.tta,
                )
            )
            logs.add("Pass 2 complete (4x).")
            logs.add(result2.logs)
            with Image.open(result2.output_path) as up16:
                width, height = up16.size
                final_8x = resize_image(up16.copy(), width // 2, height // 2, request.cpu_filter)
            save_png(final_8x, output_path)
            return "ncnn_4x_then_4x_then_downscale_8x", output_path

        raise ValueError(f"Unsupported scale: {request.scale}")

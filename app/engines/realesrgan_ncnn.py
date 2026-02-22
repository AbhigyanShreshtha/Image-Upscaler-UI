from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from app.core.models import assert_model_available
from app.engines.base import (
    EngineCapabilities,
    EngineExecutionError,
    EngineRunResult,
    EngineUnavailableError,
    UpscaleRequest,
    UpscalerEngine,
)


class RealEsrganNcnnEngine(UpscalerEngine):
    engine_id = "ncnn"
    display_name = "Real-ESRGAN (NCNN Vulkan)"
    capabilities = EngineCapabilities(
        native_scales=frozenset({4}),
        supports_tta=True,
        supports_tiling=True,
        requires_model=True,
    )

    def __init__(self, executable_path: Path, models_dir: Path) -> None:
        self.executable_path = executable_path
        self.models_dir = models_dir

    def is_available(self) -> tuple[bool, str | None]:
        if not self.executable_path.exists():
            return False, f"Executable not found: {self.executable_path}"

        if platform.system().lower().startswith("win"):
            return True, None

        if not os.access(self.executable_path, os.X_OK):
            return False, f"Permission denied: executable bit not set on {self.executable_path}"

        return True, None

    def run(self, request: UpscaleRequest) -> EngineRunResult:
        available, reason = self.is_available()
        if not available:
            raise EngineUnavailableError(reason or "NCNN engine unavailable", code="executable_not_found")

        if not request.model_id:
            raise EngineExecutionError("Model is required for NCNN engine.", code="model_missing")

        model_dir = request.models_dir or self.models_dir
        try:
            assert_model_available(model_dir, request.model_id)
        except FileNotFoundError as exc:
            raise EngineExecutionError(str(exc), code="model_missing") from exc

        command = [
            str(self.executable_path),
            "-i",
            str(request.input_path),
            "-o",
            str(request.output_path),
            "-n",
            request.model_id,
            "-m",
            str(model_dir),
            "-s",
            str(request.scale),
            "-f",
            "png",
        ]

        if request.tile_size >= 0:
            command.extend(["-t", str(request.tile_size)])
        if request.tta:
            command.append("-x")

        proc = subprocess.run(command, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise EngineExecutionError(
                self._classify_error(proc.stdout, proc.stderr),
                code=self._classify_code(proc.stdout, proc.stderr),
                stdout=proc.stdout,
                stderr=proc.stderr,
                command=command,
            )

        if not request.output_path.exists():
            raise EngineExecutionError(
                "NCNN process completed but output file was not produced.",
                code="process_error",
                stdout=proc.stdout,
                stderr=proc.stderr,
                command=command,
            )

        logs = "\n".join(s for s in [proc.stdout.strip(), proc.stderr.strip()] if s)
        return EngineRunResult(output_path=request.output_path, logs=logs)

    def probe_help(self, timeout_sec: int = 8) -> tuple[bool, str]:
        available, reason = self.is_available()
        if not available:
            return False, reason or "NCNN engine unavailable"

        command = [str(self.executable_path), "--help"]
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_sec, check=False)
            text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            text = text.strip() or f"Process exited with code {proc.returncode} and no output."
            return proc.returncode == 0, text
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    @staticmethod
    def _classify_code(stdout: str, stderr: str) -> str:
        text = f"{stdout}\n{stderr}".lower()
        if "permission denied" in text:
            return "permission_denied"
        if "vulkan" in text or "vk" in text:
            return "vulkan_init_failure"
        if "not found" in text or "no such file" in text:
            return "executable_not_found"
        return "process_error"

    @classmethod
    def _classify_error(cls, stdout: str, stderr: str) -> str:
        code = cls._classify_code(stdout, stderr)
        if code == "permission_denied":
            return "Permission denied while running the NCNN executable."
        if code == "vulkan_init_failure":
            return "Vulkan initialization failed in NCNN process."
        if code == "executable_not_found":
            return "NCNN executable or dependency not found."
        return "NCNN process failed."

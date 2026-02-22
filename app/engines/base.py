from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EngineCapabilities:
    native_scales: frozenset[int] = field(default_factory=frozenset)
    supports_tta: bool = False
    supports_tiling: bool = False
    requires_model: bool = False


@dataclass
class UpscaleRequest:
    input_path: Path
    output_path: Path
    scale: int
    model_id: str | None = None
    models_dir: Path | None = None
    tile_size: int = 256
    tta: bool = False
    cpu_filter: str = "lanczos"


@dataclass
class EngineRunResult:
    output_path: Path
    logs: str = ""


class EngineError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "engine_error",
        stdout: str = "",
        stderr: str = "",
        command: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.stdout = stdout
        self.stderr = stderr
        self.command = command or []

    def detailed_message(self) -> str:
        parts = [str(self)]
        if self.command:
            parts.append(f"Command: {' '.join(self.command)}")
        if self.stdout.strip():
            parts.append(f"STDOUT:\n{self.stdout.strip()}")
        if self.stderr.strip():
            parts.append(f"STDERR:\n{self.stderr.strip()}")
        return "\n\n".join(parts)


class EngineUnavailableError(EngineError):
    pass


class EngineExecutionError(EngineError):
    pass


class UpscalerEngine(ABC):
    engine_id: str
    display_name: str
    capabilities: EngineCapabilities

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        raise NotImplementedError

    @abstractmethod
    def run(self, request: UpscaleRequest) -> EngineRunResult:
        raise NotImplementedError

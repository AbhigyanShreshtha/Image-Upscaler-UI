from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class JobLog:
    lines: list[str] = field(default_factory=list)

    def add(self, line: str) -> None:
        if line:
            self.lines.append(line)

    def as_text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class JobResult:
    success: bool
    engine_used: str
    strategy: str
    output_path: Path | None = None
    logs: str = ""
    error: str | None = None

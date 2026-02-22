from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.image_io import load_image
from app.core.models import available_ncnn_model_ids
from app.core.orchestrator import OrchestratorRequest, UpscaleOrchestrator
from app.engines.base import EngineError
from app.settings import ensure_directories, load_settings


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local image upscaler CLI")
    parser.add_argument("--input", required=True, type=Path, help="Input image path")
    parser.add_argument("--engine", choices=["auto", "ncnn", "cpu", "torch"], default="auto")
    parser.add_argument("--model", default=None, help="NCNN model id")
    parser.add_argument("--scale", type=int, choices=[2, 4, 8], default=4)
    parser.add_argument("--scale8-mode", choices=["two_pass", "fast"], default="two_pass")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cpu-filter", choices=["lanczos", "bicubic"], default="lanczos")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ncnn-exe", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    settings = load_settings()
    ensure_directories(settings)

    input_path = args.input.expanduser()
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2

    ncnn_models_dir = (args.models_dir or settings.ncnn_models_dir).expanduser()
    ncnn_exe = (args.ncnn_exe or settings.default_ncnn_executable).expanduser()
    output_dir = (args.output_dir or settings.output_dir).expanduser()

    selected_model = args.model
    if args.engine in {"auto", "ncnn"} and not selected_model:
        discovered = available_ncnn_model_ids(ncnn_models_dir)
        if discovered:
            selected_model = discovered[0]

    image = load_image(input_path)
    orchestrator = UpscaleOrchestrator(
        ncnn_executable_path=ncnn_exe,
        ncnn_models_dir=ncnn_models_dir,
    )

    req = OrchestratorRequest(
        input_image=image,
        engine=args.engine,
        model_id=selected_model,
        scale=args.scale,
        scale8_mode=args.scale8_mode,
        tile_size=args.tile_size,
        tta=args.tta,
        cpu_filter=args.cpu_filter,
        output_dir=output_dir,
        ncnn_executable_path=ncnn_exe,
        ncnn_models_dir=ncnn_models_dir,
    )

    try:
        result = orchestrator.upscale(req)
    except EngineError as exc:
        print(f"Upscale failed: {exc}", file=sys.stderr)
        print(exc.detailed_message(), file=sys.stderr)
        return 1

    print(f"Upscale complete: {result.output_path}")
    print(f"Engine: {result.engine_used}")
    print(f"Strategy: {result.strategy}")
    if result.logs:
        print("--- Logs ---")
        print(result.logs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

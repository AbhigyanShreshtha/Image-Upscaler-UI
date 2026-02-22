from __future__ import annotations

import platform
from pathlib import Path

import streamlit as st

from app.core.image_io import load_image_from_bytes
from app.core.models import ALLOWED_NCNN_MODEL_IDS, discover_ncnn_models, model_setup_instructions
from app.core.orchestrator import OrchestratorRequest, UpscaleOrchestrator
from app.engines.base import EngineError
from app.engines.realesrgan_ncnn import RealEsrganNcnnEngine
from app.engines.realesrgan_torch import torch_is_installed
from app.logging_config import configure_logging
from app.settings import detect_os_label, ensure_directories, load_settings


def _render_setup_panel(models_dir: Path, executable_path: Path) -> None:
    st.warning("NCNN setup is incomplete. CPU Resize is still available.")
    st.markdown("**How to install models**")
    st.code(model_setup_instructions(models_dir))
    st.markdown("**Executable path expected**")
    st.code(str(executable_path))


def _render_diagnostics(executable_path: Path, models_dir: Path) -> None:
    st.markdown("### Diagnostics")
    st.text(f"OS: {detect_os_label()}")
    st.text(f"Python platform: {platform.platform()}")
    st.text(f"Executable path: {executable_path}")
    st.text(f"Executable exists: {executable_path.exists()}")
    st.text(f"Models dir: {models_dir}")

    records = discover_ncnn_models(models_dir, ALLOWED_NCNN_MODEL_IDS)
    found = [r.model_id for r in records if r.available]
    st.text(f"Models found: {', '.join(found) if found else '(none)'}")

    if st.button("Run NCNN --help", use_container_width=True):
        engine = RealEsrganNcnnEngine(executable_path=executable_path, models_dir=models_dir)
        ok, output = engine.probe_help()
        if ok:
            st.success("--help executed successfully")
        else:
            st.error("--help execution failed")
        st.code(output)


def _build_engine_options() -> list[tuple[str, str]]:
    options = [
        ("auto", "Auto (recommended)"),
        ("ncnn", "Real-ESRGAN (NCNN Vulkan)"),
        ("cpu", "CPU Resize (Lanczos)"),
    ]
    if torch_is_installed():
        options.append(("torch", "Real-ESRGAN (PyTorch)"))
    return options


def main() -> None:
    configure_logging()
    settings = load_settings()
    ensure_directories(settings)

    st.set_page_config(page_title="Local Image Upscaler", layout="wide")
    st.title("Local Image Upscaler")
    st.caption("Real-ESRGAN NCNN Vulkan with CPU fallback")

    with st.sidebar:
        st.header("Settings")
        exe_override = st.text_input(
            "NCNN executable path",
            value=str(settings.default_ncnn_executable),
            help="Override if your binary lives outside engines/realesrgan-ncnn/",
        )
        models_override = st.text_input(
            "NCNN models directory",
            value=str(settings.ncnn_models_dir),
            help="Directory containing .param/.bin model files",
        )
        with st.expander("Diagnostics", expanded=False):
            _render_diagnostics(Path(exe_override).expanduser(), Path(models_override).expanduser())

    engine_options = _build_engine_options()
    label_by_value = {value: label for value, label in engine_options}
    value_by_label = {label: value for value, label in engine_options}

    uploaded = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "webp"])

    control_col, preview_col = st.columns([1, 1])

    with control_col:
        selected_engine_label = st.selectbox("Choose Engine", list(value_by_label.keys()))
        selected_engine = value_by_label[selected_engine_label]

        models_dir = Path(models_override).expanduser()
        executable_path = Path(exe_override).expanduser()
        discovered = discover_ncnn_models(models_dir)
        available_models = [r.model_id for r in discovered if r.available]

        needs_model = selected_engine in {"auto", "ncnn", "torch"}
        default_model = available_models[0] if available_models else ALLOWED_NCNN_MODEL_IDS[0]
        selected_model = None

        if needs_model:
            selected_model = st.selectbox(
                "Choose Model",
                options=available_models if available_models else list(ALLOWED_NCNN_MODEL_IDS),
                index=(available_models.index(default_model) if default_model in available_models else 0),
            )

        if needs_model and not available_models:
            _render_setup_panel(models_dir=models_dir, executable_path=executable_path)

        scale = st.selectbox("Choose Scale", options=[2, 4, 8], index=1)
        scale8_mode = "two_pass"
        if scale == 8:
            scale8_mode = st.radio(
                "8x strategy",
                options=["two_pass", "fast"],
                format_func=lambda x: "Two-pass 4x -> 4x (slower, higher quality)"
                if x == "two_pass"
                else "Fast 8x (4x + resize, lower quality)",
            )

        with st.expander("Advanced", expanded=False):
            tile_size = st.number_input("Tile size (0 = no tiling)", min_value=0, max_value=4096, value=256, step=64)
            tta = st.checkbox("TTA mode (-x)", value=False)
            cpu_filter = st.selectbox("CPU resize filter", options=["lanczos", "bicubic"], index=0)

        run_clicked = st.button("Run Upscale", type="primary", use_container_width=True, disabled=uploaded is None)

    with preview_col:
        st.subheader("Preview")
        if uploaded is not None:
            input_bytes = uploaded.getvalue()
            st.session_state["last_upload_bytes"] = input_bytes
            input_image = load_image_from_bytes(input_bytes)
            st.image(input_image, caption="Before", use_container_width=True)

        last_result_path = st.session_state.get("last_result_path")
        if last_result_path and Path(last_result_path).exists():
            st.image(str(last_result_path), caption="After", use_container_width=True)
            with open(last_result_path, "rb") as fh:
                st.download_button(
                    "Download output",
                    data=fh.read(),
                    file_name=Path(last_result_path).name,
                    mime="image/png",
                    use_container_width=True,
                )

    if run_clicked and uploaded is not None:
        input_image = load_image_from_bytes(uploaded.getvalue())
        orchestrator = UpscaleOrchestrator(
            ncnn_executable_path=executable_path,
            ncnn_models_dir=models_dir,
        )
        req = OrchestratorRequest(
            input_image=input_image,
            engine=selected_engine,
            model_id=selected_model,
            scale=scale,
            scale8_mode=scale8_mode,
            tile_size=int(tile_size),
            tta=tta,
            cpu_filter=cpu_filter,
            output_dir=settings.output_dir,
            ncnn_executable_path=executable_path,
            ncnn_models_dir=models_dir,
        )

        try:
            with st.spinner("Upscaling image..."):
                result = orchestrator.upscale(req)
            st.success(f"Upscale complete: {result.output_path}")
            st.info(f"Engine: {label_by_value.get(result.engine_used, result.engine_used)} | Strategy: {result.strategy}")
            if result.logs:
                with st.expander("Process logs", expanded=False):
                    st.code(result.logs)

            st.session_state["last_result_path"] = str(result.output_path)
            st.session_state.pop("pending_cpu_fallback", None)
            st.rerun()
        except EngineError as exc:
            st.error(f"Upscale failed: {exc}")
            st.code(exc.detailed_message())
            if selected_engine in {"auto", "ncnn"}:
                st.session_state["pending_cpu_fallback"] = {
                    "scale": scale,
                    "cpu_filter": cpu_filter,
                }
                st.warning("NCNN failed. You can run with CPU fallback.")

    pending_fallback = st.session_state.get("pending_cpu_fallback")
    if pending_fallback and st.button("Run with CPU fallback", use_container_width=True):
        upload_bytes = st.session_state.get("last_upload_bytes")
        if not upload_bytes:
            st.error("No source image available for fallback. Re-upload the image and retry.")
        else:
            input_image = load_image_from_bytes(upload_bytes)
            orchestrator = UpscaleOrchestrator(
                ncnn_executable_path=Path(exe_override).expanduser(),
                ncnn_models_dir=Path(models_override).expanduser(),
            )
            req = OrchestratorRequest(
                input_image=input_image,
                engine="cpu",
                model_id=None,
                scale=int(pending_fallback["scale"]),
                cpu_filter=str(pending_fallback["cpu_filter"]),
                output_dir=settings.output_dir,
            )
            with st.spinner("Running CPU fallback..."):
                result = orchestrator.upscale(req)
            st.success(f"CPU fallback complete: {result.output_path}")
            st.session_state["last_result_path"] = str(result.output_path)
            st.session_state.pop("pending_cpu_fallback", None)
            st.rerun()


if __name__ == "__main__":
    main()

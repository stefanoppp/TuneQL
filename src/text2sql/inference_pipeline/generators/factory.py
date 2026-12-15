"""Build the configured `SQLGenerator`. The only place that knows every backend.

Backends are imported lazily: the API image never loads torch unless the local
backend is selected.
"""

from text2sql.config.params import load_params, profile_paths, registered_model_name
from text2sql.config.settings import ServingSettings
from text2sql.inference_pipeline.generators.base import SQLGenerator
from text2sql.tracking import load_run_id


def create_generator(settings: ServingSettings) -> SQLGenerator:
    if settings.inference_backend == "fake":
        from text2sql.inference_pipeline.generators.fake import FakeGenerator

        return FakeGenerator()

    if settings.inference_backend == "vllm":
        from text2sql.inference_pipeline.generators.vllm import VLLMGenerator

        return VLLMGenerator(
            base_url=settings.vllm_base_url,
            model=settings.vllm_model,
            timeout_s=settings.request_timeout_s,
            api_key=settings.vllm_api_key,
        )

    from text2sql.inference_pipeline.generators.local import LocalGenerator

    adapter_dir = settings.adapter_dir or profile_paths(settings.profile).adapter
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"No adapter at {adapter_dir}: train one (`make train`) or set API_ADAPTER_DIR."
        )
    run_id = load_run_id(adapter_dir) or "unknown"
    model_params = load_params(settings.params_file)["model"]
    model_name = registered_model_name(settings.profile, model_params["name"])
    return LocalGenerator(
        model_params=model_params,
        adapter_dir=str(adapter_dir),
        model_id=f"{model_name}@run:{run_id[:8]}",
    )

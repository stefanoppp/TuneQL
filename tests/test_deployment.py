"""Static checks on the serving stack: API image without torch, pinned and consistent compose.

Nothing here builds images or starts containers, so it runs in CI without Docker or a GPU.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
# Training-only packages that must never reach the API image.
HEAVY = {"torch", "transformers", "peft", "trl", "accelerate", "datasets", "mlflow", "zenml"}


def _lock() -> dict[str, list[dict]]:
    """uv.lock packages by name (a name can appear once per platform-specific version)."""
    packages: dict[str, list[dict]] = {}
    for package in tomllib.loads((ROOT / "uv.lock").read_text())["package"]:
        packages.setdefault(package["name"], []).append(package)
    return packages


def _runtime_closure(root: str) -> set[str]:
    """Names of every package installed with `root`, following dependencies recursively.

    Only runtime dependencies are followed (plus any extras a dependency asks for);
    dependency groups like `ml` and `dev` are not, exactly as in the API image.
    """
    lock = _lock()
    visited: set[tuple[str, tuple]] = set()
    to_visit = [(root, ())]  # (package name, extras requested for it)
    while to_visit:
        name, extras = to_visit.pop()
        if (name, extras) in visited:
            continue
        visited.add((name, extras))
        for package in lock.get(name, []):
            deps = list(package.get("dependencies", []))
            for extra in extras:
                deps += package.get("optional-dependencies", {}).get(extra, [])
            to_visit += [(dep["name"], tuple(dep.get("extra", ()))) for dep in deps]
    return {name for name, _ in visited}


def _compose() -> dict:
    return yaml.safe_load((ROOT / "compose.yaml").read_text())


def test_api_runtime_dependencies_exclude_the_training_stack():
    closure = _runtime_closure("text2sql")

    assert {"fastapi", "uvicorn", "sqlglot", "httpx2"} <= closure
    assert closure.isdisjoint(HEAVY)


def test_api_with_vllm_backend_never_imports_torch():
    code = (
        "import sys\n"
        "from text2sql.inference_pipeline.api.app import create_app\n"
        "from text2sql.config.settings import ServingSettings\n"
        "from text2sql.inference_pipeline.generators.factory import create_generator\n"
        "create_generator(ServingSettings(inference_backend='vllm'))\n"
        "create_app(ServingSettings(inference_backend='vllm'))\n"
        f"print(sorted(m for m in sys.modules if m.split('.')[0] in {sorted(HEAVY)!r}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_dockerfile_skips_dependency_groups():
    dockerfile = (ROOT / "docker" / "api.Dockerfile").read_text()

    syncs = [line for line in dockerfile.splitlines() if "uv sync" in line]
    assert syncs and all("--frozen --no-default-groups" in line for line in syncs)


def test_mlflow_server_matches_the_locked_client_version():
    locked = _lock()["mlflow"][0]["version"]

    assert _compose()["services"]["mlflow"]["image"] == f"ghcr.io/mlflow/mlflow:v{locked}"


def test_images_are_pinned():
    for name, service in _compose()["services"].items():
        if "build" in service:
            continue
        tag = service["image"].rsplit(":", 1)[-1]
        assert tag not in {"latest", "nightly"} and tag[0] == "v", f"{name} image not pinned"


def test_api_talks_to_the_vllm_service_and_its_adapter():
    services = _compose()["services"]
    env = services["api"]["environment"]

    assert env["API_INFERENCE_BACKEND"] == "vllm"
    assert env["API_VLLM_BASE_URL"] == "http://vllm:8000/v1"
    assert f"--lora-modules={env['API_VLLM_MODEL']}=/adapter" in services["vllm"]["command"]
    assert services["api"]["depends_on"]["vllm"]["condition"] == "service_healthy"


def test_ports_are_bound_to_localhost_only():
    for name, service in _compose()["services"].items():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:"), f"{name} exposes {port} on every interface"

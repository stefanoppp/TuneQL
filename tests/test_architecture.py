"""Structural rules of the code base, checked on the source (no imports, no GPU)."""

import ast
import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[1] / "src" / "text2sql"
PIPELINES = ("feature_pipeline", "training_pipeline", "inference_pipeline")


def imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


@pytest.mark.parametrize("pipeline", PIPELINES)
def test_pipelines_never_import_each_other(pipeline):
    """FTI: the pipelines share storage (DVC data, MLflow registry), never code."""
    others = [f"text2sql.{other}" for other in PIPELINES if other != pipeline]
    for path in (PACKAGE / pipeline).rglob("*.py"):
        for module in imported_modules(path):
            assert not module.startswith(tuple(others)), f"{path.name} imports {module}"


def test_shared_modules_do_not_depend_on_any_pipeline():
    pipelines = tuple(f"text2sql.{p}" for p in PIPELINES)
    shared = [*(PACKAGE / "core").rglob("*.py"), *(PACKAGE / "config").rglob("*.py")]
    shared += [PACKAGE / "modeling.py", PACKAGE / "tracking.py"]
    for path in shared:
        for module in imported_modules(path):
            assert not module.startswith(pipelines), f"{path.name} imports {module}"


def test_no_base_model_is_hard_coded():
    """Swapping the base model must only take a params.yaml edit."""
    model_id = re.compile(r"\b(qwen|llama|mistral|gemma|phi|smollm)[\w.-]*\d+(\.\d+)?b\b", re.I)
    for path in PACKAGE.rglob("*.py"):
        match = model_id.search(path.read_text())
        assert match is None, f"{path.relative_to(PACKAGE)} hard-codes {match.group()}"

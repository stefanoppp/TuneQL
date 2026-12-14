"""Metadata that makes every training run traceable to code, data and prompt."""

import hashlib
import json
import subprocess
from pathlib import Path

# Written next to the adapter weights: links the adapter to the MLflow run that trained it.
RUN_INFO_FILE = "run_info.json"


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def git_is_dirty() -> bool:
    """True if there are uncommitted changes: the commit hash alone can't reproduce the run."""
    return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())


def file_md5(path: str | Path) -> str:
    """Same hash DVC stores in dvc.lock, so it identifies the data version."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def save_run_id(adapter_dir: Path, run_id: str) -> None:
    (adapter_dir / RUN_INFO_FILE).write_text(json.dumps({"run_id": run_id}))


def load_run_id(adapter_dir: Path) -> str | None:
    """MLflow run that trained the adapter in `adapter_dir`, or None if unknown."""
    run_info = adapter_dir / RUN_INFO_FILE
    return json.loads(run_info.read_text())["run_id"] if run_info.exists() else None


def run_tags(data_path: str | Path, prompt_version: str) -> dict[str, str]:
    return {
        "git_commit": git_commit(),
        "git_dirty": str(git_is_dirty()),
        "data_version": file_md5(data_path),
        "prompt_version": prompt_version,
    }

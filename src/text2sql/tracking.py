"""Metadata that makes every training run traceable to code, data and prompt."""

import hashlib
import subprocess
from pathlib import Path


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def git_is_dirty() -> bool:
    """True if there are uncommitted changes: the commit hash alone can't reproduce the run."""
    return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())


def file_md5(path: str | Path) -> str:
    """Same hash DVC stores in dvc.lock, so it identifies the data version."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def run_tags(data_path: str | Path, prompt_version: str) -> dict[str, str]:
    return {
        "git_commit": git_commit(),
        "git_dirty": str(git_is_dirty()),
        "data_version": file_md5(data_path),
        "prompt_version": prompt_version,
    }

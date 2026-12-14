"""Pipeline settings: params.yaml plus the files each profile reads and writes.

Two profiles share the same code but never share files:
    smoke   small sample, ~2 min end to end: checks that the pipeline works
    full    every usable example: the run whose scores actually mean something
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

PROFILES = ("smoke", "full")
RAW_DATA_DIR = Path("data/raw")  # original dataset files, never modified
BASE_MODEL_NAME = "text2sql-qwen2.5-0.5b-lora"


@dataclass(frozen=True)
class ProfilePaths:
    data: Path  # cleaned dataset: train / validation / test .jsonl
    adapter: Path  # trained LoRA adapter
    reports: Path  # evaluation report and predictions

    @property
    def train_file(self) -> Path:
        return self.data / "train.jsonl"

    @property
    def validation_file(self) -> Path:
        return self.data / "validation.jsonl"

    @property
    def test_file(self) -> Path:
        return self.data / "test.jsonl"


def load_params(path: str | Path = "params.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def profile_paths(profile: str) -> ProfilePaths:
    return ProfilePaths(
        data=Path("data/processed") / profile,
        adapter=Path("models") / profile / "adapter",
        reports=Path("reports") / profile,
    )


def registered_model_name(profile: str) -> str:
    """Smoke models get their own registry entry so they never compete with real ones."""
    return BASE_MODEL_NAME if profile == "full" else f"{BASE_MODEL_NAME}-{profile}"


def parse_profile(description: str | None = None) -> str:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    return parser.parse_args().profile

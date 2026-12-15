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


def model_slug(base_model: str) -> str:
    """`Org/Some-Model-1.5B-Instruct` -> `some-model-1.5b-instruct`."""
    return base_model.split("/")[-1].lower()


def registered_model_name(profile: str, base_model: str) -> str:
    """Registry entry for the adapters of `base_model`: `text2sql-<model-slug>-lora`.

    Each base model gets its own entry (an adapter only works on its own base), and
    smoke models get their own too, so they never compete with real ones.
    """
    name = f"text2sql-{model_slug(base_model)}-lora"
    return name if profile == "full" else f"{name}-{profile}"


def parse_profile(description: str | None = None) -> str:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    return parser.parse_args().profile

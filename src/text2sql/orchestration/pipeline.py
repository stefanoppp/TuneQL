"""The end-to-end pipeline as a ZenML pipeline: data -> train -> evaluate -> register.

Each step calls the same code as the individual `make` targets. ZenML only runs
the steps in order and records each run in its dashboard; data versioning stays
in DVC, and runs and models stay in MLflow.

Run with `make pipeline` (add PROFILE=full for the real run).
"""

import subprocess

from zenml import pipeline, step

from text2sql.config.params import parse_profile, profile_paths
from text2sql.evaluation import evaluate
from text2sql.registry import register
from text2sql.tracking import file_md5
from text2sql.training import train


@step
def prepare_data(profile: str) -> str:
    """Let DVC rebuild the profile's dataset if its inputs changed; return the train data md5."""
    subprocess.run(["dvc", "repro", f"prepare@{profile}"], check=True)
    subprocess.run(["dvc", "push"], check=True)
    return file_md5(profile_paths(profile).train_file)


@step
def train_adapter(profile: str, data_version: str) -> str:
    """Train the LoRA adapter; return the MLflow run id.

    `data_version` is not used here: taking it as input makes ZenML run this step
    after the data step and show which data version each training used.
    """
    return train.run(profile)


@step
def evaluate_adapter(profile: str, mlflow_run_id: str) -> dict:
    """Compare base vs fine-tuned on the test set; return both metric summaries."""
    return evaluate.run(profile)


@step
def register_adapter(profile: str, metrics: dict) -> int:
    """Register the adapter if it passes the quality gate; return its registry version.

    A failed gate raises QualityGateError, which stops the pipeline with that message.
    """
    return register.run(profile)


# Caching is off: every step writes files and MLflow runs outside ZenML, so a
# cached step would skip work that has to happen. DVC already skips unchanged data.
@pipeline(enable_cache=False)
def text2sql_pipeline(profile: str) -> None:
    data_version = prepare_data(profile)
    mlflow_run_id = train_adapter(profile, data_version)
    metrics = evaluate_adapter(profile, mlflow_run_id)
    register_adapter(profile, metrics)


def main() -> None:
    text2sql_pipeline(profile=parse_profile("Run data -> train -> evaluate -> register."))


if __name__ == "__main__":
    main()

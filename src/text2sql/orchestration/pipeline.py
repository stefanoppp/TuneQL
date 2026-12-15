"""The FTI pipelines as ZenML pipelines.

    feature pipeline    data (DVC: download + prepare)
    training pipeline   train -> evaluate -> register (MLflow model registry)

The two share nothing but storage: the training pipeline reads the versioned
examples the feature pipeline wrote, never its code. The inference pipeline is a
service (`make up`), not a batch job, so it is not orchestrated here.

Each step calls the same code as the individual `make` targets. ZenML only runs
the steps in order and records each run in its dashboard; data versioning stays
in DVC, and runs and models stay in MLflow.

Run with `make pipeline` (add PROFILE=full for the real run).
"""

import subprocess

from zenml import pipeline, step

from text2sql.config.params import parse_profile, profile_paths
from text2sql.tracking import file_md5
from text2sql.training_pipeline import evaluate, register, train


@step
def prepare_data(profile: str) -> str:
    """Let DVC rebuild the profile's dataset if its inputs changed; return the train data md5."""
    subprocess.run(["dvc", "repro", f"prepare@{profile}"], check=True)
    subprocess.run(["dvc", "push"], check=True)
    return file_md5(profile_paths(profile).train_file)


@step
def load_features(profile: str) -> str:
    """Entry of the training pipeline: the version (md5) of the examples it will use.

    Fails early if the feature pipeline has not produced them yet.
    """
    train_file = profile_paths(profile).train_file
    if not train_file.exists():
        raise FileNotFoundError(f"No examples at {train_file}: run the feature pipeline first.")
    return file_md5(train_file)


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
def feature_pipeline(profile: str) -> None:
    prepare_data(profile)


@pipeline(enable_cache=False)
def training_pipeline(profile: str) -> None:
    data_version = load_features(profile)
    mlflow_run_id = train_adapter(profile, data_version)
    metrics = evaluate_adapter(profile, mlflow_run_id)
    register_adapter(profile, metrics)


def main() -> None:
    profile = parse_profile("Run the feature pipeline, then the training pipeline.")
    feature_pipeline(profile=profile)
    training_pipeline(profile=profile)


if __name__ == "__main__":
    main()

"""Register the trained adapter in the MLflow Model Registry, behind a quality gate.

Run with `make register` (after `make train` and `make eval`; PROFILE=full for real runs).

Aliases:
    candidate   the latest version that passed the gate
    production  the best version so far; moving it back is the rollback
"""

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from text2sql.config.params import load_params, parse_profile, profile_paths, registered_model_name
from text2sql.tracking import load_run_id
from text2sql.training_pipeline.model_card import render_model_card

MAIN_METRIC = "eval_execution_match"


class QualityGateError(RuntimeError):
    """The adapter is not good enough to be registered."""


def passes_gate(metrics: dict) -> bool:
    """The adapter must beat the base model it was trained from."""
    return metrics[MAIN_METRIC] > metrics["base_execution_match"]


def should_promote(new_score: float, production_score: float | None) -> bool:
    return production_score is None or new_score > production_score


def same_test_set(tags_a: dict, tags_b: dict) -> bool:
    """Scores are only comparable when both runs were evaluated on the same test data."""
    return tags_a.get("test_data_version") == tags_b.get("test_data_version")


def current_production(client: MlflowClient, model_name: str):
    """The version behind the 'production' alias, or None if there is none yet."""
    try:
        return client.get_model_version_by_alias(model_name, "production")
    except MlflowException:
        return None


def get_or_create_version(client: MlflowClient, model_name: str, run, tags: dict):
    """One registry version per training run, so re-running is safe."""
    if not client.search_registered_models(filter_string=f"name='{model_name}'"):
        client.create_registered_model(model_name, description="LoRA adapter for text-to-SQL")

    existing = client.search_model_versions(f"name='{model_name}' and run_id='{run.info.run_id}'")
    if existing:
        return existing[0]
    return client.create_model_version(
        model_name, source=f"{run.info.artifact_uri}/adapter", run_id=run.info.run_id, tags=tags
    )


def run(profile: str) -> int:
    """Register the latest adapter of `profile`; return its registry version number."""
    params = load_params()
    adapter_dir = profile_paths(profile).adapter
    model_name = registered_model_name(profile, params["model"]["name"])
    run_id = load_run_id(adapter_dir)
    if run_id is None:
        raise QualityGateError(f"No trained adapter in {adapter_dir}: run `make train` first.")

    client = MlflowClient()
    run = client.get_run(run_id)
    metrics, tags = run.data.metrics, run.data.tags

    if MAIN_METRIC not in metrics:
        raise QualityGateError("No evaluation metrics on this run: run `make eval` first.")
    if not passes_gate(metrics):
        raise QualityGateError(
            f"Quality gate failed: {metrics[MAIN_METRIC]:.1%} does not beat the base model "
            f"({metrics['base_execution_match']:.1%}). Not registered."
        )

    # The card travels with the adapter, so the local folder, the registry and the Hub match.
    card_path = adapter_dir / "README.md"
    card_path.write_text(
        render_model_card(model_name, params, run.data.params, metrics, tags, run_id)
    )
    client.log_artifact(run_id, str(card_path), artifact_path="adapter")

    lineage = {k: tags[k] for k in ("git_commit", "data_version", "prompt_version")}
    version = get_or_create_version(client, model_name, run, lineage)
    client.set_registered_model_alias(model_name, "candidate", version.version)

    production = current_production(client, model_name)
    production_run = client.get_run(production.run_id) if production else None

    if production and production.version == version.version:
        status = "already in production"
    elif production_run and not same_test_set(production_run.data.tags, tags):
        status = (
            f"kept as candidate: production v{production.version} was evaluated on a different "
            "test set, so the scores are not comparable"
        )
    elif should_promote(
        metrics[MAIN_METRIC], production_run.data.metrics[MAIN_METRIC] if production_run else None
    ):
        client.set_registered_model_alias(model_name, "production", version.version)
        status = "promoted to production"
    else:
        production_score = production_run.data.metrics[MAIN_METRIC]
        status = f"kept as candidate (production v{production.version} has {production_score:.1%})"

    print(
        f"{model_name} v{version.version}: {metrics[MAIN_METRIC]:.1%} execution accuracy, {status}"
    )
    return int(version.version)


def main() -> None:
    try:
        run(parse_profile("Register the trained adapter in the MLflow Model Registry."))
    except QualityGateError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()

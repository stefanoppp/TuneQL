"""Publish a registered model version to the Hugging Face Hub.

Dry-run by default: shows what would be uploaded and uploads nothing.

    make publish                          # dry-run (smoke profile)
    make publish PROFILE=full CONFIRM=1   # real upload; only full-profile models

Credentials come from environment variables, never from code or config files:
    HF_TOKEN     token with write access
    HF_REPO_ID   target repo, e.g. your-username/text2sql-qwen2.5-0.5b-lora
Locally the Makefile loads them from .env; in CI they are injected as secrets.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
from huggingface_hub import HfApi
from mlflow import MlflowClient

from text2sql.config.params import PROFILES, registered_model_name

# Only what a user needs. training_args.bin is left out on purpose: it is a pickle,
# and loading pickles from the internet can run arbitrary code.
FILES_TO_PUBLISH = {
    "adapter/README.md": "README.md",
    "adapter/adapter_config.json": "adapter_config.json",
    "adapter/adapter_model.safetensors": "adapter_model.safetensors",
    "evaluation/eval.md": "eval.md",
}


def stage_files(artifacts_dir: Path, staging_dir: Path) -> list[Path]:
    """Copy the publishable files into a flat folder, the layout the Hub expects."""
    sources = dict(FILES_TO_PUBLISH)
    for prompt in (artifacts_dir / "prompt").glob("*.yaml"):
        sources[f"prompt/{prompt.name}"] = prompt.name  # the versioned system prompt

    staged = []
    for source, target in sources.items():
        path = artifacts_dir / source
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {source}")
        staged.append(Path(shutil.copy(path, staging_dir / target)))
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--alias", default="production", help="registry alias to publish")
    parser.add_argument("--confirm", action="store_true", help="really upload to the Hub")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "")
    repo_id = os.environ.get("HF_REPO_ID", "")

    model_name = registered_model_name(args.profile)
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, args.alias)
    tag = f"v{version.version}"

    with tempfile.TemporaryDirectory() as tmp:
        artifacts_dir = Path(
            mlflow.artifacts.download_artifacts(run_id=version.run_id, dst_path=tmp)
        )
        staging_dir = Path(tmp) / "staging"
        staging_dir.mkdir()
        staged = stage_files(artifacts_dir, staging_dir)

        print(f"Model:   {model_name} {tag} (alias '{args.alias}', run {version.run_id})")
        print(f"Target:  {repo_id or '<HF_REPO_ID not set>'}  tag {tag}")
        for path in staged:
            print(f"  {path.name:<28} {path.stat().st_size / 1e6:8.2f} MB")

        if not args.confirm:
            print("\nDry-run: nothing uploaded. Run `make publish CONFIRM=1` to publish.")
            return

        if args.profile != "full":
            raise SystemExit("Only full-profile models are published: run with PROFILE=full.")
        if not (token and repo_id):
            raise SystemExit("Set HF_TOKEN and HF_REPO_ID (see .env.example) to publish.")

        api = HfApi(token=token)
        api.create_repo(repo_id, exist_ok=True)
        api.upload_folder(
            folder_path=staging_dir, repo_id=repo_id, commit_message=f"{model_name} {tag}"
        )
        api.create_tag(repo_id, tag=tag, exist_ok=True)
        print(f"\nPublished https://huggingface.co/{repo_id}/tree/{tag}")


if __name__ == "__main__":
    main()

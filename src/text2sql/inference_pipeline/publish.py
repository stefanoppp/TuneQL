"""Publish a registered model version to the Hugging Face Hub.

Dry-run by default: shows what would be uploaded and uploads nothing.

    make publish                          # dry-run (smoke profile)
    make publish PROFILE=full CONFIRM=1   # real upload

One Hub repo holds every profile, each on its own branch so they never mix:
    full   -> branch `main` (what users download by default), tags v1, v2, ...
    smoke  -> branch `smoke`, tags smoke-v1, smoke-v2, ...

Credentials come from environment variables, never from code or config files:
    HF_TOKEN     token with write access
    HF_REPO_ID   target repo, e.g. your-username/TuneQL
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

from text2sql.config.params import PROFILES, load_params, registered_model_name

MAIN_PROFILE = "full"  # the only profile published to `main`

SMOKE_NOTICE = """\
> **Smoke build** (branch `{branch}`): trained on a tiny sample only to check that the
> pipeline works end to end. Its scores are not meaningful: use the `main` branch.
"""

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


def hub_revision(profile: str, version: str) -> tuple[str, str]:
    """Branch and tag for a registry version: `full` goes to `main`, other profiles to
    a branch named after the profile, with a prefixed tag so versions never collide."""
    if profile == MAIN_PROFILE:
        return "main", f"v{version}"
    return profile, f"{profile}-v{version}"


def adapt_model_card(card: str, repo_id: str, branch: str, tag: str) -> str:
    """Point the usage snippet at this exact release, and flag non-main builds."""
    repo = repo_id or "<this-repo>"
    card = card.replace('"<this-repo>"', f'"{repo}", revision="{tag}"')
    if branch != "main":
        card = card.replace("## Usage", SMOKE_NOTICE.format(branch=branch) + "\n## Usage", 1)
    return card


class TagExistsError(RuntimeError):
    """The release tag is taken: moving it silently could point users at the wrong adapter."""


def upload(api: HfApi, staging_dir: Path, repo_id: str, branch: str, tag: str, message: str):
    """Make the branch hold exactly the staged files, then tag that commit.

    Refuses to reuse a tag: after a base-model swap the registry starts again at v1,
    and an old `v1` would still point at an adapter for the previous base model.
    """
    api.create_repo(repo_id, exist_ok=True)
    if tag in {ref.name for ref in api.list_repo_refs(repo_id).tags}:
        raise TagExistsError(
            f"Tag {tag} already exists on {repo_id}. Delete it on the Hub first "
            "(Settings or HfApi.delete_tag) if the new release should replace it."
        )
    if branch != "main":
        api.create_branch(repo_id, branch=branch, exist_ok=True)
    api.upload_folder(
        folder_path=staging_dir,
        repo_id=repo_id,
        revision=branch,
        commit_message=message,
        delete_patterns="*",  # drop files of older releases that are not re-uploaded
    )
    api.create_tag(repo_id, tag=tag, revision=branch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--alias", default="production", help="registry alias to publish")
    parser.add_argument("--confirm", action="store_true", help="really upload to the Hub")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "")
    repo_id = os.environ.get("HF_REPO_ID", "")

    model_name = registered_model_name(args.profile, load_params()["model"]["name"])
    client = MlflowClient()
    version = client.get_model_version_by_alias(model_name, args.alias)
    branch, tag = hub_revision(args.profile, version.version)

    with tempfile.TemporaryDirectory() as tmp:
        artifacts_dir = Path(
            mlflow.artifacts.download_artifacts(run_id=version.run_id, dst_path=tmp)
        )
        staging_dir = Path(tmp) / "staging"
        staging_dir.mkdir()
        staged = stage_files(artifacts_dir, staging_dir)
        card = staging_dir / "README.md"
        card.write_text(adapt_model_card(card.read_text(), repo_id, branch, tag))

        print(f"Model:   {model_name} v{version.version}", end="")
        print(f" (alias '{args.alias}', run {version.run_id})")
        print(f"Target:  {repo_id or '<HF_REPO_ID not set>'}  branch {branch}, tag {tag}")
        for path in staged:
            print(f"  {path.name:<28} {path.stat().st_size / 1e6:8.2f} MB")

        if not args.confirm:
            print(
                f"\nDry-run: nothing uploaded. "
                f"Run `make publish PROFILE={args.profile} CONFIRM=1` to publish."
            )
            return

        if not (token and repo_id):
            raise SystemExit("Set HF_TOKEN and HF_REPO_ID (see .env.example) to publish.")

        upload(HfApi(token=token), staging_dir, repo_id, branch, tag, f"{model_name} {tag}")
        print(f"\nPublished https://huggingface.co/{repo_id}/tree/{tag}")


if __name__ == "__main__":
    main()

"""Build the Hugging Face Space demo (Gradio) and publish it.

Dry-run by default: stages the Space files, lists them with the Space variables, and
uploads nothing.

    make space                                 # dry-run, latest published adapter
    make space CONFIRM=1                       # real upload
    make space ADAPTER_REVISION=v2 CONFIRM=1   # pin another adapter release

The Space code is generic: it is assembled from `space/` (Gradio app, demo logic,
examples, card template) plus the package's shared code (`text2sql.core`,
`text2sql.modeling`), so it prompts, guards and generates exactly like the API.
What it serves is configured through Space variables (`DEMO_*`, see space/settings.py),
derived here from params.yaml (base model + pinned revision) and the API settings
(guardrail limits). They can be changed later in the Space settings without code.

Credentials come from environment variables (loaded from .env by the Makefile):
    HF_TOKEN      token with write access (only to upload)
    HF_REPO_ID    adapter repo the demo loads, e.g. your-username/TuneQL
    HF_SPACE_ID   target Space (optional; default: HF_REPO_ID, a Space and a model
                  repo can share the same name)
"""

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

import text2sql
from text2sql.config.params import load_params
from text2sql.config.settings import ServingSettings

SPACE_SOURCE = Path("space")
SPACE_FILES = ("app.py", "demo.py", "settings.py", "examples.json", "requirements.txt", "README.md")
PACKAGE_DIR = Path(text2sql.__file__).parent
# The part of the package the Space runs: no API, no training, no MLflow.
PACKAGE_FILES = (
    "__init__.py",
    "modeling.py",
    "core/__init__.py",
    "core/guardrails.py",
    "core/output.py",
    "core/prompt.py",
    "core/sql.py",
)
RELEASE_TAG = re.compile(r"^v(\d+)$")  # tags `make publish` puts on `main` releases


def latest_release(tags: list[str]) -> str:
    """The newest `vN` tag: what the demo shows unless a revision is pinned."""
    releases = [(int(m.group(1)), tag) for tag in tags if (m := RELEASE_TAG.match(tag))]
    if not releases:
        raise ValueError("The adapter repo has no release tag (v1, v2, ...): run `make publish`.")
    return max(releases)[1]


def space_variables(
    params: dict, settings: ServingSettings, repo_id: str, revision: str
) -> dict[str, str]:
    """The `DEMO_*` environment variables of the Space (all values are strings)."""
    return {
        "DEMO_ADAPTER_REPO": repo_id,
        "DEMO_ADAPTER_REVISION": revision,
        "DEMO_BASE_MODEL": params["model"]["name"],
        "DEMO_BASE_MODEL_REVISION": params["model"]["revision"],
        "DEMO_MAX_QUESTION_CHARS": str(settings.max_question_chars),
        "DEMO_MAX_SCHEMA_CHARS": str(settings.max_schema_chars),
        "DEMO_MAX_NEW_TOKENS": str(settings.max_new_tokens),
    }


def render_card(template: str, variables: dict[str, str]) -> str:
    """Fill the card's metadata (model links), which the Hub reads before the app runs."""
    return (
        template.replace("{{ADAPTER_REPO}}", variables["DEMO_ADAPTER_REPO"])
        .replace("{{ADAPTER_REVISION}}", variables["DEMO_ADAPTER_REVISION"])
        .replace("{{BASE_MODEL}}", variables["DEMO_BASE_MODEL"])
    )


def stage_space(
    staging_dir: Path, variables: dict[str, str], source_dir: Path = SPACE_SOURCE
) -> list[Path]:
    """Lay out the Space: app files at the root, the shared code as a `text2sql` package."""
    staged = []
    for name in SPACE_FILES:
        staged.append(Path(shutil.copy(source_dir / name, staging_dir / name)))
    for name in PACKAGE_FILES:
        target = staging_dir / "text2sql" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.append(Path(shutil.copy(PACKAGE_DIR / name, target)))

    card = staging_dir / "README.md"
    card.write_text(render_card(card.read_text(), variables))
    return staged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-revision", help="adapter tag to serve (default: latest vN)")
    parser.add_argument("--confirm", action="store_true", help="really upload to the Hub")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or None
    repo_id = os.environ.get("HF_REPO_ID", "")
    space_id = os.environ.get("HF_SPACE_ID") or repo_id
    if not repo_id:
        raise SystemExit("Set HF_REPO_ID (see .env.example): the adapter repo the demo loads.")

    api = HfApi(token=token)
    revision = args.adapter_revision or latest_release(
        [ref.name for ref in api.list_repo_refs(repo_id).tags]
    )
    variables = space_variables(load_params(), ServingSettings(), repo_id, revision)

    with tempfile.TemporaryDirectory() as tmp:
        staging_dir = Path(tmp)
        staged = stage_space(staging_dir, variables)

        print(f"Target: {space_id}  (Space)")
        print("Variables:")
        for key, value in variables.items():
            print(f"  {key}={value}")
        print("Files:")
        for path in staged:
            print(f"  {path.relative_to(staging_dir)}")

        if not args.confirm:
            print("\nDry-run: nothing uploaded. Run `make space CONFIRM=1` to publish.")
            return
        if not token:
            raise SystemExit("Set HF_TOKEN (see .env.example) to publish.")

        # Variables first: the upload triggers the build, which must already see them.
        for key, value in variables.items():
            api.add_space_variable(space_id, key, value)
        api.upload_folder(
            folder_path=staging_dir,
            repo_id=space_id,
            repo_type="space",
            commit_message=f"Demo for {repo_id} {revision}",
        )
        print(f"\nPublished https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()

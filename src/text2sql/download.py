"""Copy the original dataset files, byte for byte, into data/raw/.

data/raw/ is the untouched source of truth: nothing in this project writes to it
except this script. Every transformation reads from here and writes to
data/processed/ instead.

Run through DVC (`make data`), which reads `data.dataset`, `data.revision` and
`data.files` from params.yaml.
"""

import shutil
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

RAW_DIR = Path("data/raw")


def main() -> None:
    with open("params.yaml") as f:
        params = yaml.safe_load(f)["data"]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename in params["files"].values():
        # hf_hub_download checks the file against the hash published on the Hub.
        cached = hf_hub_download(
            repo_id=params["dataset"],
            filename=filename,
            repo_type="dataset",
            revision=params["revision"],
        )
        shutil.copyfile(cached, RAW_DIR / filename)
        print(f"{filename}: {Path(cached).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

"""Check that vLLM serves the same model as the local backend: same questions, same SQL.

Both backends greedy-decode the same prompts, so they should agree; small numeric
differences between kernels (and merged vs. unmerged LoRA weights) can still flip
an occasional token, hence an agreement threshold instead of 100%.

Run with `make parity` while the stack is up (`make up`). Needs a GPU for the
local backend; the vLLM server only needs to be reachable.
"""

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from itertools import islice

from text2sql.config.params import PROFILES, load_params, profile_paths
from text2sql.config.settings import ServingSettings
from text2sql.core.output import extract_sql, normalize_sql
from text2sql.core.prompt import build_messages, load_prompt
from text2sql.inference_pipeline.generators.base import Message, SQLGenerator
from text2sql.inference_pipeline.generators.factory import create_generator


@dataclass
class ParityReport:
    total: int = 0
    matches: int = 0
    mismatches: list[dict] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return self.matches / self.total if self.total else 0.0


async def compare(
    examples: list[tuple[str, list[Message]]],
    reference: SQLGenerator,
    candidate: SQLGenerator,
    max_new_tokens: int,
) -> ParityReport:
    """Ask both backends every (id, conversation) and count identical SQL answers."""
    report = ParityReport()
    for example_id, messages in examples:
        expected = extract_sql((await reference.generate(messages, max_new_tokens)).text)
        actual = extract_sql((await candidate.generate(messages, max_new_tokens)).text)
        report.total += 1
        if normalize_sql(expected) == normalize_sql(actual):
            report.matches += 1
        else:
            report.mismatches.append({"id": example_id, "local": expected, "vllm": actual})
    return report


def load_examples(profile: str, samples: int) -> list[tuple[str, list[Message]]]:
    """The first `samples` test examples, as chat conversations built with the training prompt."""
    prompt = load_prompt(load_params()["train"]["prompt_file"])
    with open(profile_paths(profile).test_file) as f:
        records = [json.loads(line) for line in islice(f, samples)]
    return [(str(r["id"]), build_messages(prompt, r["schema"], r["question"])) for r in records]


async def run(profile: str, samples: int, min_agreement: float) -> bool:
    """Compare both backends on `samples` test questions; True if they agree enough."""
    # Backends set explicitly: API_INFERENCE_BACKEND in .env must not change them.
    local = create_generator(ServingSettings(inference_backend="local", profile=profile))
    vllm = create_generator(ServingSettings(inference_backend="vllm", profile=profile))
    try:
        report = await compare(
            load_examples(profile, samples), local, vllm, load_params()["eval"]["max_new_tokens"]
        )
    finally:
        await local.aclose()
        await vllm.aclose()

    for mismatch in report.mismatches:
        print(json.dumps(mismatch, ensure_ascii=False))
    passed = report.agreement >= min_agreement
    print(
        f"Agreement local vs vLLM: {report.matches}/{report.total} = {report.agreement:.1%} "
        f"(threshold {min_agreement:.0%}): {'PASS' if passed else 'FAIL'}"
    )
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare local and vLLM answers on test data.")
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--min-agreement", type=float, default=0.9)
    args = parser.parse_args()
    if not asyncio.run(run(args.profile, args.samples, args.min_agreement)):
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Charts of an evaluation run, for the README: `make charts PROFILE=full`.

Reads reports/<profile>/predictions.jsonl (written by `make eval`) and the loss
curves of the training run from MLflow; writes PNG files to docs/assets/results/.
Everything is recomputed from those files, so the charts never drift from the report.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display needed

import matplotlib.pyplot as plt  # noqa: E402

from text2sql.config.params import parse_profile, profile_paths  # noqa: E402
from text2sql.tracking import load_run_id  # noqa: E402
from text2sql.training_pipeline.metrics import summarize  # noqa: E402
from text2sql.training_pipeline.report import by_complexity  # noqa: E402

OUTPUT_DIR = Path("docs/assets/results")

# Validated categorical slots (colorblind-safe on white); text never uses them.
BLUE, AQUA, ORANGE = "#257de0", "#00b894", "#f47230"
BASE_SHADE = "#a9c9f0"  # light step of the same blue: base vs fine-tuned is one hue, two shades
GRAY, TEXT, MUTED, GRID = "#c8c8c8", "#191919", "#666666", "#e6e6e6"

OVERALL = {
    "execution_match": "Execution accuracy",
    "executes": "SQL that runs",
    "exact_match": "Exact match",
}


def load_predictions(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def paired_outcomes(predictions: list[dict]) -> dict[str, int]:
    """How each test question moved between the base and the fine-tuned model."""
    counts = {"both_correct": 0, "fixed": 0, "broken": 0, "both_wrong": 0}
    for p in predictions:
        base, tuned = p["base"]["execution_match"], p["fine_tuned"]["execution_match"]
        key = {
            (True, True): "both_correct",
            (False, True): "fixed",
            (True, False): "broken",
            (False, False): "both_wrong",
        }[(bool(base), bool(tuned))]
        counts[key] += 1
    return counts


def complexity_rows(predictions: list[dict]) -> list[tuple[str, int, float, float]]:
    """(complexity, n, base accuracy, fine-tuned accuracy), best fine-tuned class first."""
    base = by_complexity([p["base"] for p in predictions])
    tuned = by_complexity([p["fine_tuned"] for p in predictions])
    rows = [(name, n, base[name][0], tuned[name][0]) for name, (_, n) in base.items()]
    return sorted(rows, key=lambda row: row[3], reverse=True)


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _dumbbell(ax, labels: list[str], base: list[float], tuned: list[float]) -> None:
    """One row per item: base (light) -> fine-tuned (dark), values as labels."""
    y = list(range(len(labels)))[::-1]
    for yi, b, t in zip(y, base, tuned, strict=True):
        ax.plot([b, t], [yi, yi], color=GRAY, linewidth=2, zorder=1)
        ax.scatter([b], [yi], s=90, color=BASE_SHADE, edgecolor="white", linewidth=2, zorder=2)
        ax.scatter([t], [yi], s=90, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(
            f"{b:.1%}",
            (b, yi),
            xytext=(-9 if b <= t else 9, 0),
            textcoords="offset points",
            ha="right" if b <= t else "left",
            va="center",
            color=MUTED,
            fontsize=9,
        )
        ax.annotate(
            f"{t:.1%}",
            (t, yi),
            xytext=(9 if t >= b else -9, 0),
            textcoords="offset points",
            ha="left" if t >= b else "right",
            va="center",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )
    ax.set_yticks(y, labels, color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    _style(ax)
    ax.scatter([], [], s=60, color=BASE_SHADE, label="Base model")
    ax.scatter([], [], s=60, color=BLUE, label="Fine-tuned (LoRA)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )


def plot_overall(predictions: list[dict], path: Path) -> None:
    base = summarize([p["base"] for p in predictions])
    tuned = summarize([p["fine_tuned"] for p in predictions])
    fig, ax = plt.subplots(figsize=(7, 2.2))
    _dumbbell(ax, list(OVERALL.values()), [base[k] for k in OVERALL], [tuned[k] for k in OVERALL])
    ax.set_title(
        f"Base vs fine-tuned on {len(predictions):,} test questions",
        loc="left",
        color=TEXT,
        fontsize=11,
        pad=28,
    )
    _save(fig, path)


def plot_complexity(predictions: list[dict], path: Path) -> None:
    rows = complexity_rows(predictions)
    labels = [f"{name.replace('_', ' ')}  (n={n:,})" for name, n, _, _ in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _dumbbell(ax, labels, [r[2] for r in rows], [r[3] for r in rows])
    ax.set_title(
        "Execution accuracy by query complexity", loc="left", color=TEXT, fontsize=11, pad=28
    )
    _save(fig, path)


def plot_paired(predictions: list[dict], path: Path) -> None:
    counts = paired_outcomes(predictions)
    total = sum(counts.values())
    segments = [
        ("both_correct", "Correct before and after", BLUE),
        ("fixed", "Fixed by fine-tuning", AQUA),
        ("broken", "Broken by fine-tuning", ORANGE),
        ("both_wrong", "Wrong before and after", GRAY),
    ]
    fig, ax = plt.subplots(figsize=(7, 1.7))
    left = 0
    for key, label, color in segments:
        width = counts[key] / total
        # A white edge leaves a gap between segments, so they read apart.
        ax.barh(
            0,
            width,
            left=left,
            height=0.5,
            color=color,
            edgecolor="white",
            linewidth=2,
            label=f"{label}: {counts[key]:,} ({width:.0%})",
        )
        left += width
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.3, 0.3)
    ax.axis("off")
    # Segments are too narrow for inline labels: a legend (in bar order) carries the counts.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )
    ax.set_title(
        f"Per-question change on {total:,} test questions", loc="left", color=TEXT, fontsize=11
    )
    _save(fig, path)


def plot_losses(history: dict[str, list[tuple[int, float]]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3))
    labels = {"train_loss": "Train loss", "validation_loss": "Validation loss"}
    for (key, points), color in zip(history.items(), (BLUE, ORANGE), strict=True):
        steps, values = zip(*points, strict=True)
        # Validation is logged rarely: markers show where each value was measured.
        ax.plot(
            steps,
            values,
            color=color,
            linewidth=2,
            marker="o" if len(steps) < 20 else None,
            markersize=5,
            label=f"{labels[key]} (final {values[-1]:.3f})",
        )
    # The curves end almost together, so a legend reads better than end labels.
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Training step", color=MUTED)
    ax.set_title("Loss during fine-tuning (1 epoch)", loc="left", color=TEXT, fontsize=11)
    ax.margins(x=0.02)
    _save(fig, path)


def loss_history(run_id: str) -> dict[str, list[tuple[int, float]]]:
    from mlflow import MlflowClient

    client = MlflowClient()
    return {
        key: [(m.step, m.value) for m in client.get_metric_history(run_id, key)]
        for key in ("train_loss", "validation_loss")
    }


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    profile = parse_profile(__doc__)
    paths = profile_paths(profile)
    predictions = load_predictions(paths.reports / "predictions.jsonl")
    out = OUTPUT_DIR if profile == "full" else OUTPUT_DIR / profile

    plot_overall(predictions, out / "overall.png")
    plot_complexity(predictions, out / "complexity.png")
    plot_paired(predictions, out / "paired.png")
    run_id = load_run_id(paths.adapter)
    if run_id:
        plot_losses(loss_history(run_id), out / "loss.png")
    else:
        print(f"No training run recorded in {paths.adapter}: loss chart skipped.")
    print(f"Charts written to {out}/")


if __name__ == "__main__":
    main()

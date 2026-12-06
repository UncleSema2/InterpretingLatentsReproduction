import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.axes import Axes

LABELS = {
    "prosqa-coconut": "ProsQA Coconut",
    "prosqa-pat": "ProsQA PaT",
    "gsm-coconut": "GSM8K-Aug Coconut",
}
REFERENCE = {
    "prosqa-coconut": (98.0, 97.8),
    "prosqa-pat": (95.4, 95.6),
    "gsm-coconut": (35.7, 7.7),
}
COLORS = dict(zip(LABELS, ("#1d6b73", "#c25536", "#4e5681"), strict=True))
CONTROL_COLORS = {"gradient": "#1d6b73", "random": "#c25536"}


def interval(ax: Axes, x: list[int], stats: list[dict[str, Any]], label: str, color: str) -> None:
    means = [stat["mean"] for stat in stats]
    low, high = zip(*(stat["ci95"] for stat in stats), strict=True)
    ax.plot(x, means, marker="o", label=label, color=color)
    ax.fill_between(x, low, high, color=color, alpha=0.16)


def finish(figure, output: Path, name: str) -> None:
    figure.savefig(output / f"{name}.svg", bbox_inches="tight")
    plt.close(figure)


def bfs_plot(metrics: dict[str, Any], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    fields = ("entropy", "candidate_mass", "target_mass")
    titles = ("Normalized entropy", "Frontier probability mass", "Target-reaching mass")
    for ax, field, title in zip(axes, fields, titles, strict=True):
        for recipe, result in metrics.items():
            if "bfs" not in result:
                continue
            points = [(int(k), value[field]) for k, value in result["bfs"].items() if value]
            interval(
                ax,
                [k for k, _ in points],
                [value for _, value in points],
                LABELS[recipe],
                COLORS[recipe],
            )
        ax.set(title=title, xlabel="Thought step", xticks=list(range(5)), ylim=(0, 1))
    axes[0].legend(frameon=False)
    finish(figure, output, "bfs")


def removal_plot(metrics: dict[str, Any], output: Path) -> None:
    figure, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    for index, (recipe, result) in enumerate(metrics.items()):
        difference = result["thought_removal"]["difference"]
        mean = difference["mean"] * 100
        low, high = (bound * 100 for bound in difference["ci95"])
        ax.errorbar(
            mean,
            index,
            xerr=[[max(0, mean - low)], [max(0, high - mean)]],
            fmt="o",
            capsize=4,
            color=COLORS[recipe],
        )
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1)
    ax.set(
        yticks=list(range(len(metrics))),
        yticklabels=[LABELS[k] for k in metrics],
        xlabel="Paired accuracy change, six minus zero thoughts (percentage points)",
    )
    ax.invert_yaxis()
    finish(figure, output, "thought-removal")


def subspace_plots(metrics: dict[str, Any], output: Path) -> None:
    coconut = {key: value for key, value in metrics.items() if "subspaces" in value}
    for split in ("test", "valid"):
        figure, axes = plt.subplots(
            len(coconut), 3, figsize=(11, 2.65 * len(coconut)), layout="constrained", squeeze=False
        )
        for (recipe, result), row in zip(coconut.items(), axes, strict=True):
            controls = result["subspaces"][split]
            for name, control in controls.items():
                color = CONTROL_COLORS[name]
                conditions = control["conditions"]
                ticks = list(range(len(conditions)))
                for ax, field in zip(row[:2], ("accuracy", "flip_rate"), strict=True):
                    interval(
                        ax,
                        ticks,
                        [condition[field] for condition in conditions.values()],
                        name,
                        color,
                    )
                    ax.set(
                        xticks=ticks,
                        xticklabels=list(conditions),
                        xlabel="Projection scale α",
                        ylim=(0, 1),
                    )
                row[2].plot(
                    range(5), control["adjacent_overlap"], marker="o", color=color, label=name
                )
            row[0].set_ylabel(LABELS[recipe])
            row[2].set(
                xlabel="Adjacent recurrence inputs",
                xticks=list(range(5)),
                xticklabels=[f"{t}–{t + 1}" for t in range(5)],
                ylim=(0, 1),
            )
        for ax, title in zip(
            axes[0], ("Accuracy", "Answer flip rate", "Subspace overlap"), strict=True
        ):
            ax.set_title(title)
        axes[0, 2].legend(frameon=False)
        figure.suptitle("Gradient bases fitted on " + ("test" if split == "test" else "validation"))
        finish(figure, output, f"subspaces-{split}")


def markdown(metrics: dict[str, Any], output: Path, plots: list[str]) -> None:
    lines = [
        "# Held-out GPT-2 results",
        "",
        "Accuracy is shown in percent. Differences and 95% paired bootstrap intervals use percentage points.",
        "",
        "| Run | n | Six thoughts | Zero thoughts | Paired difference [95% CI] | McNemar p | Paper six / zero |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for recipe, result in metrics.items():
        stats = result["thought_removal"]
        six, zero, difference = (stats[key] for key in ("six", "zero", "difference"))
        low, high = (bound * 100 for bound in difference["ci95"])
        reference = REFERENCE[recipe]
        lines.append(
            f"| {LABELS[recipe]} | {six['n']} | {six['mean']:.2%} | {zero['mean']:.2%} | "
            f"{difference['mean'] * 100:+.2f} [{low:+.2f}, {high:+.2f}] | "
            f"{stats['mcnemar_p']:.4g} | {reference[0]:.1f} / {reference[1]:.1f} |"
        )
    for name in plots:
        lines.extend(("", f"![{name}](./{name}.svg)"))
    (output / "results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the figures and results table")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipes", choices=LABELS, nargs="+", default=list(LABELS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = {
        name: json.loads((args.results / name / "metrics.json").read_text())
        for name in args.recipes
    }
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"}
    )
    plots = []
    if any("bfs" in result for result in metrics.values()):
        bfs_plot(metrics, args.output)
        plots.append("bfs")
    removal_plot(metrics, args.output)
    plots.append("thought-removal")
    if any("subspaces" in result for result in metrics.values()):
        subspace_plots(metrics, args.output)
        plots.extend(("subspaces-test", "subspaces-valid"))
    markdown(metrics, args.output, plots)


if __name__ == "__main__":
    main()

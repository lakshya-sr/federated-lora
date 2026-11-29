"""Summarize Dolly JSONL runs and plot perplexity curves across seeds."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


METHODS = {
    "central": "Centralized LoRA",
    "fedit": "FedIT-style",
    "compact": "Compact SVD",
    "ffa-lora": "FFA-LoRA",
    "flora": "FLoRA",
    "flexlora": "FlexLoRA",
}
DEFAULT_METHODS = ("central", "fedit", "compact")
METRICS = {"global_perplexity": "Global", "worst_client_perplexity": "Worst client"}


def _read_curve(path: Path) -> dict[int, dict]:
    curve = {}
    supervised_tokens = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        supervised_tokens += row.get("supervised_tokens", 0)
        if "global_perplexity" in row:
            if not all(isfinite(row[metric]) for metric in METRICS):
                raise ValueError(f"non-finite evaluation in {path}")
            curve[row["version"]] = {
                **{metric: row[metric] for metric in METRICS},
                "supervised_tokens": supervised_tokens,
                "global_validation_examples": row["global_validation_examples"],
            }
    if 0 not in curve or len(curve) < 2:
        raise ValueError(f"missing initial or final evaluation in {path}")
    return curve


def aggregate_runs(
    directory: Path, seeds: list[int], methods: tuple[str, ...] = DEFAULT_METHODS
) -> dict:
    summary = {}
    for method in methods:
        curves = [_read_curve(directory / f"seed{seed}-{method}.jsonl") for seed in seeds]
        versions = sorted(set.intersection(*(set(curve) for curve in curves)))
        if len(versions) < 2:
            raise ValueError(f"the {method} runs have no shared post-training evaluation")
        points = []
        for version in versions:
            point = {"version": version}
            for metric in (*METRICS, "supervised_tokens"):
                values = [curve[version][metric] for curve in curves]
                point[metric] = {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}
            points.append(point)
        summary[method] = {
            "seeds": seeds,
            "global_validation_examples": [
                curve[0]["global_validation_examples"] for curve in curves
            ],
            "points": points,
        }
    return summary


def plot(summary: dict, output: Path) -> None:
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, len(METRICS), figsize=(10, 4.6), layout="constrained")
    style = {
        "central": ("#355c9b", "o"),
        "fedit": ("#ad641d", "s"),
        "compact": ("#177b68", "^"),
        "ffa-lora": ("#85529e", "D"),
        "flora": ("#b64b64", "P"),
        "flexlora": ("#667318", "X"),
    }
    for axis, (metric, title) in zip(axes, METRICS.items(), strict=True):
        for method, result in summary.items():
            color, marker = style[method]
            points = result["points"]
            x = [point["version"] for point in points]
            y = [point[metric]["mean"] for point in points]
            sd = [point[metric]["std"] for point in points]
            axis.plot(x, y, marker=marker, label=METHODS[method], color=color)
            axis.fill_between(
                x,
                [max(0, value - spread) for value, spread in zip(y, sd)],
                [value + spread for value, spread in zip(y, sd)],
                color=color,
                alpha=0.14 if len(summary) <= 3 else 0.08,
            )
        axis.set(title=title, xlabel="Model updates", ylabel="Perplexity")
        axis.grid(alpha=0.24)
        axis.spines[["top", "right"]].set_visible(False)
    samples = next(iter(summary.values()))["global_validation_examples"]
    seed_label = "seed" if len(samples) == 1 else "seeds"
    figure.suptitle(
        f"TinyStories-1M on Dolly-15k | {len(samples)} {seed_label}, "
        f"{samples[0]} global validation examples per seed"
    )
    axes[0].legend(frameon=False, fontsize=8 if len(summary) > 3 else None)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=DEFAULT_METHODS)
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct non-negative values")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must contain distinct methods")
    summary = aggregate_runs(args.directory, args.seeds, tuple(args.methods))
    plot(summary, args.directory / "curves.png")
    (args.directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

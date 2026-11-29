"""Validate and plot the matched dropout-rate sweep."""

import argparse
import json
from dataclasses import asdict
from math import isclose
from pathlib import Path

from .dropout_report import METRICS, _mean_by_client, _read_run, _stats, paired_perplexity
from .dropout_study import SWEEP_PATTERNS, SWEEP_RATES, sweep_condition, sweep_configs


def summarize(directory: Path) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    seeds = settings["seeds"]
    precision_profile = settings.get("precision_profile", "fp32")
    reference = settings["runs"][str(seeds[0])]["zero"]
    runs: dict[str, dict] = {}
    for seed in seeds:
        configs = settings["runs"][str(seed)]
        expected = sweep_configs(seed, reference["ticks"], reference["example_cap"], reference["clip_norm"])
        if configs != {name: asdict(config) for name, config in expected.items()}:
            raise ValueError(f"seed {seed} does not match the sweep configuration")
        reference_run = _read_run(
            directory / f"seed{seed}-zero.jsonl", configs["zero"], precision_profile=precision_profile,
        )
        runs.setdefault("zero", {})[seed] = reference_run
        for name, config in configs.items():
            if name == "zero":
                continue
            run = _read_run(directory / f"seed{seed}-{name}.jsonl", config, precision_profile=precision_profile)
            if run["supervised_tokens"] != reference_run["supervised_tokens"] or any(
                not isclose(run["initial"][metric], reference_run["initial"][metric], rel_tol=1e-6)
                for metric in METRICS
            ):
                raise ValueError(f"unmatched initial model or training budget for seed {seed}, {name}")
            runs.setdefault(name, {})[seed] = run

    conditions = {}
    for name, entries in runs.items():
        values = list(entries.values())
        losses = _mean_by_client(values, "dropped_by_client")
        conditions[name] = {
            "final": {metric: _stats([run["final"][metric] for run in values]) for metric in METRICS},
            "per_client_perplexity": [
                _stats(list(client)) for client in zip(*(run["per_client_perplexity"] for run in values), strict=True)
            ],
            "perplexity_vs_zero": paired_perplexity(entries, runs["zero"]),
            "adapter_upload_bytes": _stats([run["adapter_upload_bytes"] for run in values]),
            "observed_dropout_percent": 100 * sum(losses) / (len(losses) * reference["ticks"]),
            "mean_dropped_by_client": losses,
            "mean_accepted_by_client": _mean_by_client(values, "accepted_by_client"),
            "per_seed": entries,
        }
    correlated_vs_random = {
        rate: paired_perplexity(
            runs[sweep_condition("correlated", rate)], runs[sweep_condition("random", rate)]
        )
        for rate in SWEEP_RATES
    }
    return {
        "settings": settings, "conditions": conditions,
        "correlated_vs_random": correlated_vs_random,
    }


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    settings = report["settings"]
    seeds = settings["seeds"]
    ticks = settings["runs"][str(seeds[0])]["zero"]["ticks"]
    conditions = report["conditions"]
    styles = (
        ("Random", "#276998", "o", -0.8),
        ("Bursty", "#117966", "s", 0),
        ("Capability-correlated", "#a54d23", "^", 0.8),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained")
    panels = zip(axes.flat, METRICS, ("Global", "Worst client", "Slowest client"))
    for axis, metric, label in panels:
        axis.axhline(0, color="#82909e", linewidth=0.8)
        for pattern, (name, color, marker, offset) in zip(SWEEP_PATTERNS, styles, strict=True):
            points = [
                conditions[sweep_condition(pattern, rate)]["perplexity_vs_zero"][metric]["percent_difference"]
                for rate in SWEEP_RATES
            ]
            axis.errorbar(
                [rate + offset for rate in SWEEP_RATES], [point["mean"] for point in points],
                yerr=[point["std"] for point in points], label=name, color=color, marker=marker, capsize=3,
            )
        axis.set(title=label, ylabel="Perplexity change vs. 0% (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)

    participation = axes[1, 1]
    all_client_rates = [
        conditions[sweep_condition("random", rate)]["observed_dropout_percent"] for rate in SWEEP_RATES
    ]
    participation.plot(SWEEP_RATES, all_client_rates, "--", color="#82909e", label="All-client rate")
    for pattern, (name, color, marker, _) in zip(SWEEP_PATTERNS, styles, strict=True):
        points = [conditions[sweep_condition(pattern, rate)] for rate in SWEEP_RATES]
        losses = [100 * point["mean_dropped_by_client"][-1] / ticks for point in points]
        participation.plot(SWEEP_RATES, losses, label=name, color=color, marker=marker)
    participation.set(title="Slowest client’s upload losses", ylabel="Dropped uploads (%)", ylim=(-4, 104))
    participation.legend(frameon=False, fontsize=8)

    for axis in axes.flat:
        axis.set(xticks=SWEEP_RATES, xticklabels=[f"{rate}%" for rate in SWEEP_RATES])
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    seed_label = "seed" if len(seeds) == 1 else "seeds"
    fig.suptitle(f"Upload dropout by pattern and rate\nTinyStories-1M on Dolly-15k · {len(seeds)} {seed_label}")
    fig.supxlabel("Requested upload dropout rate\nPerplexity bars show one sample SD of within-seed changes.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    plot(report, args.directory / "sweep.png")
    (args.directory / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

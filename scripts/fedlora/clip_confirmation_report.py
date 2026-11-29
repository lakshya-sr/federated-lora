"""Verify the locked clipping confirmation and summarize paired schedule effects."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .clip_confirmation import BOUNDS, CANDIDATE, confirmation_path, confirmation_settings
from .clip_study import REFERENCE, REFINEMENT, _read_run, run_path
from .dropout_report import _stats
from .matched_report import _split_sizes


METRICS = ("global_perplexity_percent", "worst_client_perplexity_percent", "gini_change")


def _case_metrics(run: dict) -> dict:
    return {
        "global_perplexity": run["final"]["global_perplexity"],
        "worst_client_perplexity": run["final"]["worst_client_perplexity"],
        **{key: run[key] for key in ("gini", "accepted", "clipped", "stale", "dropped")},
    }


def summarize(directory: Path, reference: Path, policy: Path, original: Path, refinement: Path, data: Path) -> dict:
    settings, matched = confirmation_settings(reference, policy, original, refinement, data)
    if json.loads((directory / "study.json").read_text(encoding="utf-8")) != settings:
        raise ValueError("the confirmation lock does not match the reference settings")
    pairs = []
    split_means = {}
    for seed in matched["seeds"]:
        sizes = _split_sizes(data, seed, matched["split_manifest_sha256"][str(seed)])
        tuning, _ = _read_run(
            run_path(directory, policy, seed, "tune", REFERENCE),
            matched, seed, "tune", REFERENCE, sizes, REFINEMENT,
        )
        split_pairs = []
        observed_schedules = set()
        for outage_seed in settings["outage_seeds"][str(seed)]:
            cases = {}
            reference_trace = None
            for bound in BOUNDS:
                path = confirmation_path(directory, seed, outage_seed, bound)
                run, trace = _read_run(
                    path, matched, seed, "stress", bound, sizes, REFINEMENT, outage_seed=outage_seed,
                )
                if reference_trace is None:
                    reference_trace = trace
                    lost_slots = frozenset((tick, client) for tick, dropped, _ in trace for client in dropped)
                    if lost_slots in observed_schedules:
                        raise ValueError(f"duplicate realized outage schedule for split {seed}")
                    observed_schedules.add(lost_slots)
                if (
                    trace != reference_trace or run["training_tokens_by_tick"] != tuning["training_tokens_by_tick"]
                    or any(not isclose(value, tuning["initial"][key], rel_tol=1e-8)
                           for key, value in run["initial"].items())
                ):
                    raise ValueError(f"split {seed}, outage seed {outage_seed}, bound {bound} differs from its pair")
                cases[bound] = _case_metrics(run)
            controls, candidate = cases[REFERENCE], cases[CANDIDATE]
            differences = {
                f"{metric}_percent": 100 * (candidate[metric] / controls[metric] - 1)
                for metric in ("global_perplexity", "worst_client_perplexity")
            }
            differences["gini_change"] = candidate["gini"] - controls["gini"]
            split_pairs.append({
                "split_seed": seed, "outage_seed": outage_seed, "cases": cases, "differences": differences,
            })
        pairs.extend(split_pairs)
        split_means[str(seed)] = {
            key: mean(pair["differences"][key] for pair in split_pairs) for key in METRICS
        }

    paired = {key: _stats([row[key] for row in split_means.values()]) for key in METRICS}
    allowance = settings["max_gini_increase"]
    return {
        "settings": settings, "matched_settings": matched, "pairs": pairs, "split_means": split_means,
        "paired_split_summary": paired,
        "within_mean_allowance": paired["gini_change"]["mean"] <= allowance,
        "pairs_within_allowance": sum(pair["differences"]["gini_change"] <= allowance for pair in pairs),
    }


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    splits = report["split_means"]
    pairs = report["pairs"]
    panels = (
        ("worst_client_perplexity_percent", "Worst-client holdout perplexity", "Paired perplexity change (%)"),
        ("gini_change", "Client influence inequality", "Paired Gini change"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.5), sharey=True, layout="constrained")
    for axis, (metric, title, xlabel) in zip(axes, panels, strict=True):
        axis.axvline(0, color="#72808d", linewidth=0.9)
        if metric == "gini_change":
            allowance = report["settings"]["max_gini_increase"]
            axis.axvline(allowance, color="#a64e30", linestyle="--", label=f"{allowance:.3f} allowance")
        for index, (seed, group) in enumerate(splits.items()):
            points = [pair["differences"][metric] for pair in pairs if str(pair["split_seed"]) == seed]
            axis.scatter(points, [index - 0.13, index + 0.13], color="#649b92", s=28, zorder=3)
            axis.scatter(group[metric], index, color="#145f57", marker="D", s=30, zorder=4)
        pooled = report["paired_split_summary"][metric]
        axis.errorbar(pooled["mean"], len(splits), xerr=pooled["std"], color="#20434d", marker="D", capsize=4)
        axis.set(title=title, xlabel=xlabel)
        axis.grid(axis="x", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(frameon=False, loc="lower right", fontsize=8)
    axes[0].set(yticks=range(len(splits) + 1), yticklabels=[*(f"Dolly seed {seed}" for seed in splits), "Across splits"])
    axes[0].set_ylim(len(splits) + 0.45, -0.5)
    fig.suptitle("Clipping bound 0.75 versus 0.5 at 50% correlated dropout")
    fig.supxlabel("Dots show individual schedules. Diamonds show means. Error bars show one sample SD across splits.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_results(report: dict, directory: Path) -> None:
    settings = report["settings"]
    matched = report["matched_settings"]
    paired = report["paired_split_summary"]
    worst = paired["worst_client_perplexity_percent"]
    global_change = paired["global_perplexity_percent"]
    gini = paired["gini_change"]
    seeds = ", ".join(map(str, matched["seeds"]))
    allowance = settings["max_gini_increase"]
    pairs = report["pairs"]
    status = "met" if report["within_mean_allowance"] else "exceeded"
    lines = [
        "# Clipping bound confirmation", "",
        f"FP32 TinyStories 2K with compact SVD, {matched['ticks']} training ticks and complete Dolly-15k "
        f"holdout evaluation on splits {seeds}. Bound {CANDIDATE} was locked before training. "
        f"Each split used two fresh schedules with 50% capability-correlated upload loss, paired across both bounds.", "",
        f"Relative to {REFERENCE}, bound {CANDIDATE} changed worst-client perplexity by "
        f"**{worst['mean']:+.1f}%** ± {worst['std']:.1f}% and global perplexity by "
        f"{global_change['mean']:+.1f}% ± {global_change['std']:.1f}%. Mean influence Gini changed by "
        f"**{gini['mean']:+.4f}** ± {gini['std']:.4f} and {status} the {allowance:.3f} allowance. "
        f"{report['pairs_within_allowance']} of {len(pairs)} individual schedules were within the same allowance.", "",
        "The averages first combine the two schedules within each Dolly split. The reported SD is across the "
        f"{len(report['split_means'])} split averages.", "",
        "| Dolly seed | Outage seed | Worst-client perplexity at 0.5 | Worst-client perplexity at 0.75 | Paired Gini change |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        baseline, candidate = (pair["cases"][bound] for bound in BOUNDS)
        lines.append(
            f"| {pair['split_seed']} | {pair['outage_seed']} | {baseline['worst_client_perplexity']:.1f} | "
            f"{candidate['worst_client_perplexity']:.1f} | {pair['differences']['gini_change']:+.4f} |"
        )
    lines.extend(["", "[Paired chart](confirmation.png) · [Locked settings](study.json) · [Metrics](summary.json)", ""])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--policy", type=Path, default=Path("outputs/policy-ablation"))
    parser.add_argument("--original", type=Path, default=Path("outputs/clipping-study"))
    parser.add_argument("--refinement", type=Path, default=Path("outputs/clipping-refinement"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    report = summarize(args.directory, args.reference, args.policy, args.original, args.refinement, args.dataset_root)
    plot(report, args.directory / "confirmation.png")
    write_results(report, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

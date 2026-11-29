"""Validate study traces and report held-out perplexity and convergence."""

import argparse
import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

from .dropout_report import _stats
from .matched_study import METHODS, case_config, case_profiles
from .profiles import lost_uploads
from .report import METHODS as LABELS
from .simulation import RunConfig


SPLITS = ("global", "client_0", "client_1", "client_2", "client_3", "client_4")
METRICS = ("global_perplexity", "worst_client_perplexity")


def _split_sizes(data: Path, seed: int, fingerprint: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    raw = (data / f"dolly-seed{seed}" / "splits.json").read_bytes()
    if sha256(raw).hexdigest() != fingerprint:
        raise ValueError(f"seed {seed} split manifest differs from the study")
    split = json.loads(raw)
    return (
        len(split["global_validation"]),
        tuple(len(client["validation"]) for client in split["clients"]),
        tuple(len(client["train"]) for client in split["clients"]),
    )


def _read_case(
    path: Path, seed: int, case: list[str], settings: dict, sizes, loss_delta: float, *,
    config: RunConfig | None = None, outage_seed: int | None = None,
) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    method, condition, layout = case
    ticks = settings["ticks"]
    global_size, local_sizes, counts = sizes
    profiles = case_profiles(counts, method, layout)
    end = ticks
    if method != "central":
        config = config if config is not None else case_config(seed, ticks, method, condition)
        if (config.seed, config.ticks, config.method, config.outages) != (seed, ticks, method, condition):
            raise ValueError(f"the supplied configuration differs from the case in {path}")
        if not config.synchronous:
            end += max(profile.delay_ticks for profile in profiles)
        schedule_seed = seed if outage_seed is None else outage_seed
        expected_drops = lost_uploads(profiles, ticks, config.outages, config.dropout_rate, schedule_seed)
        observed_drops = {(row["tick"], client) for row in rows for client in row.get("dropped", ())}
        if (
            observed_drops != expected_drops or any(row.get("missing") or row.get("invalid") for row in rows)
            or rows[0]["client_ranks"] != [profile.rank for profile in profiles]
        ):
            raise ValueError(f"unexpected dropout, ranks or failed training replies in {path}")
    if [row["tick"] for row in rows] != list(range(-1, end)):
        raise ValueError(f"incomplete tick sequence in {path}")
    sizes_by_split = dict(zip(SPLITS, (global_size, *local_sizes), strict=True))
    for row in (rows[0], rows[-1]):
        metrics = row["full_holdout"]
        for split, size in sizes_by_split.items():
            if metrics[f"{split}_validation_examples"] != size or not isfinite(metrics[f"{split}_loss"]):
                raise ValueError(f"incomplete or invalid holdout metrics for {split} in {path}")
    if any(
        row[f"{split}_validation_examples"] != min(size, settings["eval_examples_per_split"])
        or not isfinite(row[f"{split}_loss"])
        for row in rows
        for split, size in sizes_by_split.items()
    ):
        raise ValueError(f"invalid convergence evaluation in {path}")

    target = rows[0]["global_loss"] - loss_delta
    total_tokens = 0
    first_target = None
    curve = []
    for row in rows:
        total_tokens += row.get("supervised_tokens", 0)
        curve.append({
            "tick": row["tick"] + 1, "version": row["version"], "supervised_tokens": total_tokens,
            "global_loss": row["global_loss"], **{metric: row[metric] for metric in METRICS},
        })
        if row["version"] and first_target is None and row["global_loss"] <= target:
            first_target = dict(curve[-1])

    return {
        "initial": rows[0]["full_holdout"], "final": rows[-1]["full_holdout"],
        "client_ranks": rows[0]["client_ranks"],
        "curve": curve, "target": first_target, "supervised_tokens": total_tokens,
        "training_tokens_by_tick": [row.get("supervised_tokens", 0) for row in rows[1:ticks + 1]],
        "updates": rows[-1]["version"], "dropped": sum(len(row.get("dropped", ())) for row in rows),
        "accepted_updates": sum(len(row.get("accepted_ages", ())) for row in rows),
        "uploaded_bytes_per_training_tick": sum(row.get("adapter_upload_bytes", 0) for row in rows) / ticks,
        "downloaded_bytes_per_training_tick": sum(row.get("adapter_download_bytes", 0) for row in rows) / ticks,
        "aggregation_seconds": sum(row.get("aggregation_seconds", 0) for row in rows),
    }


def summarize(directory: Path, data: Path, loss_delta: float) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    seeds = settings["seeds"]
    cases = settings["cases"]
    runs = {name: {} for name in cases}
    for seed in seeds:
        sizes = _split_sizes(data, seed, settings["split_manifest_sha256"][str(seed)])
        reference_tokens = None
        reference_losses = None
        for name, case in cases.items():
            run = _read_case(directory / f"seed{seed}-{name}.jsonl", seed, case, settings, sizes, loss_delta)
            runs[name][seed] = run
            losses = (run["initial"]["global_loss"], run["curve"][0]["global_loss"])
            if reference_losses is None:
                reference_losses = losses
            elif any(not isclose(a, b, rel_tol=1e-6) for a, b in zip(losses, reference_losses, strict=True)):
                raise ValueError(f"initial checkpoints differ for seed {seed}")
            if name != "central":
                if reference_tokens is None:
                    reference_tokens = run["training_tokens_by_tick"]
                elif reference_tokens != run["training_tokens_by_tick"]:
                    raise ValueError(f"federated training tokens differ for seed {seed}")

    results = {}
    for name, entries in runs.items():
        values = list(entries.values())
        targets = [run["target"] for run in values if run["target"] is not None]
        results[name] = {
            "final": {
                key: _stats([run["final"][key] for run in values])
                for key in (*METRICS, *(f"client_{index}_perplexity" for index in range(5)))
            },
            **{
                key: _stats([run[key] for run in values]) for key in (
                    "uploaded_bytes_per_training_tick", "downloaded_bytes_per_training_tick",
                    "aggregation_seconds", "accepted_updates",
                )
            },
            "target_reached": len(targets),
            "ticks_to_target": _stats([row["tick"] for row in targets]) if targets else None,
            "updates_to_target": _stats([row["version"] for row in targets]) if targets else None,
            "per_seed": entries,
        }

    def change(after: str, before: str) -> dict:
        results = {}
        for metric in METRICS:
            values = {seed: 100 * (runs[after][seed]["final"][metric] / runs[before][seed]["final"][metric] - 1)
                      for seed in seeds}
            results[metric] = {"percent_change": _stats(list(values.values())), "per_seed": values}
        return results

    return {
        "settings": settings, "target_nll_improvement": loss_delta, "cases": results,
        "dropout_vs_no_dropout": {method: change(f"{method}-correlated", f"{method}-none") for method in METHODS},
        "wide_vs_flat": {method: change(f"{method}-wide", f"{method}-flat") for method in ("fedit-padded", "compact")},
    }


def _mean_curves(results: dict, length: int, metric: str):
    curves = [run["curve"][:length] for run in results["per_seed"].values()]
    return [_stats([row[metric] for row in checkpoint]) for checkpoint in zip(*curves, strict=True)]


def plot(summary: dict, directory: Path) -> None:
    from matplotlib import pyplot as plt

    ticks = summary["settings"]["ticks"]
    cases = summary["cases"]
    palette = ("#955226", "#745092", "#b74267", "#637338", "#007966")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), layout="constrained")
    for col, metric in enumerate(METRICS):
        axis = axes[0, col]
        for method, color in zip(METHODS, palette, strict=True):
            points = _mean_curves(cases[f"{method}-correlated"], ticks + 1, metric)
            y = [p["mean"] for p in points]
            spread = [p["std"] for p in points]
            x = range(ticks + 1)
            axis.plot(x, y, color=color, label=LABELS[method])
            axis.fill_between(x, [max(1, a - b) for a, b in zip(y, spread)], [a + b for a, b in zip(y, spread)],
                              color=color, alpha=0.08)
        central = _mean_curves(cases["central"], ticks + 1, metric)
        axis.plot(range(ticks + 1), [p["mean"] for p in central], "--", color="#365389", label=LABELS["central"])
        axis.set(title=("Global convergence" if col == 0 else "Worst-client convergence"),
                 ylabel="Checkpoint perplexity (log scale)", xlabel="Training ticks", yscale="log")
        axis = axes[1, col]
        for index, (method, color) in enumerate(zip(METHODS, palette, strict=True)):
            for condition, offset, marker in (("none", -0.14, "o"), ("correlated", 0.14, "D")):
                point = cases[f"{method}-{condition}"]["final"][metric]
                axis.errorbar(index + offset, point["mean"], yerr=point["std"], color=color, marker=marker,
                              markerfacecolor="white" if condition == "none" else color, capsize=3)
        axis.axhline(cases["central"]["final"][metric]["mean"], linestyle="--", color="#365389", linewidth=1)
        axis.set(title=("Global full holdout" if col == 0 else "Worst-client full holdout"),
                 ylabel="Final perplexity", xticks=range(len(METHODS)),
                 xticklabels=[LABELS[method] for method in METHODS])
        axis.tick_params(axis="x", labelsize=8)
    axes[0, 0].legend(frameon=False, ncols=2, fontsize=8)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.23)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("TinyStories 2K on Dolly-15k\nMatched LoRA baselines")
    fig.supxlabel("Convergence uses 30% correlated loss. Full holdout shows 0% (circles) and 30% (diamonds). "
                 "Spreads show one sample SD.", fontsize=9)
    fig.savefig(directory / "comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), layout="constrained")
    for axis, metric, title in zip(axes, METRICS, ("Global holdout", "Worst-client holdout"), strict=True):
        axis.axhline(0, color="#81909d", linewidth=0.8)
        for index, (method, color) in enumerate((("fedit-padded", palette[0]), ("compact", palette[-1]))):
            values = summary["wide_vs_flat"][method][metric]
            offsets = [(i + 0.5) / len(values["per_seed"]) - 0.5 for i in range(len(values["per_seed"]))]
            axis.scatter([index + 0.32 * offset for offset in offsets], list(values["per_seed"].values()),
                         alpha=0.55, color=color)
            point = values["percent_change"]
            axis.errorbar(index + 0.25, point["mean"], yerr=point["std"], color=color, capsize=4, marker="D")
        axis.set(title=title, ylabel="Perplexity change from flat to wide ranks (%)",
                 xticks=[0, 1], xticklabels=["Padded factor mean", "Compact SVD"], xlim=(-0.35, 1.55))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.23)
    fig.suptitle("Rank spread at matched adapter and optimizer budgets")
    fig.supxlabel("Dots show individual seeds. Diamonds show means with one sample SD.", fontsize=9)
    fig.savefig(directory / "rank-spread.png", dpi=170)
    plt.close(fig)


def write_results(summary: dict, directory: Path) -> None:
    settings = summary["settings"]
    seeds = ", ".join(map(str, settings["seeds"]))
    first = summary["cases"]["central"]["per_seed"][settings["seeds"][0]]["final"]
    local = ", ".join(str(first[f"client_{i}_validation_examples"]) for i in range(5))
    lines = [
        "# Matched federated LoRA study", "",
        f"TinyStories using the first and last pretrained blocks, a 2,049-token vocabulary, "
        f"Dolly-15k, five clients, seeds {seeds}. "
        f"Each run used {settings['ticks']} training ticks, {settings['optimizer_steps_per_tick']} planned "
        f"optimizer steps per tick and FP32. Full validation used all {first['global_validation_examples']:,} "
        f"global examples and all client holdouts ({local} examples for the first seed).", "",
        "| Method | Upload loss | Global perplexity | Worst-client perplexity | Upload KiB/tick | Target reached | Ticks to target |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, condition in (("central", "pooled"), *((m, c) for m in METHODS for c in ("none", "correlated"))):
        case = summary["cases"]["central" if method == "central" else f"{method}-{condition}"]
        scores = [f"{case['final'][metric]['mean']:.1f} ± {case['final'][metric]['std']:.1f}" for metric in METRICS]
        loss = {"pooled": "Pooled", "none": "0%", "correlated": "30% correlated"}[condition]
        target = case["ticks_to_target"]
        ticks = f"{target['mean']:.1f} ± {target['std']:.1f}" if target else "—"
        lines.append(f"| {LABELS[method]} | {loss} | {' | '.join(scores)} | "
                     f"{case['uploaded_bytes_per_training_tick']['mean'] / 1024:.1f} | "
                     f"{case['target_reached']}/{len(settings['seeds'])} | {ticks} |")
    lines.extend([
        "", f"Perplexity is mean ± sample SD across seeds. The target was a "
        f"{summary['target_nll_improvement']:.2f}-nat improvement over initial global response-token loss "
        f"on the {settings['eval_examples_per_split']}-example checkpoint subset. "
        "Ticks to target use only seeds that reached it. The JSON records the first reaching tick and "
        "server update for each seed.", "",
        "All federated arms processed the same number of supervised tokens on each tick within each seed. "
        "The round-based methods use common-rank or mixed-rank adapters according to their own rules and commit "
        "at the end of each round. Compact SVD applies the same seeded upload losses, uses delayed arrivals "
        "and drains after the last dispatch. Upload counts cover adapter tensors delivered by the simulator.", "",
        "## Rank-spread experiment", "",
        "Flat ranks were (8, 8, 8, 8, 8). Wide ranks were (2, 16, 16, 2, 4). Both layouts sum to 40 ranks "
        "and 152 rank-steps per tick. Padded factor averaging uses an aligned prefix at dispatch and zero-fills "
        "unused slots during averaging. Each layout uses the same local step counts and data.", "",
        "| Method | Global perplexity change | Worst-client perplexity change |",
        "| --- | ---: | ---: |",
    ])
    for method, label in (("fedit-padded", "Padded factor mean"), ("compact", "Compact SVD")):
        cells = []
        for metric in METRICS:
            point = summary["wide_vs_flat"][method][metric]["percent_change"]
            cells.append(f"{point['mean']:+.1f}% ± {point['std']:.1f}%")
        lines.append(f"| {label} | {' | '.join(cells)} |")
    lines.extend(["", "The rank experiment uses zero dropout. Changes are paired to the flat run within each seed.",
                  "", "[Comparison chart](comparison.png) · [Rank-spread chart](rank-spread.png) · [Metrics](summary.json)", ""])
    if (directory / "system-profile.json").is_file():
        lines.extend(["[Client and server cost profile](system-profile.json)", ""])
    if (directory / "../policy-ablation/results.md").is_file():
        lines.extend(["[Full-holdout server policy ablations](../policy-ablation/results.md)", ""])
    if (directory / "../matched-precision/results.md").is_file():
        lines.extend(["[Matched mixed-precision study](../matched-precision/results.md)", ""])
    earlier_studies = (
        ("Dropout rates and patterns", "../dropout-sweep/summary.json"),
        ("Server policy ablations", "../dropout-pilot/summary.json"),
        ("Leave-one-out client influence", "../influence-pilot/summary.json"),
    )
    links = [f"- [{label}]({path})" for label, path in earlier_studies if (directory / path).is_file()]
    if links:
        lines.extend(["## Full-vocabulary TinyStories pilots", "", *links, ""])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    parser.add_argument("--target-loss-improvement", type=float, default=0.10)
    args = parser.parse_args()
    if not isfinite(args.target_loss_improvement) or args.target_loss_improvement <= 0:
        parser.error("target loss improvement must be finite and positive")
    summary = summarize(args.directory, args.dataset_root, args.target_loss_improvement)
    plot(summary, args.directory)
    write_results(summary, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

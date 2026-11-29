"""Report paired dropout and server policy results by seed."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from .dropout_study import CONDITIONS
from .profiles import device_profiles, lost_uploads, precision_metadata


METRICS = ("global_perplexity", "worst_client_perplexity", "client_4_perplexity")
COMPARISONS = {
    "random-minus-zero": ("random", "zero"),
    "correlated-minus-zero": ("correlated", "zero"),
    "correlated-minus-random": ("correlated", "random"),
    "no-cap-minus-correlated": ("no-cap", "correlated"),
    "no-clip-minus-correlated": ("no-clip", "correlated"),
    "no-discount-minus-correlated": ("no-discount", "correlated"),
}


def _stats(values: list[float]) -> dict[str, float]:
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def _mean_by_client(runs: list[dict], field: str) -> list[float]:
    return [mean(values) for values in zip(*(run[field] for run in runs), strict=True)]


def paired_perplexity(compared: dict, reference: dict) -> dict:
    results = {}
    for metric in METRICS:
        bases = {seed: run["final"][metric] for seed, run in reference.items()}
        differences = {seed: compared[seed]["final"][metric] - base for seed, base in bases.items()}
        results[metric] = {
            "difference": _stats(list(differences.values())),
            "percent_difference": _stats([100 * differences[seed] / base for seed, base in bases.items()]),
            "per_seed": differences,
        }
    return results


def _read_run(path: Path, config: dict, *, precision_profile: str = "fp32") -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    profiles = device_profiles(precision_profile=precision_profile)
    ticks = config["ticks"]
    end = ticks + max(profile.delay_ticks for profile in profiles)
    if [row["tick"] for row in rows] != list(range(-1, end)):
        raise ValueError(f"incomplete tick sequence in {path}")
    planned_precision = precision_metadata(profiles)["client_precision"]
    observed_precision = rows[0].get("client_precision")
    if (observed_precision is not None or precision_profile != "fp32") and observed_precision != planned_precision:
        raise ValueError(f"client precisions differ from the device profiles in {path}")
    if any(row.get("missing") or row.get("invalid") for row in rows):
        raise ValueError(f"training replies failed in {path}")
    observed = {(row["tick"], client) for row in rows for client in row.get("dropped", ())}
    planned = lost_uploads(profiles, ticks, config["outages"], config["dropout_rate"], config["seed"])
    if observed != planned:
        raise ValueError(f"observed dropouts differ from the seeded schedule in {path}")

    dropped_by_client = [0] * len(profiles)
    accepted_by_client = [0] * len(profiles)
    weight_by_client = [0.0] * len(profiles)
    for _, client in observed:
        dropped_by_client[client] += 1
    stale = clipped = 0
    for row in rows[1:]:
        if row["accepted_ages"].keys() != row["update_policy"].keys():
            raise ValueError(f"update policy and accepted clients differ in {path}")
        for key, age in row["accepted_ages"].items():
            policy = row["update_policy"][key]
            client = int(key)
            accepted_by_client[client] += 1
            weight_by_client[client] += policy["effective_weight"]
            stale += age > 0
            clipped += policy["clip_factor"] < 1

    weight_sum = sum(weight_by_client)
    return {
        "updates": rows[-1]["version"],
        "accepted": sum(accepted_by_client),
        "adapter_upload_bytes": sum(row["adapter_upload_bytes"] for row in rows[1:]),
        "stale": stale,
        "clipped": clipped,
        "dropped_by_client": dropped_by_client,
        "accepted_by_client": accepted_by_client,
        "effective_weight_share": [weight / weight_sum if weight_sum else 0.0 for weight in weight_by_client],
        "initial": {metric: rows[0][metric] for metric in METRICS},
        "final": {metric: rows[-1][metric] for metric in METRICS},
        "per_client_perplexity": [rows[-1][f"client_{profile.client_id}_perplexity"] for profile in profiles],
        "supervised_tokens": sum(row.get("supervised_tokens", 0) for row in rows),
    }


def summarize(directory: Path) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    seeds = settings["seeds"]
    runs = {
        name: {
            seed: _read_run(
                directory / f"seed{seed}-{name}.jsonl", settings["runs"][str(seed)][name],
                precision_profile=settings.get("precision_profile", "fp32"),
            )
            for seed in seeds
        }
        for name in CONDITIONS
    }
    summary = {}
    for name, entries in runs.items():
        values = list(entries.values())
        summary[name] = {
            "final": {metric: _stats([run["final"][metric] for run in values]) for metric in METRICS},
            "supervised_tokens": _stats([run["supervised_tokens"] for run in values]),
            "accepted": sum(run["accepted"] for run in values),
            "stale": sum(run["stale"] for run in values),
            "clipped": sum(run["clipped"] for run in values),
            "mean_dropped_by_client": _mean_by_client(values, "dropped_by_client"),
            "mean_accepted_by_client": _mean_by_client(values, "accepted_by_client"),
            "mean_effective_weight_share": _mean_by_client(values, "effective_weight_share"),
            "per_seed": entries,
        }
    paired = {
        name: paired_perplexity(runs[compared], runs[reference])
        for name, (compared, reference) in COMPARISONS.items()
    }
    return {"settings": settings, "conditions": summary, "paired": paired}


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    results = report["conditions"]
    settings = report["settings"]
    seeds = settings["seeds"]
    ticks = settings["runs"][str(seeds[0])]["zero"]["ticks"]
    colors = ("#5b6575", "#3b6998", "#9b5d30", "#aa8f76", "#aa8f76", "#aa8f76")
    labels = ("Zero", "Random", "Correlated", "Cap off", "Clip off", "Discount off")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), layout="constrained")
    panels = (("global_perplexity", "Global"), ("worst_client_perplexity", "Worst client"))
    for axis, (metric, label) in zip(axes[0], panels, strict=True):
        points = [results[name]["final"][metric] for name in CONDITIONS]
        axis.bar(
            labels, [point["mean"] for point in points], yerr=[point["std"] for point in points],
            color=colors, capsize=3,
        )
        axis.set(title=label, ylabel="Final perplexity")
        axis.tick_params(axis="x", labelsize=8)

    for index, pattern in enumerate(("random", "correlated")):
        x = [client + (index - 0.5) * 0.32 for client in range(5)]
        dropped = results[pattern]["mean_dropped_by_client"]
        accepted = results[pattern]["mean_accepted_by_client"]
        for axis, values in ((axes[1, 0], dropped), (axes[1, 1], accepted)):
            axis.bar(
                x, [100 * value / ticks for value in values], width=0.32,
                label=CONDITIONS[pattern], color=colors[index + 1],
            )
    axes[1, 0].set(title="Dropped uploads by client", ylabel="% of scheduled uploads")
    axes[1, 1].set(title="Accepted updates by client", ylabel="% of scheduled uploads")
    for axis in axes[1]:
        axis.set(
            xticks=range(5), xticklabels=("0 Fast", "1 Fast", "2 Medium", "3 Medium", "4 Slow"),
            ylim=(0, 108),
        )
    axes[1, 0].legend(frameon=False)
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    seed_label = "seed" if len(seeds) == 1 else "seeds"
    fig.suptitle(f"Dropout and server policy pilot\nTinyStories-1M on Dolly-15k · {len(seeds)} {seed_label}")
    fig.supxlabel("Policy ablations use the 30% capability-correlated trace. Error bars show one sample SD.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    plot(report, args.directory / "dropout.png")
    (args.directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

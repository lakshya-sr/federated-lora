"""Verify and report paired capped and uncapped influence measurements."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .dropout_report import _read_run, _stats
from .influence import gini
from .profiles import device_profiles


CONDITIONS = {"correlated": "Capped", "no-cap": "Uncapped"}


def _measurements(path: Path) -> tuple[dict, list[tuple]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    totals = {str(profile.client_id): 0.0 for profile in device_profiles()}
    commits = 0
    seconds = 0.0
    for row in rows[1:]:
        if not row["accepted_ages"]:
            continue
        influence = row["leave_one_out_influence"]
        if influence.keys() != row["accepted_ages"].keys():
            raise ValueError(f"missing leave-one-out measurements in {path}")
        for client, value in influence.items():
            totals[client] += value
        logged = row["cumulative_influence"]
        if totals.keys() != logged.keys() or any(not isclose(value, logged[key]) for key, value in totals.items()):
            raise ValueError(f"cumulative influence disagrees with commit measurements in {path}")
        if not isclose(gini(list(totals.values())), row["influence_gini"]):
            raise ValueError(f"influence Gini disagrees with cumulative influence in {path}")
        commits += 1
        seconds += row["aggregation_seconds"]
    total = sum(totals.values())
    trace = [(row["tick"], row["dropped"], row["accepted_ages"]) for row in rows[1:]]
    return {
        "cumulative_influence": totals,
        "influence_share": {client: value / total if total else 0.0 for client, value in totals.items()},
        "gini": gini(list(totals.values())),
        "commits": commits, "aggregation_seconds": seconds,
        "adapter_upload_bytes": sum(row.get("adapter_upload_bytes", 0) for row in rows),
        "adapter_download_bytes": sum(row.get("adapter_download_bytes", 0) for row in rows),
    }, trace


def summarize(directory: Path) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    if not settings.get("measure"):
        raise ValueError("this study did not record influence")
    seeds = settings["seeds"]
    runs = {name: {} for name in CONDITIONS}
    for seed in seeds:
        traces = {}
        for name in CONDITIONS:
            path = directory / f"seed{seed}-{name}.jsonl"
            outcome = _read_run(
                path, settings["runs"][str(seed)][name],
                precision_profile=settings.get("precision_profile", "fp32"),
            )
            measured, trace = _measurements(path)
            traces[name] = trace
            runs[name][seed] = {**measured, **outcome["final"]}
        if traces["correlated"] != traces["no-cap"]:
            raise ValueError(f"the capped and uncapped runs used different traces for seed {seed}")
    paired = {
        metric: _stats([runs["correlated"][seed][metric] - runs["no-cap"][seed][metric] for seed in seeds])
        for metric in ("gini", "global_perplexity", "worst_client_perplexity")
    }
    return {
        "seeds": seeds,
        "conditions": {
            name: {
                "gini": _stats([run["gini"] for run in entries.values()]),
                "mean_influence_share": {
                    key: mean(run["influence_share"][key] for run in entries.values())
                    for key in next(iter(entries.values()))["influence_share"]
                },
                "per_seed": entries,
            }
            for name, entries in runs.items()
        },
        "paired_capped_minus_uncapped": paired,
    }


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    fig, (paired, shares) = plt.subplots(1, 2, figsize=(9.7, 4.6), layout="constrained")
    colors = ("#326c8e", "#ae6943")
    conditions = report["conditions"]
    seeds = report["seeds"]
    for seed in seeds:
        values = [conditions[name]["per_seed"][seed]["gini"] for name in CONDITIONS]
        paired.plot([0, 1], values, marker="o", label=f"Seed {seed}", alpha=0.85)
    paired.set(
        xticks=[0, 1], xticklabels=tuple(CONDITIONS.values()), ylabel="Influence Gini",
        title="Cumulative inequality by seed", xlim=(-0.25, 1.25), ylim=(0, 0.85),
    )
    paired.legend(frameon=False)
    for index, (name, label) in enumerate(CONDITIONS.items()):
        values = conditions[name]["mean_influence_share"]
        x = [int(client) + (index - 0.5) * 0.35 for client in values]
        shares.bar(x, [100 * value for value in values.values()], width=0.35, label=label, color=colors[index])
    shares.set(
        xticks=range(len(device_profiles())), xlabel="Client", ylabel="% of total influence",
        title="Mean leave-one-out influence share",
    )
    shares.legend(frameon=False)
    for axis in (paired, shares):
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Client influence under 30% capability-correlated dropout")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = summarize(args.directory)
    plot(report, args.directory / "influence.png")
    (args.directory / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

"""Validate full-holdout server ablations and report their paired effects."""

import argparse
import json
from dataclasses import asdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from .dropout_report import _stats, paired_perplexity
from .influence_report import _measurements
from .matched_report import _read_case, _split_sizes
from .matched_study import load_reference
from .policy_study import ARMS, ablation_configs
from .simulation import RunConfig


LABELS = {
    "reference": "All policies enabled",
    "no-cap": "Cap off",
    "no-clip": "Clipping off",
    "no-discount": "Discount off",
}
CASE = ["compact", "correlated", "native"]


def _policies(path: Path, config: RunConfig, counts: tuple[int, ...]) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    clipped = stale = accepted = 0
    for row in rows[1:]:
        ages = row["accepted_ages"]
        policies = row["update_policy"]
        if ages.keys() != policies.keys():
            raise ValueError(f"update policy differs from accepted updates in {path}")
        weights = {client: counts[int(client)] for client in ages}
        if config.example_cap:
            weights = {client: min(count, config.example_cap) for client, count in weights.items()}
        total = sum(weights.values())
        for client, age in ages.items():
            policy = policies[client]
            norm = policy["update_norm"]
            if not isfinite(norm) or norm < 0:
                raise ValueError(f"invalid client update norm in {path}")
            base = weights[client] / total
            decay = (1 + age) ** -config.staleness_power
            clip = config.clip_norm / norm if 0 < config.clip_norm < norm else 1.0
            expected = {
                "base_weight": base, "staleness_factor": decay,
                "clip_factor": clip, "effective_weight": base * decay * clip,
            }
            if any(not isclose(policy[key], value, rel_tol=1e-9) for key, value in expected.items()):
                raise ValueError(f"logged policy weights disagree with configured weights in {path}")
            accepted += 1
            clipped += clip < 1.0
            stale += age > 0
    return {"accepted": accepted, "clipped": clipped, "stale": stale}


def summarize(directory: Path, reference: Path, data: Path) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    matched, fingerprint = load_reference(reference, data)
    seeds = matched["seeds"]
    if settings["reference_sha256"] != fingerprint or settings["seeds"] != seeds:
        raise ValueError("ablation settings reference a different matched study")

    runs = {name: {} for name in ARMS}
    for seed in seeds:
        sizes = _split_sizes(data, seed, matched["split_manifest_sha256"][str(seed)])
        configs = ablation_configs(matched, seed)
        if settings["runs"][str(seed)] != {name: asdict(config) for name, config in configs.items()}:
            raise ValueError(f"seed {seed} does not use the expected ablation settings")
        benchmark_path = reference / f"seed{seed}-compact-correlated.jsonl"
        benchmark = _read_case(benchmark_path, seed, CASE, matched, sizes, 0.10)
        benchmark_rows = map(json.loads, benchmark_path.read_text(encoding="utf-8").splitlines()[1:])
        benchmark_trace = [
            (row["tick"], row["dropped"], row["accepted_ages"]) for row in benchmark_rows
        ]
        for name, config in configs.items():
            path = directory / f"seed{seed}-{name}.jsonl"
            scores = _read_case(path, seed, CASE, matched, sizes, 0.10)
            measurements, trace = _measurements(path)
            if trace != benchmark_trace or scores["training_tokens_by_tick"] != benchmark["training_tokens_by_tick"]:
                raise ValueError(f"seed {seed}, {name} differs from the matched workload or upload trace")
            phases = ("initial", "final") if name == "reference" else ("initial",)
            for phase in phases:
                if any(
                    not isclose(value, benchmark[phase][metric], rel_tol=1e-8)
                    for metric, value in scores[phase].items()
                ):
                    raise ValueError(f"seed {seed}, {name} did not reproduce the matched {phase} holdout")
            runs[name][seed] = {
                **measurements, **_policies(path, config, sizes[2]),
                "final": scores["final"], "initial": scores["initial"],
                "maximum_influence_share": max(measurements["influence_share"].values()),
            }

    conditions = {}
    pairs = {}
    for name, entries in runs.items():
        results = list(entries.values())
        conditions[name] = {
            "final": {
                metric: _stats([run["final"][metric] for run in results])
                for metric in ("global_perplexity", "worst_client_perplexity", "client_4_perplexity")
            },
            "gini": _stats([run["gini"] for run in results]),
            "maximum_influence_share": _stats([run["maximum_influence_share"] for run in results]),
            "mean_influence_share": {
                client: mean(run["influence_share"][client] for run in results)
                for client in results[0]["influence_share"]
            },
            **{key: sum(run[key] for run in results) for key in ("accepted", "clipped", "stale")},
            "per_seed": entries,
        }
        if name != "reference":
            reference_runs = runs["reference"]
            pairs[name] = paired_perplexity(entries, reference_runs)
            for metric in ("gini", "maximum_influence_share"):
                differences = {seed: entries[seed][metric] - reference_runs[seed][metric] for seed in seeds}
                pairs[name][metric] = {"difference": _stats(list(differences.values())), "per_seed": differences}
    return {"settings": settings, "matched_settings": matched, "conditions": conditions, "paired_minus_reference": pairs}


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    pairs = report["paired_minus_reference"]
    panels = (
        ("global_perplexity", "Global holdout", "Perplexity change (%)"),
        ("worst_client_perplexity", "Worst-client holdout", "Perplexity change (%)"),
        ("gini", "Client influence inequality", "Gini change"),
    )
    colors = ("#276998", "#147763", "#a54d23")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), layout="constrained")
    for axis, (metric, title, xlabel) in zip(axes, panels, strict=True):
        axis.axvline(0, color="#83909c", linewidth=1)
        for index, (name, color) in enumerate(zip(pairs, colors, strict=True)):
            values = pairs[name][metric]
            point = values["difference" if metric == "gini" else "percent_difference"]
            axis.errorbar(point["mean"], index, xerr=point["std"], color=color, marker="D", capsize=4)
        axis.set(
            title=title, xlabel=xlabel, yticks=range(len(pairs)),
            yticklabels=[LABELS[name] for name in pairs], ylim=(len(pairs) - 0.55, -0.45),
        )
        axis.grid(axis="x", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Server policy ablations under 30% capability-correlated dropout")
    fig.supxlabel("Change from the full-policy reference. Bars show one sample SD across paired seeds.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_results(report: dict, directory: Path) -> None:
    matched = report["matched_settings"]
    seeds = ", ".join(map(str, matched["seeds"]))
    lines = [
        "# FP32 server policy ablations", "",
        f"TinyStories 2K on Dolly-15k with {matched['ticks']} training ticks and seeds {seeds}. "
        "All four arms used the same 30% capability-correlated upload losses and delayed arrivals. "
        "The measured reference reproduced the matched benchmark holdouts for every seed.", "",
        "| Policy | Global perplexity | Worst-client perplexity | Influence Gini | Clipped updates |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, case in report["conditions"].items():
        cells = [
            f"{point['mean']:.{digits}f} ± {point['std']:.{digits}f}"
            for point, digits in (
                (case["final"]["global_perplexity"], 1),
                (case["final"]["worst_client_perplexity"], 1),
                (case["gini"], 3),
            )
        ]
        lines.append(f"| {LABELS[name]} | {' | '.join(cells)} | {case['clipped']}/{case['accepted']} |")
    lines.extend([
        "", "Perplexity and Gini are mean ± sample SD across seeds. The clipped-update counts pool seeds.",
        "", "| Disabled policy | Paired global change | Paired worst-client change | Paired Gini change |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name, pair in report["paired_minus_reference"].items():
        cells = []
        for metric in ("global_perplexity", "worst_client_perplexity"):
            point = pair[metric]["percent_difference"]
            cells.append(f"{point['mean']:+.1f}% ± {point['std']:.1f}%")
        gini = pair["gini"]["difference"]
        lines.append(f"| {LABELS[name]} | {' | '.join(cells)} | {gini['mean']:+.3f} ± {gini['std']:.3f} |")
    lines.extend([
        "", "The influence Gini uses cumulative leave-one-out changes in effective adapter weights for all five clients. "
        "Per-seed and per-client values are included in the JSON.", "",
        "[Ablation chart](ablation.png) · [Metrics](summary.json)", "",
    ])
    if (directory / "../clipping-study/results.md").is_file():
        lines.extend(["[Clipping threshold selection and stress test](../clipping-study/results.md)", ""])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    report = summarize(args.directory, args.reference, args.dataset_root)
    plot(report, args.directory / "ablation.png")
    write_results(report, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

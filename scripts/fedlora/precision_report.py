"""Verify and report matched precision experiments and isolated client costs."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

from .dropout_report import _stats, paired_perplexity
from .matched_report import _mean_curves, _read_case, _split_sizes
from .matched_study import CONDITIONS, METHODS, load_reference
from .precision_study import BASELINES, precision_settings, trace_path
from .profiles import PRECISION_PROFILES, device_profiles
from .report import METHODS as METHOD_LABELS


LABELS = {"fp32": "FP32", "fp16": "FP16", "mixed": "Mixed FP16/NF4"}
OUTAGE_LABELS = {"none": "0% upload loss", "correlated": "30% correlated upload loss"}
METRICS = ("global_perplexity", "worst_client_perplexity", "client_4_perplexity")
PAIRS = (("fp16", "fp32"), ("mixed", "fp16"), ("mixed", "fp32"))


def _trace(path: Path, precision_by_client: dict[str, str], ticks: int) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if rows[0]["client_precision"] != precision_by_client:
        raise ValueError(f"unexpected client precision assignment in {path}")
    logs = [row.get("frozen_parameter_bytes_by_client") for row in rows[1:ticks + 1]]
    if set(precision_by_client.values()) == {"fp32"}:
        storage = {}
    else:
        storage = logs[0]
        if (
            not isinstance(storage, dict) or storage.keys() != precision_by_client.keys()
            or any(not isinstance(value, int) or value <= 0 for value in storage.values())
            or any(log != storage for log in logs)
        ):
            raise ValueError(f"inconsistent frozen parameter storage in {path}")
    fields = (
        "tick", "version", "accepted_ages", "dropped", "repeated", "expired", "input_tokens",
        "supervised_tokens", "adapter_upload_bytes", "adapter_download_bytes",
    )
    return [{field: row[field] for field in fields} for row in rows[1:]], storage


def _costs(path: Path, matched: dict, fingerprint: str, runs: dict) -> dict:
    costs = json.loads(path.read_text(encoding="utf-8"))
    settings = costs["settings"]
    seed = settings["seed"]
    if (
        settings["reference_sha256"] != fingerprint or settings["model"] != matched["model"]
        or settings["max_length"] != matched["max_length"] or seed not in matched["seeds"]
        or settings["split_manifest_sha256"] != matched["split_manifest_sha256"][str(seed)]
        or settings["threads"] != 1
    ):
        raise ValueError("the cost measurements use a different study configuration")
    expected = {
        str(profile.client_id): profile for profile in device_profiles(precision_profile="mixed")
    }
    if costs["clients"].keys() != expected.keys():
        raise ValueError("the cost measurements are missing clients")
    for client, profile in expected.items():
        entries = costs["clients"][client]
        if entries.keys() != {"fp32", "fp16", profile.precision}:
            raise ValueError(f"client {client} is missing precision cost measurements")
        base = entries["fp32"]
        for precision, row in entries.items():
            if (
                row["client"] != int(client) or row["rank"] != profile.rank or row["steps"] != profile.steps
                or row["precision"] != precision
                or any(row[field] != base[field] for field in (
                    "input_tokens", "supervised_tokens", "training_examples",
                    "adapter_upload_bytes", "adapter_download_bytes",
                ))
                or len(row["training_samples_seconds"]) != settings["samples"]
                or any(not isfinite(value) or value <= 0 for value in row["training_samples_seconds"])
                or not isclose(row["training_seconds"], median(row["training_samples_seconds"]))
                or not 0 < row["peak_rss_before_training_bytes"] <= row["peak_process_rss_bytes"]
            ):
                raise ValueError(f"client {client}, {precision} has invalid or unmatched cost measurements")
        fp16 = entries["fp16"]["frozen_parameter_bytes"]
        if fp16 <= 0 or base["frozen_parameter_bytes"] != 2 * fp16:
            raise ValueError(f"client {client} has unexpected FP16 parameter storage")
        for mode in PRECISION_PROFILES[1:]:
            precision = "fp16" if mode == "fp16" else profile.precision
            storage = runs["none"][mode][seed]["frozen_parameter_bytes_by_client"]
            if entries[precision]["frozen_parameter_bytes"] != storage[client]:
                raise ValueError(f"client {client}, {precision} storage differs from the training runs")
        if profile.precision == "nf4" and not 0 < entries["nf4"]["frozen_parameter_bytes"] < fp16:
            raise ValueError(f"client {client} has unexpected NF4 parameter storage")
    return costs


def _matched_runs(
    directory: Path, reference: Path, matched: dict, assignments: dict,
    seed: int, method: str, condition: str, modes: tuple[str, ...], sizes: tuple,
) -> dict:
    results = {}
    baseline_trace = None
    baseline = None
    for mode in modes:
        path = trace_path(reference if mode == "fp32" else directory, seed, condition, mode, method)
        case = _read_case(path, seed, [method, condition, "native"], matched, sizes, 0.10)
        trace, storage = _trace(path, assignments[mode], matched["ticks"])
        if mode == "fp32":
            baseline_trace, baseline = trace, case
        elif (
            trace != baseline_trace
            or any(not isclose(value, baseline["initial"][key], rel_tol=1e-8)
                   for key, value in case["initial"].items())
            or any(not isclose(case["curve"][0][key], baseline["curve"][0][key], rel_tol=1e-8)
                   for key in ("global_loss", "worst_client_perplexity"))
        ):
            raise ValueError(f"seed {seed}, {method}, {mode}, {condition} has an unmatched workload or initialization")
        results[mode] = {**case, "frozen_parameter_bytes_by_client": storage}
    return results


def _mixed_baselines(
    directory: Path, reference: Path, data: Path, matched: dict, fingerprint: str, compact: dict,
) -> dict:
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    if settings != precision_settings(reference, matched, fingerprint, "baselines"):
        raise ValueError("mixed baseline settings or source traces differ from the matched study")
    modes = ("fp32", "mixed")
    runs = {method: {mode: {} for mode in modes} for method in BASELINES}
    for seed in matched["seeds"]:
        sizes = _split_sizes(data, seed, matched["split_manifest_sha256"][str(seed)])
        for method in BASELINES:
            comparisons = _matched_runs(
                directory, reference, matched, settings["precision_by_client"],
                seed, method, "correlated", modes, sizes,
            )
            for mode, result in comparisons.items():
                runs[method][mode][seed] = result
    runs["compact"] = {mode: compact["correlated"][mode] for mode in modes}

    return {
        "settings": settings,
        "methods": {
            method: {
                "final": {
                    mode: {metric: _stats([run["final"][metric] for run in entries.values()]) for metric in METRICS}
                    for mode, entries in runs[method].items()
                },
                "mixed_vs_fp32": paired_perplexity(runs[method]["mixed"], runs[method]["fp32"]),
                "per_seed": {
                    mode: {seed: run["final"] for seed, run in entries.items()}
                    for mode, entries in runs[method].items()
                },
            }
            for method in METHODS
        },
    }


def summarize(directory: Path, reference: Path, data: Path) -> dict:
    matched, fingerprint = load_reference(reference, data)
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    if settings != precision_settings(reference, matched, fingerprint):
        raise ValueError("precision study settings or source traces differ from the matched study")
    seeds = settings["seeds"]
    runs = {condition: {mode: {} for mode in PRECISION_PROFILES} for condition in CONDITIONS}
    for seed in seeds:
        sizes = _split_sizes(data, seed, matched["split_manifest_sha256"][str(seed)])
        for condition in CONDITIONS:
            comparisons = _matched_runs(
                directory, reference, matched, settings["precision_by_client"],
                seed, "compact", condition, PRECISION_PROFILES, sizes,
            )
            for mode, result in comparisons.items():
                runs[condition][mode][seed] = result
        for mode in PRECISION_PROFILES:
            left = runs["none"][mode][seed]["frozen_parameter_bytes_by_client"]
            right = runs["correlated"][mode][seed]["frozen_parameter_bytes_by_client"]
            if left != right:
                raise ValueError(f"seed {seed}, {mode} changes frozen storage across outage conditions")

    results = {}
    for condition, modes in runs.items():
        results[condition] = {}
        for mode, entries in modes.items():
            targets = [run["target"] for run in entries.values() if run["target"] is not None]
            results[condition][mode] = {
                "final": {metric: _stats([run["final"][metric] for run in entries.values()]) for metric in METRICS},
                "target_reached": len(targets),
                "ticks_to_target": _stats([point["tick"] for point in targets]) if targets else None,
                "per_seed": entries,
            }
    pairs = {
        condition: {f"{a}-vs-{b}": paired_perplexity(modes[a], modes[b]) for a, b in PAIRS}
        for condition, modes in runs.items()
    }
    dropout = {
        mode: paired_perplexity(runs["correlated"][mode], runs["none"][mode]) for mode in PRECISION_PROFILES
    }
    costs = _costs(directory / "client-cost.json", matched, fingerprint, runs)
    baseline_directory = directory / "baselines"
    baselines = None
    if (baseline_directory / "study.json").exists():
        baselines = _mixed_baselines(baseline_directory, reference, data, matched, fingerprint, runs)
    return {
        "settings": settings, "matched_settings": matched, "results": results,
        "paired_precision": pairs, "dropout_vs_no_dropout": dropout, "client_cost": costs,
        **({"mixed_baselines": baselines} if baselines is not None else {}),
    }


def plot_quality(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    ticks = report["matched_settings"]["ticks"]
    colors = ("#526577", "#117966", "#9c532b")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    for col, condition in enumerate(CONDITIONS):
        axis = axes[0, col]
        for mode, color in zip(PRECISION_PROFILES, colors, strict=True):
            points = _mean_curves(report["results"][condition][mode], ticks + 1, "global_perplexity")
            y = [point["mean"] for point in points]
            spread = [point["std"] for point in points]
            axis.plot(range(ticks + 1), y, label=LABELS[mode], color=color, marker="o", markersize=3)
            axis.fill_between(range(ticks + 1), [max(1, a - b) for a, b in zip(y, spread)],
                              [a + b for a, b in zip(y, spread)], color=color, alpha=0.1)
        axis.set(title=OUTAGE_LABELS[condition], xlabel="Training ticks", ylabel="Global checkpoint perplexity",
                 yscale="log")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for axis, (metric, label) in zip(
        axes[1], (("global_perplexity", "Global holdout"), ("client_4_perplexity", "Slowest-client holdout")), strict=True,
    ):
        axis.axhline(0, color="#83909c", linewidth=0.8)
        for index, condition in enumerate(CONDITIONS):
            values = report["paired_precision"][condition]
            for offset, (pair, label_text, color) in enumerate(zip(
                ("fp16-vs-fp32", "mixed-vs-fp16"), ("FP16 vs. FP32", "Mixed vs. FP16"), colors[1:], strict=True,
            )):
                point = values[pair][metric]["percent_difference"]
                axis.errorbar(index + (offset - 0.5) * 0.22, point["mean"], yerr=point["std"],
                              color=color, label=label_text if not index else None, marker="D", capsize=4)
        axis.set(title=label, ylabel="Paired perplexity change (%)", xticks=[0, 1],
                 xticklabels=["0% loss", "30% correlated loss"], xlim=(-0.42, 1.42))
    axes[1, 0].legend(frameon=False, fontsize=8)
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Frozen-weight precision on Dolly-15k")
    seed_count = len(report["matched_settings"]["seeds"])
    fig.supxlabel(f"Shading and error bars show one sample SD across {seed_count} seeds.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_cost(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    clients = report["client_cost"]["clients"]
    metrics = (
        ("frozen_parameter_bytes", 2**20, "Frozen parameter storage", "MiB"),
        ("peak_process_rss_bytes", 2**20, "Peak process RSS", "MiB"),
        ("training_seconds", 1, "Local training time", "Seconds per job"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for axis, (metric, scale, title, ylabel) in zip(axes, metrics, strict=True):
        for index, (mode, color) in enumerate(zip(("fp32", "fp16", "nf4"), ("#526577", "#117966", "#9c532b"), strict=True)):
            ids = [int(client) for client, entries in clients.items() if mode in entries]
            values = [clients[str(client)][mode][metric] / scale for client in ids]
            axis.bar([client + (index - 1) * 0.23 for client in ids], values, width=0.22, color=color, label=mode.upper())
        axis.set(title=title, ylabel=ylabel, xlabel="Client", xticks=range(5))
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].legend(loc="upper right", frameon=False, fontsize=8)
    settings = report["client_cost"]["settings"]
    fig.suptitle(f"Matched CPU client costs on Dolly seed {settings['seed']}")
    fig.supxlabel(f"Each bar comes from a fresh worker. Training time uses the median of {settings['samples']} identical jobs.",
                 fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_results(report: dict, directory: Path) -> None:
    settings = report["matched_settings"]
    seeds = ", ".join(map(str, settings["seeds"]))
    lines = [
        "# Matched mixed-precision study", "",
        f"TinyStories 2K on Dolly-15k with {settings['ticks']} training ticks, five clients, and seeds {seeds}. "
        "Evaluation used all global and client holdouts. The three precision profiles share the same per-seed "
        "optimizer workload and upload schedule. The profiles vary the precision of frozen weights. "
        "Adapter factors and server evaluation use FP32, with matched adapter payload sizes for each method.", "",
        "FP16 assigns FP16 to all five clients. Mixed FP16/NF4 uses NF4 linear weights for clients 3 and 4 "
        "and FP16 for the other clients. Embeddings and the tied output head remain FP16 on the NF4 clients.", "",
        "| Upload loss | Precision profile | Global perplexity | Worst-client perplexity | Slowest-client perplexity |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for condition, modes in report["results"].items():
        for mode, case in modes.items():
            cells = [f"{case['final'][key]['mean']:.1f} ± {case['final'][key]['std']:.1f}" for key in METRICS]
            lines.append(f"| {OUTAGE_LABELS[condition]} | {LABELS[mode]} | {' | '.join(cells)} |")
    lines.extend([
        "", "Perplexity is mean ± sample SD across seeds. Paired changes and the first tick to reach "
        "the benchmark's 0.10-nat loss target are recorded in the JSON.", "",
    ])
    if "mixed_baselines" in report:
        lines.extend([
            "## Federated baselines at 30% correlated upload loss", "",
            "The protocols retain the ranks and update rules of the matched FP32 study. "
            "The mixed profile uses the same two NF4 clients in every method.", "",
            "| Method | FP32 global | Mixed global | Paired global change | FP32 worst client | Mixed worst client |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for method, case in report["mixed_baselines"]["methods"].items():
            means = []
            for metric in METRICS[:2]:
                for mode in ("fp32", "mixed"):
                    point = case["final"][mode][metric]
                    means.append(f"{point['mean']:.1f} ± {point['std']:.1f}")
            delta = case["mixed_vs_fp32"]["global_perplexity"]["percent_difference"]
            lines.append(
                f"| {METHOD_LABELS[method]} | {means[0]} | {means[1]} | "
                f"{delta['mean']:+.2f}% ± {delta['std']:.2f}% | {means[2]} | {means[3]} |"
            )
        lines.append("")
    lines.extend([
        "## Client costs", "",
        "Process RSS includes Python, PyTorch and quantization runtime overhead. Frozen parameter storage "
        "counts the allocated parameter tensors. Each measured client and precision used a fresh single-threaded "
        "CPU process, with repeated local jobs drawn from the same data and initialized from the same adapter.", "",
        "| Client | Rank | Steps | Precision | Frozen MiB | Peak RSS MiB | Median training seconds |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for client, entries in report["client_cost"]["clients"].items():
        for precision, row in entries.items():
            lines.append(
                f"| {client} | {row['rank']} | {row['steps']} | {precision.upper()} | "
                f"{row['frozen_parameter_bytes'] / 2**20:.3f} | "
                f"{row['peak_process_rss_bytes'] / 2**20:.1f} | {row['training_seconds']:.3f} |"
            )
    lines.extend([
        "", "[Quality chart](quality.png) · [CPU cost chart](client-cost.png) · [Complete metrics](summary.json)", "",
    ])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    report = summarize(args.directory, args.reference, args.dataset_root)
    plot_quality(report, args.directory / "quality.png")
    plot_cost(report, args.directory / "client-cost.png")
    write_results(report, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

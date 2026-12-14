"""Benchmark every aggregation method across shared conditions and plot results."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from .aggregation import FEDERATED_METHODS, METHODS
from .backends import Backend, get_backend
from .local_cache import use_prepared_hf_cache
from .profiles import device_profiles, lost_uploads
from .simulation import Job, RunConfig, TrainingResult, simulate


@dataclass(frozen=True)
class Condition:
    """A shared environment applied to every compatible aggregation method."""

    name: str
    label: str
    description: str
    outages: str = "none"
    dropout_rate: float = 0.0
    ranks: tuple[int, ...] | None = None
    counts: tuple[int, ...] | None = None
    delays: tuple[int, ...] | None = None


DEFAULT_CONDITIONS = (
    Condition(
        "clean", "Clean",
        "Uniform rank-8 clients, default example counts, normal delays and no upload loss.",
    ),
    Condition(
        "random-30", "30% random loss",
        "Thirty percent of uploads are dropped independently of the client.",
        outages="random", dropout_rate=0.30,
    ),
    Condition(
        "correlated-30", "30% correlated loss",
        "Thirty percent of uploads are dropped, favouring clients with longer reply delays.",
        outages="correlated", dropout_rate=0.30,
    ),
    Condition(
        "bursty-30", "30% bursty loss",
        "Thirty percent of uploads are dropped in contiguous client bursts.",
        outages="bursty", dropout_rate=0.30,
    ),
    Condition(
        "delayed", "Delayed replies",
        "Slower clients reply up to three ticks late, with no upload loss.",
        delays=(0, 0, 1, 2, 3),
    ),
    Condition(
        "skewed-weights", "Skewed client weights",
        "Example counts are concentrated on one client: (70, 15, 8, 5, 2).",
        counts=(70, 15, 8, 5, 2),
    ),
    Condition(
        "mixed-ranks", "Mixed ranks",
        "Rank-heterogeneous clients (2, 16, 16, 2, 4); fixed-rank methods cannot run this condition.",
        ranks=(2, 16, 16, 2, 4),
    ),
)
CONDITIONS = {condition.name: condition for condition in DEFAULT_CONDITIONS}

METHOD_LABELS = {
    "fedit": "FedIT",
    "ffa-lora": "FFA-LoRA",
    "flora": "FLoRA",
    "flexlora": "FlexLoRA",
    "fedit-padded": "FedIT padded",
    "dense": "Dense SVD",
    "compact": "Compact SVD",
}
METHOD_COLORS = {
    "fedit": "#ad641d",
    "ffa-lora": "#85529e",
    "flora": "#b64b64",
    "flexlora": "#667318",
    "fedit-padded": "#8a6f3d",
    "dense": "#355c9b",
    "compact": "#177b68",
}
METHOD_LINESTYLES = {
    "fedit": "-",
    "ffa-lora": "--",
    "flora": ":",
    "flexlora": "-",
    "fedit-padded": (0, (4, 2)),
    "dense": "-.",
    "compact": (0, (1, 2)),
}
METRIC_LABELS = {
    "fixture_mse": "Validation MSE",
    "global_perplexity": "Global perplexity",
    "global_loss": "Global loss",
    "worst_client_perplexity": "Worst-client perplexity",
    "synthetic_loss": "Synthetic loss",
    "synthetic_perplexity": "Synthetic perplexity",
}
METRIC_ORDER = (
    "fixture_mse", "global_perplexity", "worst_client_perplexity", "global_loss",
    "synthetic_loss", "synthetic_perplexity",
)


def supports(condition: Condition, method: str) -> bool:
    """Return whether a method can run the condition's rank layout."""
    return condition.ranks is None or not METHODS[method].fixed_rank


def condition_profiles(condition: Condition, counts: tuple[int, ...]):
    """Build the exact device profiles a method sees in a condition."""
    selected = condition.counts if condition.counts is not None else counts
    if condition.ranks is None:
        profiles = device_profiles(counts=selected, fixed_rank=8)
    else:
        profiles = tuple(
            replace(profile, rank=rank)
            for profile, rank in zip(device_profiles(counts=selected), condition.ranks, strict=True)
        )
    if condition.delays is not None:
        profiles = tuple(
            replace(profile, delay_ticks=delay)
            for profile, delay in zip(profiles, condition.delays, strict=True)
        )
    return profiles


def condition_config(
    condition: Condition, method: str, seed: int, ticks: int, *,
    example_cap: int = 25, clip_norm: float = 1.0, staleness_power: float = 1.0,
) -> RunConfig:
    """Return the run configuration shared by every seed for one matrix cell."""
    return RunConfig(
        seed=seed, ticks=ticks, method=method, outages=condition.outages,
        dropout_rate=condition.dropout_rate,
        global_rank=8 if METHODS[method].fixed_rank else 16,
        example_cap=example_cap, clip_norm=clip_norm, staleness_power=staleness_power,
    )


def detect_metric(evaluation: dict[str, float | int], requested: str | None = None) -> str:
    """Choose the primary lower-is-better evaluation metric."""
    if requested is not None:
        if requested not in evaluation or not isinstance(evaluation[requested], (int, float)):
            raise ValueError(f"evaluation has no numeric metric named {requested!r}")
        return requested
    for name in METRIC_ORDER:
        if name in evaluation and isinstance(evaluation[name], (int, float)):
            return name
    raise ValueError("evaluation exposes no known quality metric; pass --metric")


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " ").capitalize())


def _stats(values: list[float] | tuple[float, ...]) -> dict[str, float]:
    values = list(values)
    if not values:
        raise ValueError("at least one value is required")
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def normalized_scores(values: dict[str, float], *, lower_is_better: bool = True) -> dict[str, float]:
    """Map values to 0–100 within a condition, with 100 assigned to the best."""
    if not values:
        return {}
    ordered = list(values.values())
    low, high = min(ordered), max(ordered)
    if high == low:
        return {name: 100.0 for name in values}
    if lower_is_better:
        return {name: 100.0 * (high - value) / (high - low) for name, value in values.items()}
    return {name: 100.0 * (value - low) / (high - low) for name, value in values.items()}


def _write_run(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_case(
    backend: Backend, seed: int, ticks: int, condition: Condition, method: str, *,
    example_cap: int = 25, clip_norm: float = 1.0, staleness_power: float = 1.0,
) -> list[dict]:
    """Train one condition/method cell and return its simulation rows."""
    profiles = condition_profiles(condition, backend.counts)
    config = condition_config(
        condition, method, seed, ticks, example_cap=example_cap,
        clip_norm=clip_norm, staleness_power=staleness_power,
    )
    initial = backend.initial_adapter(config.global_rank)
    previous = None
    cached = None

    def evaluate(adapter):
        nonlocal previous, cached
        if adapter is not previous:
            previous, cached = adapter, backend.evaluate(adapter)
        return cached

    def train_batch(jobs: list[Job]) -> dict[int, TrainingResult]:
        return {job.profile.client_id: backend.train(job) for job in jobs}

    return list(simulate(
        config, initial, train_batch, evaluate, profiles=profiles, checkpoint_each_tick=True,
    ))


def _settings(
    *, model: str, seeds: list[int], ticks: int, methods: list[str], conditions: list[Condition],
    metric: str, example_cap: int, clip_norm: float, staleness_power: float,
    dataset_dir: str, max_length: int, eval_max_examples: int, learning_rate: float,
) -> dict:
    return {
        "model": model, "seeds": seeds, "ticks": ticks, "methods": methods,
        "conditions": {condition.name: asdict(condition) for condition in conditions},
        "primary_metric": metric, "example_cap": example_cap, "clip_norm": clip_norm,
        "staleness_power": staleness_power, "max_length": max_length,
        "eval_max_examples": eval_max_examples, "learning_rate": learning_rate,
        "dataset_dir": dataset_dir,
    }


def _run_path(directory: Path, seed: int, condition: str, method: str) -> Path:
    return directory / "runs" / f"seed{seed}-{condition}-{method}.jsonl"


def run_study(
    output: Path, *, model: str = "fixture", seeds: list[int], ticks: int,
    methods: list[str], conditions: list[Condition], metric: str | None = None,
    example_cap: int = 25, clip_norm: float = 1.0, staleness_power: float = 1.0,
    dataset_dir: str = "", max_length: int = 128, eval_max_examples: int = 64,
    learning_rate: float = 0.005, plot_charts: bool = True, force: bool = False,
) -> dict:
    """Run (or resume) the matrix, then summarize and plot its results."""
    if not any(supports(condition, method) for condition in conditions for method in methods):
        raise ValueError("no selected method can run any selected condition")
    backend_options = {
        "dataset_dir": dataset_dir, "max_length": max_length,
        "eval_max_examples": eval_max_examples, "learning_rate": learning_rate,
    }
    first_backend = get_backend(model, seeds[0], **backend_options)
    probe = first_backend.evaluate(first_backend.initial_adapter(8))
    selected_metric = detect_metric(probe, metric)
    settings = json.loads(json.dumps(_settings(
        model=model, seeds=seeds, ticks=ticks, methods=methods, conditions=conditions,
        metric=selected_metric, example_cap=example_cap, clip_norm=clip_norm,
        staleness_power=staleness_power, dataset_dir=dataset_dir,
        max_length=max_length, eval_max_examples=eval_max_examples, learning_rate=learning_rate,
    )))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "study.json"
    if manifest.exists() and not force:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous != settings:
            raise ValueError(f"existing study settings differ in {output}; use --force or a new --output")
    manifest.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for seed in seeds:
        pending = [
            (condition, method)
            for condition in conditions for method in methods
            if supports(condition, method) and (force or not _run_path(output, seed, condition.name, method).exists())
        ]
        if not pending:
            continue
        backend = first_backend if seed == seeds[0] else get_backend(model, seed, **backend_options)
        for condition, method in pending:
            started = perf_counter()
            print(f"Running seed {seed}, {condition.name}, {method}", flush=True)
            _write_run(
                _run_path(output, seed, condition.name, method),
                run_case(
                    backend, seed, ticks, condition, method, example_cap=example_cap,
                    clip_norm=clip_norm, staleness_power=staleness_power,
                ),
            )
            print(f"Completed in {perf_counter() - started:.1f}s", flush=True)

    summary = summarize(output)
    if not summary["ranking"]:
        raise ValueError("no runnable method-condition pairs were selected")
    if plot_charts:
        plot(summary, output)
    write_results(summary, output)
    _write_json(output / "summary.json", summary)
    return summary


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize(directory: Path) -> dict:
    """Validate recorded runs and compute per-condition and overall scores."""
    settings = json.loads((directory / "study.json").read_text(encoding="utf-8"))
    metric = settings["primary_metric"]
    seeds, ticks, methods = settings["seeds"], settings["ticks"], settings["methods"]
    conditions = {name: Condition(**values) for name, values in settings["conditions"].items()}
    runs = []
    for seed in seeds:
        for name, condition in conditions.items():
            for method in methods:
                if not supports(condition, method):
                    continue
                path = _run_path(directory, seed, name, method)
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                if not rows or rows[0]["tick"] != -1:
                    raise ValueError(f"incomplete training sequence in {path}")
                if [row["tick"] for row in rows] != list(range(-1, rows[-1]["tick"] + 1)):
                    raise ValueError(f"non-sequential simulation ticks in {path}")
                if rows[-1]["tick"] < ticks - 1:
                    raise ValueError(f"incomplete training sequence in {path}")
                if any(row.get(key) for row in rows for key in ("missing", "invalid")):
                    raise ValueError(f"training replies failed in {path}")
                if rows[-1].get(metric) is None or not isfinite(rows[-1][metric]):
                    raise ValueError(f"missing final {metric} in {path}")
                initial = rows[0].get(metric)
                if initial is None or not isfinite(initial):
                    raise ValueError(f"missing initial {metric} in {path}")
                observed = {(row["tick"], client) for row in rows for client in row.get("dropped", ())}
                profiles = condition_profiles(condition, (1, 1, 1, 1, 1))
                expected = lost_uploads(profiles, ticks, condition.outages, condition.dropout_rate, seed)
                if observed != expected:
                    raise ValueError(f"observed dropouts differ from the seeded schedule in {path}")
                total_tokens = 0
                curve = []
                for row in rows:
                    total_tokens += row.get("supervised_tokens", 0)
                    if row["tick"] >= 0 and isinstance(row.get(metric), (int, float)):
                        curve.append({
                            "tick": row["tick"], "version": row["version"],
                            "supervised_tokens": total_tokens, "value": row[metric],
                        })
                runs.append({
                    "seed": seed, "condition": name, "method": method,
                    "initial": initial, "final": rows[-1][metric], "curve": curve,
                    "updates": rows[-1]["version"],
                    "accepted_updates": sum(len(row.get("accepted_ages", ())) for row in rows),
                    "uploaded_bytes_per_training_tick": (
                        sum(row.get("adapter_upload_bytes", 0) for row in rows[1:ticks + 1]) / ticks
                    ),
                    "supervised_tokens": total_tokens,
                })

    by_cell = {(run["seed"], run["condition"], run["method"]): run for run in runs}
    condition_results = {}
    for name, condition in conditions.items():
        available = [method for method in methods if supports(condition, method)]
        if not available:
            continue
        result = {
            "label": condition.label, "description": condition.description,
            "methods": available,
            "unsupported": [method for method in methods if method not in available],
        }
        for seed in seeds:
            quality = normalized_scores(
                {method: by_cell[(seed, name, method)]["final"] for method in available},
            )
            cost = normalized_scores(
                {method: by_cell[(seed, name, method)]["uploaded_bytes_per_training_tick"] for method in available},
            )
            for method, score in quality.items():
                by_cell[(seed, name, method)]["quality_score"] = score
                by_cell[(seed, name, method)]["cost_score"] = cost[method]
        for field, source in (
            ("final", "final"), ("quality_score", "quality_score"),
            ("uploaded_bytes_per_training_tick", "uploaded_bytes_per_training_tick"),
            ("cost_score", "cost_score"), ("accepted_updates", "accepted_updates"),
        ):
            result[field] = {
                method: _stats([by_cell[(seed, name, method)][source] for seed in seeds])
                for method in available
            }
        winners = []
        best = min(result["final"][method]["mean"] for method in available)
        for method in available:
            if abs(result["final"][method]["mean"] - best) <= 1e-12:
                winners.append(method)
        result["winners"] = winners
        condition_results[name] = result

    overall = {}
    for method in methods:
        cells = [
            condition_results[name]["quality_score"][method]
            for name in conditions if name in condition_results and method in condition_results[name]["methods"]
        ]
        costs = [
            condition_results[name]["cost_score"][method]
            for name in conditions if name in condition_results and method in condition_results[name]["methods"]
        ]
        wins = sum(
            method in condition_results[name]["winners"]
            for name in conditions if name in condition_results and method in condition_results[name]["methods"]
        )
        overall[method] = {
            "conditions": len(cells),
            "quality_score": _stats([cell["mean"] for cell in cells]) if cells else None,
            "cost_score": _stats([cell["mean"] for cell in costs]) if costs else None,
            "wins": wins,
            "unsupported_conditions": [
                name for name in conditions
                if name not in condition_results or method not in condition_results[name]["methods"]
            ],
        }
    ranking = sorted(
        (method for method in methods if overall[method]["quality_score"] is not None),
        key=lambda method: (
            -overall[method]["quality_score"]["mean"],
            -(overall[method]["cost_score"]["mean"] if overall[method]["cost_score"] else 0),
            method,
        ),
    )
    for index, method in enumerate(ranking, start=1):
        overall[method]["rank"] = index
    return {
        "settings": settings, "metric": metric,
        "runs": runs, "conditions": condition_results, "overall": overall,
        "ranking": ranking,
    }


def plot(summary: dict, directory: Path) -> None:
    """Write the quality, ranking, cost and convergence charts."""
    import os
    # Some launchers leave XDG paths unexpanded; keep the chart cache out of the checkout.
    broken_xdg = False
    for name in ("MPLCONFIGDIR", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):
        value = os.environ.get(name)
        if value and value.startswith("~"):
            broken_xdg = True
            os.environ[name] = os.path.expanduser(value)
    if broken_xdg and not os.environ.get("MPLCONFIGDIR"):
        from tempfile import gettempdir
        os.environ["MPLCONFIGDIR"] = str(Path(gettempdir()) / "matplotlib-fedlora")
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    settings = summary["settings"]
    metric = summary["metric"]
    label = _metric_label(metric)
    conditions = summary["conditions"]
    names = list(conditions)
    method_order = settings["methods"]
    ranking = summary["ranking"]
    colors = {method: METHOD_COLORS.get(method, "#6b7280") for method in method_order}
    labels = {method: METHOD_LABELS.get(method, method) for method in method_order}
    ncols = 3 if len(names) > 4 else 2
    nrows = (len(names) + ncols - 1) // ncols
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    # Final quality per condition.
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.5 * nrows), squeeze=False, layout="constrained")
    for axis, name in zip(axes.flat, names, strict=False):
        result = conditions[name]
        methods = result["methods"]
        positions = np.arange(len(methods))
        means = [result["final"][method]["mean"] for method in methods]
        errors = [result["final"][method]["std"] for method in methods]
        axis.bar(positions, means, yerr=errors, color=[colors[m] for m in methods], capsize=2)
        axis.set_xticks(positions, [labels[m] for m in methods], rotation=35, ha="right", fontsize=8)
        axis.set_title(result["label"], loc="left", fontsize=10)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    fig.suptitle("Final held-out quality by condition (lower is better; error bars are one sample SD across seeds)")
    fig.savefig(directory / "quality-by-condition.png", dpi=170)
    plt.close(fig)

    # Method × condition quality score heatmap.
    ordered_methods = [method for method in ranking if any(
        method in conditions[name]["methods"] for name in names
    )]
    heat = np.full((len(ordered_methods), len(names)), np.nan)
    raw = np.full((len(ordered_methods), len(names)), np.nan)
    for row, method in enumerate(ordered_methods):
        for column, name in enumerate(names):
            if method in conditions[name]["methods"]:
                heat[row, column] = conditions[name]["quality_score"][method]["mean"]
                raw[row, column] = conditions[name]["final"][method]["mean"]
    cmap = LinearSegmentedColormap.from_list("quality", ("#f2f4f7", "#b7d8c2", "#1d7a55"))
    cmap = cmap.with_extremes(bad="#e5e7eb")
    fig, axis = plt.subplots(
        figsize=(max(8, 1.35 * len(names) + 3), max(4, 0.62 * len(ordered_methods) + 2)),
        layout="constrained",
    )
    image = axis.imshow(np.ma.masked_invalid(heat), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    axis.set_xticks(range(len(names)), [conditions[name]["label"] for name in names], rotation=30, ha="right")
    axis.set_yticks(range(len(ordered_methods)), [labels[method] for method in ordered_methods])
    for row, method in enumerate(ordered_methods):
        for column, name in enumerate(names):
            if np.isnan(heat[row, column]):
                axis.text(column, row, "n/a", ha="center", va="center", fontsize=8, color="#6b7280")
            else:
                axis.text(
                    column, row, f"{heat[row, column]:.0f}\n{raw[row, column]:.4g}",
                    ha="center", va="center", fontsize=8,
                    color="white" if heat[row, column] >= 58 else "#17202a",
                )
    axis.set_title("Normalized quality by condition\n(100 = best method; 0 = worst; cells show score and raw final value)")
    colorbar = fig.colorbar(image, ax=axis, shrink=0.8)
    colorbar.set_label("Quality score (higher is better)")
    fig.savefig(directory / "quality-heatmap.png", dpi=170)
    plt.close(fig)

    # Overall ranking and upload efficiency.
    fig, axes = plt.subplots(1, 2, figsize=(12, max(3.2, 0.55 * len(ranking) + 1.8)), layout="constrained")
    positions = np.arange(len(ranking))
    quality = [summary["overall"][method]["quality_score"]["mean"] for method in ranking]
    quality_error = [summary["overall"][method]["quality_score"]["std"] for method in ranking]
    cost = [summary["overall"][method]["cost_score"]["mean"] for method in ranking]
    cost_error = [summary["overall"][method]["cost_score"]["std"] for method in ranking]
    axes[0].barh(positions, quality, xerr=quality_error, color=[colors[m] for m in ranking], capsize=2)
    axes[1].barh(positions, cost, xerr=cost_error, color=[colors[m] for m in ranking], capsize=2)
    for index, method in enumerate(ranking):
        info = summary["overall"][method]
        wins = f"{info['wins']} win{'s' if info['wins'] != 1 else ''}"
        axes[0].text(
            quality[index] + quality_error[index] + 2.0, index,
            f"{quality[index]:.0f} · {wins} · {info['conditions']} conditions",
            va="center", fontsize=8,
        )
        axes[1].text(cost[index] + cost_error[index] + 2.0, index, f"{cost[index]:.0f}", va="center", fontsize=8)
    for axis, title, xlabel, limit in (
        (axes[0], "Quality across conditions", "Mean normalized quality score (higher is better)", 155),
        (axes[1], "Upload efficiency across conditions", "Mean normalized cost score (higher is cheaper)", 125),
    ):
        axis.set_yticks(positions, [labels[method] for method in ranking])
        axis.invert_yaxis()
        axis.set_xlim(0, limit)
        axis.set_xlabel(xlabel)
        axis.set_title(title, loc="left")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
    fig.suptitle("Overall ranking across all supported conditions (error bars are one sample SD across condition means)")
    fig.savefig(directory / "overall-ranking.png", dpi=170)
    plt.close(fig)

    # Quality versus communication cost.
    fig, axis = plt.subplots(figsize=(9.6, 5.4), layout="constrained")
    handles = []
    for method in ranking:
        x = summary["overall"][method]["cost_score"]["mean"]
        y = summary["overall"][method]["quality_score"]["mean"]
        handle = axis.scatter(x, y, s=80, color=colors[method], edgecolor="white", linewidth=0.8, zorder=3)
        handles.append((handle, labels[method]))
    axis.set_xlim(0, 108)
    axis.set_ylim(0, 108)
    axis.set_xlabel("Mean upload efficiency score (100 = smallest uploads among methods in the condition)")
    axis.set_ylabel("Mean normalized quality score (100 = best final quality)")
    axis.set_title("Quality versus upload cost\nTop-right is both good and cheap", loc="left")
    axis.grid(alpha=0.22)
    axis.legend(
        [handle for handle, _ in handles], [label for _, label in handles],
        loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=8,
    )
    fig.savefig(directory / "quality-cost.png", dpi=170)
    plt.close(fig)

    # Convergence by condition.
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.3 * nrows), squeeze=False, layout="constrained")
    for axis, name in zip(axes.flat, names, strict=False):
        result = conditions[name]
        for method in result["methods"]:
            curves = {}
            for run in summary["runs"]:
                if run["condition"] == name and run["method"] == method:
                    for point in run["curve"]:
                        curves.setdefault(point["tick"], []).append(point["value"])
            x = sorted(curves)
            y = [mean(curves[tick]) for tick in x]
            axis.plot(
                x, y, color=colors[method], linewidth=1.5, label=labels[method],
                linestyle=METHOD_LINESTYLES.get(method, "-"),
            )
        all_values = [
            point["value"] for run in summary["runs"] if run["condition"] == name for point in run["curve"]
        ]
        if all_values and min(all_values) > 0 and max(all_values) / min(all_values) > 10:
            axis.set_yscale("log")
        axis.set_title(result["label"], loc="left", fontsize=10)
        axis.set_xlabel("Training tick")
        axis.set_ylabel(label)
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)
    for axis in axes.flat[len(names):]:
        axis.set_visible(False)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="outside lower center", ncols=min(4, len(handles)), frameon=False, fontsize=8)
    fig.suptitle("Validation by training tick (mean across seeds; lower is better)")
    fig.savefig(directory / "convergence.png", dpi=170)
    plt.close(fig)


def write_results(summary: dict, directory: Path) -> None:
    """Write a concise Markdown summary next to the charts."""
    settings = summary["settings"]
    metric = summary["metric"]
    label = _metric_label(metric)
    seeds = ", ".join(map(str, settings["seeds"]))
    lines = [
        "# Aggregation method benchmark", "",
        f"All runs use `{settings['model']}` with {settings['ticks']} training ticks, seeds {seeds}, "
        f"uniform rank-8 clients except the mixed-rank condition, and the same shared conditions. "
        f"Primary metric: **{label}** (lower is better).", "",
        "Quality and cost scores are normalized within each condition and seed across the methods that "
        "support that condition: 100 is the best method and 0 the worst. The overall score averages "
        "condition-level scores; the table notes each method's win count and number of supported conditions. "
        "Fixed-rank methods cannot run the mixed-rank condition.", "",
        "| Rank | Method | Mean quality score | Wins | Conditions | Upload efficiency | Quality by condition |",
        "| ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for method in summary["ranking"]:
        info = summary["overall"][method]
        quality = info["quality_score"]
        cost = info["cost_score"]
        qualities = ", ".join(
            f"{name}: {summary['conditions'][name]['quality_score'][method]['mean']:.0f}"
            for name in summary["conditions"] if method in summary["conditions"][name]["methods"]
        )
        lines.append(
            f"| {info['rank']} | {METHOD_LABELS.get(method, method)} | {quality['mean']:.1f} ± {quality['std']:.1f} | "
            f"{info['wins']} | {info['conditions']} | {cost['mean']:.1f} ± {cost['std']:.1f} | {qualities} |"
        )
    lines.extend(["", "## Conditions", ""])
    for name, result in summary["conditions"].items():
        lines.extend([
            f"### {result['label']} (`{name}`)", "",
            result["description"], "",
            f"Best final quality: {', '.join(METHOD_LABELS.get(m, m) for m in result['winners'])}.", "",
            "| Method | Final " + label + " | Score | Upload KiB/tick | Updates |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for method in sorted(result["methods"], key=lambda item: result["final"][item]["mean"]):
            lines.append(
                f"| {METHOD_LABELS.get(method, method)} | "
                f"{result['final'][method]['mean']:.6g} ± {result['final'][method]['std']:.3g} | "
                f"{result['quality_score'][method]['mean']:.1f} | "
                f"{result['uploaded_bytes_per_training_tick'][method]['mean'] / 1024:.1f} | "
                f"{result['accepted_updates'][method]['mean']:.1f} |"
            )
        if result["unsupported"]:
            lines.extend(["", "Not applicable: " + ", ".join(
                METHOD_LABELS.get(method, method) for method in result["unsupported"]
            ) + "."])
        lines.append("")
    chart_links = [
        (title, filename) for title, filename in (
            ("Final quality by condition", "quality-by-condition.png"),
            ("Quality score heatmap", "quality-heatmap.png"),
            ("Overall ranking and upload efficiency", "overall-ranking.png"),
            ("Quality versus upload cost", "quality-cost.png"),
            ("Convergence by condition", "convergence.png"),
        ) if (directory / filename).is_file()
    ]
    if chart_links:
        lines.extend(["## Charts", ""])
        lines.extend(f"- [{title}]({filename})" for title, filename in chart_links)
        lines.append("")
    lines.extend([
        "Results depend on the backend, workload, seeds and conditions. The fixture has one linear layer "
        "and is intended for fast method comparison; use a language-model backend with prepared data for "
        "perplexity claims. Raw simulation rows are in `runs/`.", "",
        "[Summary metrics](summary.json) · [Study settings](study.json)", "",
    ])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    use_prepared_hf_cache()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/aggregation-benchmark"))
    parser.add_argument("--model", choices=("fixture", "gpt-neo", "tinystories", "tinystories-2k"), default="fixture")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 41])
    parser.add_argument("--ticks", type=int, default=8)
    parser.add_argument("--methods", nargs="+", choices=FEDERATED_METHODS, default=list(FEDERATED_METHODS))
    parser.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument("--metric", help="override the automatically selected lower-is-better evaluation metric")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--eval-max-examples", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--example-cap", type=int, default=25)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--staleness-power", type=float, default=1.0)
    parser.add_argument("--no-charts", action="store_true", help="skip the optional matplotlib charts")
    parser.add_argument("--force", action="store_true", help="rerun matching completed runs and replace the manifest")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must contain distinct non-negative values")
    if args.ticks < 1:
        parser.error("--ticks must be positive")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must contain distinct methods")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("--conditions must contain distinct conditions")
    if args.example_cap < 0 or not isfinite(args.clip_norm) or args.clip_norm < 0 or args.staleness_power < 0:
        parser.error("example cap, clip norm and staleness power must be non-negative")
    if not args.no_charts:
        from importlib.util import find_spec
        if find_spec("matplotlib") is None:
            parser.error("charts require matplotlib; install './scripts[report]' or pass --no-charts")
    conditions = [CONDITIONS[name] for name in args.conditions]
    run_study(
        args.output, model=args.model, seeds=args.seeds, ticks=args.ticks,
        methods=args.methods, conditions=conditions, metric=args.metric,
        example_cap=args.example_cap, clip_norm=args.clip_norm,
        staleness_power=args.staleness_power, dataset_dir=args.dataset_dir,
        max_length=args.max_length, eval_max_examples=args.eval_max_examples,
        learning_rate=args.learning_rate, plot_charts=not args.no_charts, force=args.force,
    )


if __name__ == "__main__":
    main()

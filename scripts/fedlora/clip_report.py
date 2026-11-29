"""Report the locked clipping selection and paired 50% dropout measurements."""

import argparse
import json
from pathlib import Path

from .clip_study import (
    BOUNDS, MAX_GINI_INCREASE, REFERENCE, locked_selection, study_settings, summarize_phase,
)


def summarize(directory: Path, reference: Path, policy: Path, data: Path) -> dict:
    settings, matched = study_settings(reference, policy, data)
    if json.loads((directory / "study.json").read_text(encoding="utf-8")) != settings:
        raise ValueError("the clipping study settings or reference endpoints differ")
    selection = locked_selection(directory, policy, data, matched)
    if json.loads((directory / "selection.json").read_text(encoding="utf-8")) != selection:
        raise ValueError("the locked clipping selection does not match the tuning traces")
    tune = summarize_phase(directory, policy, data, matched, "tune", tuple(BOUNDS))
    stress_bounds = tuple(dict.fromkeys((REFERENCE, selection["selected"])))
    stress = summarize_phase(directory, policy, data, matched, "stress", stress_bounds)
    return {"settings": settings, "matched_settings": matched, "selection": selection, "tune": tune, "stress": stress}


def plot(report: dict, path: Path) -> None:
    from matplotlib import pyplot as plt

    selected = report["selection"]["selected"]
    colors = {REFERENCE: "#57697b", "1.0": "#1a776a", "2.0": "#9b502c", "off": "#84688e"}
    markers = {REFERENCE: "o", "1.0": "^", "2.0": "s", "off": "x"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), layout="constrained")
    for axis, phase, title in zip(
        axes, ("tune", "stress"), ("30% dropout tuning", "50% dropout stress test"), strict=True,
    ):
        conditions = report[phase]
        points = []
        for bound, result in conditions.items():
            inequality = result["gini"]
            loss = result["final"]["worst_client_perplexity"]
            color = colors[bound]
            points.append((inequality["mean"], loss["mean"]))
            axis.errorbar(
                inequality["mean"], loss["mean"], xerr=inequality["std"], yerr=loss["std"], capsize=4,
                marker="D" if bound == selected else markers[bound], color=color,
                markerfacecolor="white" if bound == "2.0" else color,
                markersize=8 if bound == "2.0" else 5,
                label=f"{bound} (selected)" if bound == selected else bound,
            )
        if phase == "tune":
            axis.plot([point[0] for point in points], [point[1] for point in points],
                      "--", color="#8b929c", alpha=0.55, zorder=0)
        limit = conditions[REFERENCE]["gini"]["mean"] + MAX_GINI_INCREASE
        axis.axvline(limit, linestyle=":", color="#9da0a5", linewidth=1.2, label="Gini budget")
        axis.set(title=title, xlabel="Cumulative client influence Gini", ylabel="Worst-client holdout perplexity")
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Choosing a server update-clipping bound")
    fig.supxlabel("Error bars show one sample SD across seeds.", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _phase_rows(conditions: dict) -> list[str]:
    rows = [
        "| Bound | Global perplexity | Worst-client perplexity | Influence Gini | Clipped updates |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bound, result in conditions.items():
        global_ppl = result["final"]["global_perplexity"]
        worst = result["final"]["worst_client_perplexity"]
        gini = result["gini"]
        rows.append(
            f"| {bound} | {global_ppl['mean']:.1f} ± {global_ppl['std']:.1f} | "
            f"{worst['mean']:.1f} ± {worst['std']:.1f} | {gini['mean']:.4f} ± {gini['std']:.4f} | "
            f"{result['clipped']}/{result['accepted']} |"
        )
    return rows


def write_results(report: dict, directory: Path) -> None:
    matched = report["matched_settings"]
    seeds = ", ".join(map(str, matched["seeds"]))
    chosen = report["selection"]["selected"]
    tune = report["tune"]
    stress = report["stress"]
    gini_budget = tune[REFERENCE]["gini"]["mean"] + MAX_GINI_INCREASE
    choice = stress[chosen]
    worst = choice["paired_perplexity"]["worst_client_perplexity"]["percent_difference"]
    global_change = choice["paired_perplexity"]["global_perplexity"]["percent_difference"]
    gini = choice["paired_gini"]["difference"]
    lines = [
        "# Server clipping threshold selection", "",
        f"FP32 TinyStories 2K on Dolly-15k, {matched['ticks']} training ticks per seed, seeds {seeds}. "
        "All arms used compact SVD with the same client weight cap, staleness discount, local training, "
        "and complete holdout evaluation.", "",
        "## 30% capability-correlated dropout", "",
        f"The selection minimizes mean worst-client perplexity among finite bounds with mean influence "
        f"Gini at most {MAX_GINI_INCREASE:.2f} above the 0.5 reference. The observed tuning ceiling was "
        f"{gini_budget:.4f}. The selected bound was **{chosen}**.", "",
        *_phase_rows(tune), "",
        "The 0.5 and off traces came from the matched policy ablation. Each row reports mean ± sample SD "
        "across seeds, with clipped-update counts summed across seeds.", "",
        "## 50% capability-correlated dropout", "",
        "The 50% schedules use independent outage seeds. The training seeds and Dolly splits are shared "
        "with tuning. The selection and tuning trace hashes were recorded before the stress runs started.", "",
        *_phase_rows(stress), "",
    ]
    if chosen == REFERENCE:
        lines.append("The selection retained 0.5. The stress test ran the chosen setting on all three new schedules.")
    else:
        lines.append(
            f"Relative to bound 0.5, the selected setting changed paired global perplexity by "
            f"{global_change['mean']:+.1f}% ± {global_change['std']:.1f}%, worst-client perplexity by "
            f"{worst['mean']:+.1f}% ± {worst['std']:.1f}%, and influence Gini by "
            f"{gini['mean']:+.4f} ± {gini['std']:.4f}."
        )
        if gini["mean"] > MAX_GINI_INCREASE:
            excess = gini["mean"] - MAX_GINI_INCREASE
            lines.append(f"The mean increase on the stress traces exceeded the tuning allowance by {excess:.4f}.")
    lines.extend(["", "[Trade-off chart](tradeoff.png) · [Selection record](selection.json) · [Metrics](summary.json)", ""])
    (directory / "results.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("outputs/matched-fp32"))
    parser.add_argument("--policy", type=Path, default=Path("outputs/policy-ablation"))
    parser.add_argument("--dataset-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    report = summarize(args.directory, args.reference, args.policy, args.dataset_root)
    plot(report, args.directory / "tradeoff.png")
    write_results(report, args.directory)
    (args.directory / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

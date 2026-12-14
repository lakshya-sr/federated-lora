import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fedlora.aggregation import FEDERATED_METHODS
from fedlora.aggregation_study import (
    CONDITIONS,
    Condition,
    condition_config,
    condition_profiles,
    normalized_scores,
    plot,
    run_study,
    supports,
)


class AggregationStudyTests(unittest.TestCase):
    def test_conditions_set_profiles_and_use_valid_server_ranks(self):
        clean = condition_profiles(CONDITIONS["clean"], (50, 25, 15, 7, 3))
        self.assertEqual([profile.rank for profile in clean], [8] * 5)
        self.assertEqual([profile.delay_ticks for profile in clean], [0, 0, 1, 1, 2])

        mixed = condition_profiles(CONDITIONS["mixed-ranks"], (50, 25, 15, 7, 3))
        self.assertEqual([profile.rank for profile in mixed], [2, 16, 16, 2, 4])

        delayed = condition_profiles(CONDITIONS["delayed"], (50, 25, 15, 7, 3))
        self.assertEqual([profile.delay_ticks for profile in delayed], [0, 0, 1, 2, 3])

        skewed = condition_profiles(CONDITIONS["skewed-weights"], (50, 25, 15, 7, 3))
        self.assertEqual([profile.examples for profile in skewed], [70, 15, 8, 5, 2])

        fixed = condition_config(CONDITIONS["clean"], "fedit", seed=17, ticks=2)
        self.assertEqual((fixed.global_rank, fixed.fixed_rank), (8, 8))
        buffered = condition_config(CONDITIONS["clean"], "compact", seed=17, ticks=2)
        self.assertEqual((buffered.global_rank, buffered.fixed_rank), (16, None))

    def test_fixed_rank_methods_are_ineligible_for_mixed_ranks(self):
        condition = CONDITIONS["mixed-ranks"]
        self.assertFalse(supports(condition, "fedit"))
        self.assertFalse(supports(condition, "ffa-lora"))
        for method in ("flora", "flexlora", "fedit-padded", "dense", "compact"):
            with self.subTest(method=method):
                self.assertTrue(supports(condition, method))

    def test_normalized_scores_put_best_at_100(self):
        self.assertEqual(
            normalized_scores({"fed": 3.0, "best": 1.0, "middle": 2.0}),
            {"fed": 0.0, "best": 100.0, "middle": 50.0},
        )
        self.assertEqual(normalized_scores({"a": 2.0, "b": 2.0}), {"a": 100.0, "b": 100.0})
        self.assertEqual(
            normalized_scores({"a": 1.0, "b": 3.0}, lower_is_better=False),
            {"a": 0.0, "b": 100.0},
        )

    def test_matrix_runs_resumes_and_writes_summary(self):
        conditions = [CONDITIONS["clean"], CONDITIONS["mixed-ranks"]]
        options = dict(
            seeds=[17], ticks=2, methods=list(FEDERATED_METHODS), conditions=conditions,
            plot_charts=False,
        )
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            summary = run_study(output, **options)
            self.assertEqual(summary["conditions"]["clean"]["methods"], list(FEDERATED_METHODS))
            self.assertEqual(
                summary["conditions"]["mixed-ranks"]["methods"],
                [method for method in FEDERATED_METHODS if supports(conditions[1], method)],
            )
            self.assertEqual(set(summary["ranking"]), set(FEDERATED_METHODS))
            self.assertEqual(
                sorted(path.name for path in (output / "runs").iterdir()),
                sorted([f"seed17-clean-{method}.jsonl" for method in FEDERATED_METHODS] + [
                    f"seed17-mixed-ranks-{method}.jsonl"
                    for method in FEDERATED_METHODS if supports(conditions[1], method)
                ]),
            )
            for result in summary["conditions"].values():
                scores = [value["mean"] for value in result["quality_score"].values()]
                self.assertAlmostEqual(max(scores), 100.0)
                self.assertAlmostEqual(min(scores), 0.0)
            self.assertTrue((output / "results.md").is_file())
            self.assertIn("Aggregation method benchmark", (output / "results.md").read_text())
            self.assertEqual(summary["settings"]["primary_metric"], "fixture_mse")
            self.assertTrue((output / "summary.json").is_file())

            again = run_study(output, **options)
            self.assertEqual(again["ranking"], summary["ranking"])
            with self.assertRaisesRegex(ValueError, "settings differ"):
                run_study(output, **{**options, "ticks": 3})


    def test_conditions_without_a_selected_compatible_method_are_skipped(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            summary = run_study(
                output, seeds=[17], ticks=2, methods=["fedit"],
                conditions=[CONDITIONS["clean"], CONDITIONS["mixed-ranks"]],
                plot_charts=False,
            )
            self.assertEqual(list(summary["conditions"]), ["clean"])
            self.assertEqual(summary["ranking"], ["fedit"])
        with TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "no selected method"):
                run_study(
                    Path(temporary), seeds=[17], ticks=2, methods=["fedit"],
                    conditions=[CONDITIONS["mixed-ranks"]], plot_charts=False,
                )

    @unittest.skipUnless(importlib.util.find_spec("matplotlib") is not None, "matplotlib is optional")
    def test_plot_writes_all_charts(self):
        conditions = [CONDITIONS["clean"], CONDITIONS["mixed-ranks"]]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            summary = run_study(
                output, seeds=[17], ticks=2, methods=list(FEDERATED_METHODS),
                conditions=conditions, plot_charts=False,
            )
            plot(summary, output)
            self.assertEqual(
                {path.name for path in output.glob("*.png")},
                {
                    "quality-by-condition.png", "quality-heatmap.png", "overall-ranking.png",
                    "quality-cost.png", "convergence.png",
                },
            )


if __name__ == "__main__":
    unittest.main()

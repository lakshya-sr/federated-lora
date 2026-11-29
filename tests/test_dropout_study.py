import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from fedlora import fixture
from fedlora.clip_study import REFINEMENT, choose_bound, schedule_seed
from fedlora.dropout_report import summarize
from fedlora.dropout_study import _reuse_run, study_configs, sweep_configs
from fedlora.dropout_sweep_report import summarize as summarize_sweep
from fedlora.policy_report import _policies
from fedlora.precision_report import _trace as read_precision_trace
from fedlora.profiles import device_profiles, lost_uploads, precision_metadata
from fedlora.simulation import Job, TrainingResult, simulate
from fedlora.training_cache import cached_training


def evaluate_fixture(adapter, seed):
    metric = 1 + fixture.evaluate(adapter, seed)["fixture_mse"]
    return {
        "global_perplexity": metric,
        "worst_client_perplexity": metric,
        **{f"client_{index}_perplexity": metric for index in range(5)},
    }


class DropoutStudyTests(unittest.TestCase):
    def test_clip_selection_minimizes_worst_client_perplexity_within_the_gini_budget(self):
        conditions = {
            bound: {"gini": {"mean": gini}, "final": {"worst_client_perplexity": {"mean": loss}}}
            for bound, gini, loss in (
                ("0.5", 0.387, 5400), ("1.0", 0.395, 4500), ("2.0", 0.410, 3800),
                ("off", 0.390, 3600),
            )
        }
        self.assertEqual(choose_bound(conditions), "1.0")

    def test_clip_refinement_uses_a_tighter_selection_budget_and_new_stress_schedule(self):
        conditions = {
            bound: {"gini": {"mean": gini}, "final": {"worst_client_perplexity": {"mean": loss}}}
            for bound, gini, loss in (
                ("0.5", 0.387, 5400), ("0.75", 0.396, 4700),
                ("0.875", 0.404, 4400), ("1.0", 0.390, 4100),
            )
        }
        candidates = ("0.5", *REFINEMENT.new_bounds)
        chosen = choose_bound(conditions, REFINEMENT.tuning_allowance, candidates)
        self.assertEqual(chosen, "0.75")
        self.assertEqual(REFINEMENT.stress_bounds(chosen), ("0.5", "1.0", "0.75"))
        self.assertEqual(schedule_seed(17, "tune", REFINEMENT), 17)
        self.assertNotEqual(schedule_seed(17, "stress", REFINEMENT), schedule_seed(17, "stress"))

    def test_independent_outage_seed_changes_the_schedule_without_changing_the_training_seed(self):
        seed = 17
        config = study_configs(seed, ticks=4, cap=20, clip=0.01)["correlated"]
        profiles = device_profiles()

        def train_batch(jobs):
            return {
                job.profile.client_id: TrainingResult(fixture.train(job, seed), 12, 8)
                for job in jobs
            }

        initial = fixture.initial_adapter(seed, 16)
        alternate_seed = schedule_seed(seed, "stress")

        def run(outage_seed):
            rows = list(simulate(
                config, initial, train_batch, lambda adapter: evaluate_fixture(adapter, seed),
                profiles=profiles, outage_seed=outage_seed,
            ))
            observed = {(row["tick"], client) for row in rows[1:] for client in row["dropped"]}
            return rows, observed

        original, original_drops = run(None)
        stressed, stressed_drops = run(alternate_seed)
        self.assertEqual(
            stressed_drops, lost_uploads(profiles, config.ticks, config.outages, config.dropout_rate, alternate_seed),
        )
        self.assertNotEqual(stressed_drops, original_drops)
        self.assertEqual(
            [row["supervised_tokens"] for row in original[1:]],
            [row["supervised_tokens"] for row in stressed[1:]],
        )

    def test_training_resume_replays_only_the_same_dispatched_adapter(self):
        seed = 17
        profile = device_profiles()[-1]
        job = Job(profile, 0, 0, fixture.initial_adapter(seed, profile.rank))
        calls = []

        def train(job):
            calls.append(job)
            return TrainingResult(fixture.train(job, seed), 12, 8, 100)

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            original = cached_training(train, directory, "study")([job])[profile.client_id]
            resumed = cached_training(train, directory, "study")([job])[profile.client_id]
            self.assertEqual(len(calls), 1)
            self.assertEqual(resumed.supervised_tokens, original.supervised_tokens)
            self.assertEqual(resumed.frozen_parameter_bytes, original.frozen_parameter_bytes)
            self.assertEqual(
                resumed.adapter["projection"].a.tobytes(), original.adapter["projection"].a.tobytes(),
            )
            self.assertEqual(
                resumed.adapter["projection"].b.tobytes(), original.adapter["projection"].b.tobytes(),
            )
            changed = Job(profile, 0, 0, fixture.initial_adapter(seed + 1, profile.rank))
            cached_training(train, directory, "study")([changed])
            self.assertEqual(len(calls), 2)

    def test_precision_trace_rejects_a_storage_change_between_ticks(self):
        seed = 17
        config = study_configs(seed, ticks=2, cap=20, clip=0.01)["zero"]
        profiles = device_profiles(precision_profile="mixed")
        expected = precision_metadata(profiles)["client_precision"]

        def train_batch(jobs):
            return {
                job.profile.client_id: TrainingResult(
                    fixture.train(job, seed),
                    frozen_parameter_bytes=10 if job.profile.precision == "nf4" else 20,
                )
                for job in jobs
            }

        rows = list(simulate(
            config, fixture.initial_adapter(seed, 16), train_batch,
            lambda adapter: evaluate_fixture(adapter, seed), profiles=profiles,
            time_aggregation=True,
        ))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "mixed.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            _, storage = read_precision_trace(path, expected, config.ticks)
            self.assertEqual(storage["4"], 10)

            rows[2]["frozen_parameter_bytes_by_client"][4] = 20
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent frozen parameter storage"):
                read_precision_trace(path, expected, config.ticks)

    def test_policy_validator_rejects_weights_that_disagree_with_the_config(self):
        seed = 17
        config = study_configs(seed, ticks=4, cap=20, clip=0.01)["correlated"]
        profiles = device_profiles()

        def train_batch(jobs):
            return {job.profile.client_id: TrainingResult(fixture.train(job, seed)) for job in jobs}

        rows = list(simulate(
            config, fixture.initial_adapter(seed, 16), train_batch,
            lambda adapter: evaluate_fixture(adapter, seed),
            profiles=profiles, record_policy=True,
        ))
        counts = tuple(profile.examples for profile in profiles)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "run.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertGreater(_policies(path, config, counts)["clipped"], 0)

            commit = next(row for row in rows if row.get("update_policy"))
            next(iter(commit["update_policy"].values()))["effective_weight"] *= 2
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "logged policy weights disagree"):
                _policies(path, config, counts)

    def test_sweep_matches_loss_budgets_and_starts_bursts_contiguously(self):
        profiles = device_profiles()
        for seed in (17, 23, 41):
            configs = sweep_configs(seed, ticks=4, cap=20, clip=0.01)
            self.assertEqual(len(configs), 10)
            for name, config in configs.items():
                with self.subTest(seed=seed, condition=name):
                    lost = lost_uploads(profiles, 4, config.outages, config.dropout_rate, seed)
                    self.assertEqual(len(lost), round(20 * config.dropout_rate))
                    if name == "bursty-10":
                        (first, first_client), (second, second_client) = sorted(lost)
                        self.assertEqual(first_client, second_client)
                        self.assertEqual(second, first + 1)

    def test_sweep_report_pairs_runs_and_reuse_checks_split(self):
        seed = 17
        configs = sweep_configs(seed, ticks=2, cap=20, clip=0.01)
        settings = {
            "seeds": [seed],
            "runs": {str(seed): {k: asdict(v) for k, v in configs.items()}},
            "split_manifest_sha256": {str(seed): "split-a"},
        }
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "study.json").write_text(json.dumps(settings), encoding="utf-8")
            initial = fixture.initial_adapter(seed, 16)

            def train_batch(jobs):
                return {job.profile.client_id: TrainingResult(fixture.train(job, seed)) for job in jobs}

            for name, config in configs.items():
                rows = simulate(
                    config, initial, train_batch, lambda adapter: evaluate_fixture(adapter, seed),
                    record_policy=True, evaluate_on_commit=False,
                )
                (directory / f"seed{seed}-{name}.jsonl").write_text(
                    "\n".join(map(json.dumps, rows)), encoding="utf-8",
                )

            report = summarize_sweep(directory)
            zero = report["conditions"]["zero"]
            bursty = report["conditions"]["bursty-50"]
            self.assertEqual(bursty["observed_dropout_percent"], 50)
            metric = "worst_client_perplexity"
            self.assertAlmostEqual(
                bursty["perplexity_vs_zero"][metric]["difference"]["mean"],
                bursty["final"][metric]["mean"] - zero["final"][metric]["mean"],
            )
            source = directory / f"seed{seed}-zero.jsonl"
            target = directory / "reused.jsonl"
            different_split = {**settings, "split_manifest_sha256": {str(seed): "split-b"}}
            self.assertFalse(_reuse_run(source, target, settings, different_split, seed, "zero"))
            self.assertFalse(target.exists())
            self.assertTrue(_reuse_run(source, target, settings, settings, seed, "zero"))
            self.assertEqual(
                list(map(json.loads, source.read_text().splitlines())),
                list(map(json.loads, target.read_text().splitlines())),
            )
            variant = directory / f"seed{seed}-bursty-50.jsonl"
            changed = list(map(json.loads, variant.read_text().splitlines()))
            changed[1]["supervised_tokens"] += 1
            variant.write_text("\n".join(map(json.dumps, changed)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unmatched initial model or training budget"):
                summarize_sweep(directory)

    def test_paired_ablations_reuse_uploads_and_record_policy_effects(self):
        seed = 17
        configs = study_configs(seed, ticks=4, cap=20, clip=0.01)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            settings = {"seeds": [seed], "runs": {str(seed): {k: asdict(v) for k, v in configs.items()}}}
            (directory / "study.json").write_text(json.dumps(settings), encoding="utf-8")
            traces = {}

            def train_batch(jobs):
                return {job.profile.client_id: TrainingResult(fixture.train(job, seed)) for job in jobs}

            for name, config in configs.items():
                rows = list(simulate(
                    config, fixture.initial_adapter(seed, 16), train_batch,
                    lambda adapter: evaluate_fixture(adapter, seed),
                    record_policy=True, evaluate_on_commit=False,
                ))
                self.assertEqual(sum("global_perplexity" in row for row in rows), 2)
                traces[name] = [(row["dropped"], row["accepted_ages"]) for row in rows[1:]]
                (directory / f"seed{seed}-{name}.jsonl").write_text(
                    "\n".join(map(json.dumps, rows)), encoding="utf-8"
                )

            report = summarize(directory)
            for name in ("no-cap", "no-clip", "no-discount"):
                self.assertEqual(traces[name], traces["correlated"])
            conditions = report["conditions"]
            self.assertEqual(sum(conditions["random"]["mean_dropped_by_client"]), 6)
            self.assertEqual(sum(conditions["correlated"]["mean_dropped_by_client"]), 6)
            self.assertGreater(conditions["correlated"]["clipped"], 0)
            self.assertEqual(conditions["no-clip"]["clipped"], 0)
            self.assertAlmostEqual(sum(conditions["correlated"]["mean_effective_weight_share"]), 1)

import unittest
from dataclasses import replace

import numpy as np

from fedlora import fixture
from fedlora.adapters import Factors
from fedlora.influence import BackgroundDiagnostics, CommitMeasurement, adapter_distance, gini
from fedlora.profiles import device_profiles
from fedlora.simulation import DemoRunConfig, Reply, RunConfig, TrainingResult, UpdateBuffer, simulate


class InfluenceTests(unittest.TestCase):
    def test_demo_emits_ordered_exact_influence_and_final_validation(self):
        profiles = device_profiles(counts=(20, 10, 5))
        initial = fixture.initial_adapter(17, 16)
        def train(jobs):
            return {job.profile.client_id: TrainingResult(fixture.train(job, 17)) for job in jobs}
        def evaluate(adapter):
            return fixture.evaluate(adapter, 17)
        config = DemoRunConfig(ticks=3, buffer_size=2, outages="none")
        sync = list(simulate(config, initial, train, evaluate, profiles=profiles, measure=True))
        events = []
        with BackgroundDiagnostics(events.append, range(len(profiles))) as diagnostics:
            for row in simulate(
                config, initial, train, evaluate,
                profiles=profiles, measure=True, diagnostics=diagnostics,
            ):
                events.append({"event": "initial" if row["tick"] == -1 else "tick", **row})
        self.assertTrue(events[0]["validation_pending"])
        baseline = [event for event in events if event["event"] == "validation" and event["version"] == 0]
        self.assertEqual(baseline, [{"event": "validation", "version": 0, "fixture_mse": sync[0]["fixture_mse"]}])
        last_commit = max(i for i, event in enumerate(events) if event.get("accepted_ages"))
        self.assertGreater(events.index(baseline[0]), last_commit)
        expected = {row["version"]: row for row in sync if "influence_gini" in row}
        actual = [event for event in events if event["event"] == "influence"]
        self.assertEqual([row["version"] for row in actual], list(expected))
        for influence in actual:
            version = influence["version"]
            published = next(event for event in events if event["event"] == "tick" and event["version"] == version)
            self.assertLess(events.index(published), events.index(influence))
            self.assertEqual(influence["leave_one_out_influence"], expected[version]["leave_one_out_influence"])
            self.assertEqual(influence["influence_gini"], expected[version]["influence_gini"])
        last = events[-1]
        self.assertEqual(last["event"], "validation")
        self.assertEqual(last["version"], sync[-1]["version"])
        last_reference = next(row for row in reversed(sync) if "fixture_mse" in row)
        self.assertEqual(last["fixture_mse"], last_reference["fixture_mse"])

    def test_distance_is_invariant_to_factor_basis(self):
        a = np.array([[1, 2], [3, 4]], dtype=np.float32)
        b = np.array([[1, 2], [2, -1]], dtype=np.float32)
        original = {"layer": Factors(a, b)}
        permuted = {"layer": Factors(a[::-1], b[:, ::-1])}
        self.assertAlmostEqual(adapter_distance(original, permuted), 0.0, places=10)
        self.assertAlmostEqual(adapter_distance(original, {"layer": Factors(a, 2 * b)}), np.linalg.norm(b @ a), places=6)

    def test_leave_one_out_reweights_remaining_updates_and_counts_absent_clients(self):
        a = np.eye(16, dtype=np.float32)
        b = np.zeros_like(a)
        initial = {"layer": Factors(a, b)}
        profiles = device_profiles()
        for example_cap, expected in ((0, (1.6, 0.4)), (1, (1.0, 1.0))):
            config = RunConfig(example_cap=example_cap, clip_norm=0)
            buffer = UpdateBuffer(config, initial, 1)
            for index, value in enumerate((2.0, 4.0)):
                base = profiles[index]
                profile = replace(base, examples=(4, 1)[index])
                job = buffer.job(profile, 0)
                old = job.initial["layer"]
                trained_b = old.b.copy()
                trained_b[0, 0] = value
                buffer.offer(Reply(job, {"layer": Factors(old.a, trained_b)}), 0)
            measurement = CommitMeasurement()
            buffer.commit(0, force=True, measurement=measurement)
            record = measurement.record({0: 0.0, 1: 0.0, 2: 0.0})
            np.testing.assert_allclose(list(measurement.leave_one_out.values()), expected, atol=1e-6)
            self.assertEqual(record["cumulative_influence"][2], 0.0)
            self.assertAlmostEqual(record["influence_gini"], gini([*expected, 0]), places=6)

    def test_singleton_omission_uses_precommit_model(self):
        b = np.zeros((16, 16), dtype=np.float32)
        initial = {"layer": Factors(np.eye(16, dtype=np.float32), b)}
        buffer = UpdateBuffer(RunConfig(clip_norm=0), initial, 0)
        profile = device_profiles()[0]
        job = buffer.job(profile, 0)
        trained_b = b.copy()
        trained_b[0, 0] = 2.0
        buffer.offer(Reply(job, {"layer": Factors(initial["layer"].a, trained_b)}), 0)
        measurement = CommitMeasurement()
        buffer.commit(0, measurement=measurement)
        self.assertAlmostEqual(measurement.leave_one_out[0], 2.0)
        self.assertEqual(gini([0.0] * 5), 0.0)

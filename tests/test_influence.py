import unittest
from dataclasses import replace

import numpy as np

from fedlora.adapters import Factors
from fedlora.influence import CommitMeasurement, adapter_distance, gini
from fedlora.profiles import device_profiles
from fedlora.simulation import Reply, RunConfig, UpdateBuffer


class InfluenceTests(unittest.TestCase):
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

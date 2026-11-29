import unittest

import numpy as np

from fedlora import fixture
from fedlora.adapters import Factors, project, refactor, stack
from fedlora.profiles import device_profiles, lost_uploads
from fedlora.simulation import Job, Reply, RunConfig, TrainingResult, apply_updates, simulate


class SimulationTests(unittest.TestCase):
    def test_stack_and_compact_svd_match_dense(self):
        rng = np.random.default_rng(52)
        factors = [
            Factors(rng.normal(size=(rank, 17)).astype("f"), rng.normal(size=(19, rank)).astype("f"))
            for rank in (2, 4, 8)
        ]
        weights = (0.2, -0.3, 0.5)
        stacked = stack(list(zip(weights, factors)))
        expected = sum(weight * (term.b @ term.a) for weight, term in zip(weights, factors))
        np.testing.assert_allclose(stacked.b @ stacked.a, expected, atol=1e-6)
        compact = refactor(stacked, 5, compact=True)
        dense = refactor(stacked, 5, compact=False)
        np.testing.assert_allclose(compact.b @ compact.a, dense.b @ dense.a, atol=1e-6)

    def test_old_client_with_no_training_cannot_erase_newer_global_weights(self):
        current = fixture.initial_adapter(4, 16)
        term = current["projection"]
        current["projection"] = Factors(term.a, term.a.T.copy())
        profile = device_profiles()[-1]
        old = project(fixture.initial_adapter(9, 16), profile.rank)
        reply = Reply(Job(profile, tick=0, version=0, initial=old), old)
        result = apply_updates(current, 2, [reply], RunConfig())["projection"]
        np.testing.assert_allclose(result.b @ result.a, term.a.T @ term.a, atol=1e-6)

    def test_clipping_and_discount_bound_a_single_stale_update(self):
        current = fixture.initial_adapter(4, 16)
        profile = device_profiles()[0]
        term = current["projection"]
        trained = {"projection": Factors(term.a, term.a.T.copy() * 100)}
        reply = Reply(Job(profile, tick=0, version=0, initial=current), trained)
        config = RunConfig(clip_norm=0.5, staleness_power=1.0)
        result = apply_updates(current, 1, [reply], config)["projection"]
        self.assertAlmostEqual(float(np.linalg.norm(result.b @ result.a)), 0.25, places=6)

    def test_outage_traces_are_reproducible_at_matched_rates(self):
        profiles = device_profiles()
        for pattern in ("random", "bursty", "correlated"):
            with self.subTest(pattern=pattern):
                expected = lost_uploads(profiles, 20, pattern, 0.3, 11)
                self.assertEqual(len(expected), 30)
                self.assertEqual(expected, lost_uploads(profiles, 20, pattern, 0.3, 11))

    def test_stale_arrivals_and_fully_dropped_trace(self):
        def run(rate):
            config = RunConfig(outages="random", dropout_rate=rate)
            return list(simulate(
                config,
                fixture.initial_adapter(config.seed, config.global_rank),
                lambda jobs: {
                    job.profile.client_id: TrainingResult(fixture.train(job, config.seed))
                    for job in jobs
                },
                lambda state: fixture.evaluate(state, config.seed),
            ))

        rows = run(0.0)
        self.assertTrue(any(age > 0 for row in rows[1:] for age in row["accepted_ages"].values()))
        self.assertLess(rows[-1]["fixture_mse"], rows[0]["fixture_mse"])
        self.assertTrue(all(row["version"] == 0 for row in run(1.0)))


if __name__ == "__main__":
    unittest.main()

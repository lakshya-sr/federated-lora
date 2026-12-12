import unittest

import numpy as np

from fedlora import fixture
from fedlora.adapters import Factors, payload_bytes, project
from fedlora.aggregation.flora import stack_flora
from fedlora.profiles import device_profiles
from fedlora.simulation import Reply, RunConfig, UpdateBuffer, apply_updates


class RoundBaselineTests(unittest.TestCase):
    def test_padded_factor_mean_preserves_slots_for_wider_clients(self):
        config = RunConfig(method="fedit-padded")
        original = fixture.initial_adapter(17, 16)
        buffer = UpdateBuffer(config, original, 1)
        wide, narrow = (device_profiles()[index] for index in (0, 4))
        replies = []
        for profile, value in ((wide, 1), (narrow, 3)):
            job = buffer.job(profile, 0)
            initial = job.initial["projection"]
            np.testing.assert_array_equal(initial.a, original["projection"].a[:profile.rank])
            replies.append(Reply(job, {"projection": Factors(
                np.full_like(initial.a, value), np.full_like(initial.b, value),
            )}))
        layer = apply_updates(original, 0, replies, config)["projection"]
        np.testing.assert_allclose(layer.a[:2], (50 + 9) / 53)
        np.testing.assert_allclose(layer.b[:, :2], (50 + 9) / 53)
        np.testing.assert_allclose(layer.a[2:], 50 / 53)
        np.testing.assert_allclose(layer.b[:, 2:], 50 / 53)

    def test_ffa_keeps_shared_a_and_averages_b_in_exact_update_space(self):
        original = fixture.initial_adapter(17, 8)
        config = RunConfig(method="ffa-lora", global_rank=8)
        buffer = UpdateBuffer(config, original, 1)
        profiles = device_profiles(fixed_rank=8)[:2]
        jobs = [buffer.job(profile, 0) for profile in profiles]
        replies = [Reply(job, fixture.train(job, 17)) for job in jobs]
        result = apply_updates(original, 0, replies, config)["projection"]
        np.testing.assert_array_equal(result.a, original["projection"].a)
        expected = (
            2 * (replies[0].trained["projection"].b @ result.a)
            + (replies[1].trained["projection"].b @ result.a)
        ) / 3
        np.testing.assert_allclose(result.b @ result.a, expected, atol=1e-7)
        job = jobs[0]
        self.assertEqual(job.download_bytes(), payload_bytes(job.initial) // 2)
        with self.assertRaisesRegex(ValueError, "changed a frozen A"):
            job.validate(fixture.initial_adapter(19, 8))

    def test_flora_refreshes_local_factors_and_accumulates_the_exact_stack(self):
        initial = fixture.initial_adapter(17, 16)
        buffer = UpdateBuffer(RunConfig(method="flora"), initial, 1)
        profiles = device_profiles()
        jobs = [buffer.job(profile, 0) for profile in profiles]
        replies = [(job, fixture.train(job, 17)) for job in jobs]
        for job, adapter in replies:
            buffer.offer(Reply(job, adapter), 0)
        buffer.commit(0)
        later_job = buffer.job(profiles[0], 1)
        self.assertIs(later_job.backbone_delta, buffer.current)
        self.assertFalse(np.any(later_job.initial["projection"].b))
        self.assertFalse(np.array_equal(later_job.initial["projection"].a, jobs[0].initial["projection"].a))
        self.assertEqual(jobs[0].download_bytes(), 0)

        parts = []
        for job, adapter in replies:
            parts.append((job.profile.examples / 100, adapter))
        weighted = sum(weight * (p["projection"].b @ p["projection"].a) for weight, p in parts)
        layer = buffer.current["projection"]
        np.testing.assert_allclose(layer.b @ layer.a, weighted, atol=1e-7)
        accumulated = stack_flora(buffer.current, parts)["projection"]
        self.assertLessEqual(accumulated.rank, fixture.WIDTH)
        np.testing.assert_allclose(accumulated.b @ accumulated.a, 2 * weighted, atol=1e-7)

    def test_flexlora_reconstructs_absolute_client_updates_then_truncates(self):
        config = RunConfig(method="flexlora")
        buffer = UpdateBuffer(config, fixture.initial_adapter(17, 16), 1)
        profiles = device_profiles()
        rng = np.random.default_rng(17)
        replies = []
        for profile in (profiles[0], profiles[-1]):
            job = buffer.job(profile, 0)
            initial = job.initial["projection"]
            a = rng.normal(size=initial.a.shape).astype(np.float32)
            b = rng.normal(size=initial.b.shape).astype(np.float32)
            replies.append(Reply(job, {"projection": Factors(a, b)}))
        current = buffer.current["projection"]
        current.b[:] = 10
        result = apply_updates(buffer.current, 1, replies, config)
        target = sum(
            (reply.job.profile.examples / 53) * (reply.trained["projection"].b @ reply.trained["projection"].a)
            for reply in replies
        )
        u, singular, vt = np.linalg.svd(target, full_matrices=False)
        for rank in (2, 16):
            layer = project(result, rank)["projection"]
            np.testing.assert_allclose(layer.b @ layer.a, (u[:, :rank] * singular[:rank]) @ vt[:rank], atol=1e-5)

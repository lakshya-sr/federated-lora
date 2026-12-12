import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from fedlora import fixture
from fedlora.influence import BackgroundDiagnostics
from fedlora.profiles import device_profiles
from fedlora.simulation import DemoRunConfig, Job, RunConfig


@unittest.skipUnless(find_spec("flwr"), "requires Flower")
class LiveTransportTests(unittest.TestCase):
    def _run(self, *, ticks=1, max_age=2, save_final=None, diagnostics=None):
        from flwr.app import ConfigRecord, RecordDict
        from flwr.supercore.task_identity import TaskIdentity

        from fedlora.flower_live import LiveSettings, run_live
        from fedlora.flower_records import decode_adapter, encode_adapter

        initial = fixture.initial_adapter(17, 16)
        now = 0.0
        profiles = {100 + profile.client_id: profile for profile in device_profiles()}

        class FakeGrid:
            def __init__(self):
                self.waiting = {}

            def push_messages(self, messages):
                ids = []
                for request in messages:
                    node = request.metadata.dst_node_id
                    profile = profiles[node]
                    config = request.content.config_records["job"]
                    job = Job(
                        profile, config["tick"], config["version"],
                        decode_adapter(request.content.array_records["adapter"]),
                    )
                    message_id = f"{node}:{job.tick}"
                    ids.append(message_id)
                    if profile.client_id == 3:
                        continue
                    reply = SimpleNamespace(
                        metadata=SimpleNamespace(src_node_id=node, reply_to_message_id=message_id),
                        has_content=lambda: True,
                        content=RecordDict({
                            "adapter": encode_adapter(fixture.train(job, 17)),
                            "job": ConfigRecord({
                                "tick": job.tick, "version": job.version,
                                "input-tokens": 100, "supervised-tokens": 50,
                            }),
                        }),
                    )
                    delay = 0.75 if profile.client_id == 4 else 0.1
                    self.waiting[message_id] = now + delay, reply
                return ids

            def pull_messages(self, message_ids):
                for message_id in message_ids:
                    entry = self.waiting.get(message_id)
                    if entry is None or entry[0] > now:
                        continue
                    del self.waiting[message_id]
                    yield entry[1]
                    yield entry[1]  # Duplicate delivery must remain idempotent.

        def pause(seconds):
            nonlocal now
            now += seconds

        config_type = DemoRunConfig if diagnostics is not None else RunConfig
        config = config_type(ticks=ticks, max_age=max_age)
        with patch.multiple(TaskIdentity, _run_id=1, _task_id=2, _node_id=3):
            return list(run_live(
                FakeGrid(), config, LiveSettings(reply_timeout=1.3, buffer_wait=0.2), profiles,
                initial, lambda adapter: fixture.evaluate(adapter, 17),
                clock=lambda: now, pause=pause, save_final=save_final,
                diagnostics=diagnostics,
            ))

    def test_late_reply_is_discounted_and_missing_client_times_out(self):
        rows = self._run()
        commits = [row for row in rows if row["event"] == "commit"]
        self.assertEqual(commits[0]["accepted_ages"], {0: 0, 1: 0, 2: 0})
        self.assertEqual(commits[1]["accepted_ages"], {4: 1})
        self.assertEqual(commits[1]["update_policy"][4]["staleness_factor"], 0.5)
        self.assertEqual(rows[-1]["outcomes"], {"buffered": 4, "timed-out": 1})

    def test_fast_client_starts_new_work_with_slow_client_still_in_flight(self):
        rows = self._run(ticks=2, max_age=0)
        fast_dispatch = next(
            index for index, row in enumerate(rows)
            if row["event"] == "dispatch" and row["client"] == 0 and row["attempt"] == 1
        )
        slow_response = next(
            index for index, row in enumerate(rows)
            if row["event"] == "result" and row["client"] == 4 and row["attempt"] == 0
        )
        self.assertLess(fast_dispatch, slow_response)
        self.assertEqual(rows[fast_dispatch]["dispatch_version"], 1)
        self.assertEqual(rows[slow_response]["status"], "expired")
        self.assertEqual(rows[slow_response]["dispatch_version"], 0)
        self.assertEqual(rows[-1]["attempted"], 10)
        self.assertEqual(rows[-1]["outcomes"]["timed-out"], 2)

    def test_live_checkpoint_matches_final_evaluation(self):
        checkpoints = []
        rows = self._run(save_final=lambda version, adapter: checkpoints.append((version, adapter)))
        self.assertEqual(len(checkpoints), 1)
        version, adapter = checkpoints[0]
        self.assertEqual(version, rows[-1]["version"])
        self.assertEqual(fixture.evaluate(adapter, 17)["fixture_mse"], rows[-1]["fixture_mse"])

    def test_demo_reports_deferred_version_zero_validation(self):
        events = []
        with BackgroundDiagnostics(events.append, range(5)) as diagnostics:
            rows = self._run(diagnostics=diagnostics)
        self.assertTrue(rows[0]["validation_pending"])
        self.assertEqual(events, [{
            "event": "validation", "version": 0,
            **fixture.evaluate(fixture.initial_adapter(17, 16), 17),
        }])
        self.assertAlmostEqual(rows[-1]["fixture_mse"], self._run()[-1]["fixture_mse"])

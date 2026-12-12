import json
import tempfile
import tomllib
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from socket import create_connection
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

import numpy as np

from fedlora import fixture
from fedlora.dashboard import RunManager, handler_for, validate_settings, write_run_config
from fedlora.profiles import device_profiles
from fedlora.simulation import Job, RunConfig, TrainingResult, simulate
from fedlora.telemetry import file_sink


class DashboardTests(unittest.TestCase):
    def test_classifier_stop_closes_tcp_and_all_dropped_run_stays_on_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Path(__file__).resolve().parents[1] / "scripts"
            manager = RunManager(app, Path(directory), "unused", "unused")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                service = Thread(target=server.serve_forever)
                service.start()
                address = f"http://127.0.0.1:{server.server_port}"

                def api(route, payload=None):
                    data = json.dumps(payload).encode() if payload is not None else None
                    request = Request(
                        f"{address}/api/classification/{route}", data=data,
                        headers={"Content-Type": "application/json"},
                    )
                    with urlopen(request, timeout=5) as response:
                        return json.load(response)

                def wait_for(condition):
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        snapshot = api("run")
                        if condition(snapshot):
                            return snapshot
                        self.assertNotEqual(snapshot["run"]["status"], "failed", snapshot["logs"])
                        sleep(0.05)
                    self.fail(f"Dashboard run did not reach the expected state: {snapshot['run']}")

                try:
                    api("run", {"rounds": 20})
                    active = wait_for(lambda value: any(event["event"] == "client-start" for event in value["events"]))
                    port = next(event["port"] for event in active["events"] if event["event"] == "listening")
                    api("stop", {})
                    stopped = wait_for(lambda value: value["run"]["status"] == "stopped")
                    self.assertIsNone(stopped["active"])
                    with self.assertRaises(OSError), create_connection(("127.0.0.1", port), timeout=1):
                        pass

                    api("run", {"rounds": 1, "dropout": 1})
                    finished = wait_for(lambda value: value["run"]["status"] == "completed")
                    self.assertNotEqual(finished["run"]["id"], active["run"]["id"])
                    self.assertFalse(finished["run"]["checkpoint"])
                    self.assertEqual(sum(
                        event["event"] == "result" and event.get("status") == "dropped"
                        for event in finished["events"]
                    ), 3)
                    results = api("export")
                    self.assertEqual(results["version"], 0)
                    self.assertEqual(results["pretrained"], results["federated"])
                    self.assertFalse(results["adapter_saved"])
                    prediction = api("predict", {"text": "The exchange dropped our connection."})
                    self.assertEqual(len(prediction["base"]), 4)
                    self.assertIsNone(prediction["shared"])
                finally:
                    manager.close()
                    server.shutdown()
                    service.join()

    def test_settings_transfer_profile_overrides_to_flower(self):
        root = Path.cwd()
        settings = validate_settings({"model": "fixture", "method": "fedit", "device-steps": [3, 2, 5, 1, 2]}, root)
        self.assertEqual(settings["device-ranks"], [8] * 5)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            target = folder / "run.toml"
            stream = folder / "telemetry events.jsonl"
            write_run_config(target, settings, stream)
            with target.open("rb") as source:
                overrides = tomllib.load(source)
            self.assertEqual(overrides["device-ranks"], "8,8,8,8,8")
            self.assertEqual(overrides["device-steps"], "3,2,5,1,2")
            self.assertEqual(overrides["telemetry-path"], str(stream))
            self.assertNotIn("workers", overrides)
            self.assertNotIn("tinystories-demo", overrides)

        with self.assertRaisesRegex(ValueError, "Live arrivals require"):
            validate_settings({"transport-mode": "live", "method": "fedit"}, root)
        with self.assertRaisesRegex(ValueError, "Seeded outages"):
            validate_settings({"transport-mode": "live", "outages": "bursty"}, root)

    def test_dashboard_defaults_to_full_tinystories_with_a_prepared_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "prepared Dolly split"):
                validate_settings({}, root)
            split = root / "outputs" / "dolly-seed17"
            split.mkdir(parents=True)
            for name in ("dataset.jsonl", "splits.json"):
                (split / name).touch()
            settings = validate_settings({}, root)
            self.assertEqual(settings["model"], "tinystories")
            self.assertEqual(settings["dataset-dir"], str(split))
            self.assertEqual(settings["max-length"], 128)
            config = root / "run.toml"
            write_run_config(config, settings, root / "events.jsonl")
            self.assertTrue(tomllib.loads(config.read_text())["tinystories-demo"])

    def test_worker_progress_is_reported_without_changing_the_adapter(self):
        profile = device_profiles()[0]
        initial = fixture.initial_adapter(17, profile.rank)
        job = Job(profile, 0, 0, initial)
        steps = []
        recorded = fixture.train(job, 17, steps.append)
        reference = fixture.train(job, 17)
        self.assertEqual(steps, list(range(1, profile.steps + 1)))
        np.testing.assert_array_equal(recorded["projection"].a, reference["projection"].a)
        np.testing.assert_array_equal(recorded["projection"].b, reference["projection"].b)

    def test_merge_telemetry_identifies_the_attempt_that_created_each_update(self):
        config = RunConfig(ticks=2, outages="none")
        initial = fixture.initial_adapter(17, config.global_rank)

        def train(jobs):
            return {job.profile.client_id: TrainingResult(fixture.train(job, 17)) for job in jobs}

        def evaluate(adapter):
            return fixture.evaluate(adapter, 17)

        reference = list(simulate(config, initial, train, evaluate))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "events.jsonl"
            target.touch()
            recorded = list(simulate(config, initial, train, evaluate, emit=file_sink(str(target))))
            events = [json.loads(line) for line in target.read_text().splitlines()]
        self.assertEqual(recorded, reference)
        commits = [event for event in events if event["event"] == "aggregate-start"]
        self.assertEqual(commits[0]["accepted_attempts"], {"0": 0, "1": 0, "2": 0, "3": 0})
        self.assertEqual(commits[1]["accepted_attempts"]["4"], 0)
        self.assertEqual(commits[1]["accepted_ages"]["4"], 1)

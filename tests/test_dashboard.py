import json
import tempfile
import tomllib
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from fedlora import fixture
from fedlora.dashboard import RunManager, handler_for, validate_settings, write_run_config
from fedlora.profiles import device_profiles
from fedlora.simulation import Job, RunConfig, TrainingResult, simulate
from fedlora.telemetry import file_sink


class DashboardTests(unittest.TestCase):
    def test_failed_thread_start_allows_a_new_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = RunManager(root / "scripts", root / "runs", "unused", "unused")
            self.addCleanup(manager.close)

            def execute(run):
                manager.finish(run, None)

            with patch("fedlora.dashboard.Thread.start", side_effect=RuntimeError("thread unavailable")):
                with self.assertRaisesRegex(RuntimeError, "thread unavailable"):
                    manager.start_workload("flower", {"model": "fixture"}, execute)
            self.assertIsNone(manager.last_run("flower"))
            manager.start_workload("flower", {"model": "fixture"}, execute)
            manager.thread.join(timeout=2)
            self.assertEqual(manager.snapshot()["run"]["status"], "completed")

    def test_massive_assets_and_api_are_mounted_without_the_incident_demo(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Path(__file__).resolve().parents[1] / "scripts"
            manager = RunManager(app, Path(directory), "unused", "unused")
            with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(manager)) as server:
                service = Thread(target=server.serve_forever)
                service.start()
                address = f"http://127.0.0.1:{server.server_port}"
                try:
                    with urlopen(address + "/", timeout=5) as response:
                        page = response.read()
                    self.assertIn(b'href="#massive"', page)
                    self.assertIn(b'src="/massive.js"', page)
                    self.assertIn(b'>TinyStories LLaMA</a>', page)
                    self.assertIn(b'>Massive</a>', page)
                    self.assertNotIn(b'MASSIVE intents', page)
                    self.assertIn(b'src="/charts.js"', page)
                    self.assertIn(b'id="quick-method"', page)
                    self.assertIn(b'id="quick-model"', page)
                    for chart in (b'quality-chart', b'training-progress-chart', b'class-quality-chart', b'class-progress-chart'):
                        self.assertIn(b'id="' + chart + b'"', page)
                    with urlopen(address + "/charts.js", timeout=5) as response:
                        self.assertEqual(response.headers.get_content_type(), "text/javascript")
                        self.assertIn(b"class TrainingChart", response.read())
                    self.assertNotIn(b'Incident routing', page)
                    with urlopen(address + "/massive.js", timeout=5) as response:
                        self.assertIn(b"/api/massive/options", response.read())
                    with urlopen(address + "/massive.css", timeout=5) as response:
                        self.assertIn(b"#massive", response.read())
                    with urlopen(address + "/api/massive/options", timeout=5) as response:
                        self.assertEqual(json.load(response)["defaults"]["clients"], 3)
                    with urlopen(address + "/api/options", timeout=5) as response:
                        options = json.load(response)
                        self.assertIn("stories-llama", options["models"])
                        self.assertIn("tinystories-2k", options["models"])
                        self.assertIn("flexlora", options["methods"])
                    with urlopen(address + "/api/massive/run", timeout=5) as response:
                        self.assertIsNone(json.load(response)["run"])
                    with self.assertRaises(HTTPError) as error:
                        urlopen(address + "/api/classification/options", timeout=5)
                    self.assertEqual(error.exception.code, 404)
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

    def test_dashboard_defaults_to_tinystories_llama_with_prepared_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "prepared Dolly split"):
                validate_settings({}, root)
            split = root / "outputs" / "dolly-seed17"
            split.mkdir(parents=True)
            for name in ("dataset.jsonl", "splits.json"):
                (split / name).touch()
            source, bundle = (root / "outputs" / "llama" / name for name in ("hf", "bundle"))
            source.mkdir(parents=True)
            bundle.mkdir()
            (source / "model.safetensors").touch()
            for name in ("base.json", "base_weights.npz", "config.json", "tokenizer.json"):
                (bundle / name).touch()
            settings = validate_settings({}, root)
            self.assertEqual(settings["model"], "stories-llama")
            self.assertEqual(settings["dataset-dir"], str(split))
            self.assertEqual(settings["max-length"], 128)
            self.assertEqual(settings["llama-source"], str(source))
            self.assertEqual(settings["llama-bundle"], str(bundle))
            config = root / "run.toml"
            write_run_config(config, settings, root / "events.jsonl")
            values = tomllib.loads(config.read_text())
            self.assertNotIn("tinystories-demo", values)
            self.assertEqual(values["llama-adapters"], str(root / "adapters"))

    def test_dashboard_sends_selected_tinystories_profile_and_method_to_flower(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "outputs" / "dolly-seed17"
            split.mkdir(parents=True)
            for name in ("dataset.jsonl", "splits.json"):
                (split / name).touch()
            source, bundle = (root / "outputs" / "llama" / name for name in ("hf", "bundle"))
            source.mkdir(parents=True)
            bundle.mkdir()
            (source / "model.safetensors").touch()
            for name in ("base.json", "base_weights.npz", "config.json", "tokenizer.json"):
                (bundle / name).touch()
            config = root / "run.toml"
            for model, method in (("tinystories-2k", "flexlora"), ("stories-llama", "fedit")):
                settings = validate_settings({"model": model, "method": method}, root)
                write_run_config(config, settings, root / "events.jsonl")
                values = tomllib.loads(config.read_text())
                self.assertEqual(values["model"], model)
                self.assertEqual(values["method"], method)
                self.assertEqual(values["dataset-dir"], str(split))
                self.assertNotIn("tinystories-demo", values)
                if model == "stories-llama":
                    self.assertEqual(values["llama-source"], str(source))
                    self.assertEqual(values["llama-bundle"], str(bundle))
                    self.assertEqual(values["llama-adapters"], str(root / "adapters"))
                else:
                    self.assertEqual(values["llama-source"], "")
                    self.assertNotIn("llama-adapters", values)
            with self.assertRaisesRegex(ValueError, "requires FP32"):
                validate_settings({"model": "stories-llama", "precision-profile": "fp16"}, root)
            with self.assertRaisesRegex(ValueError, "maximum sequence length of 256"):
                validate_settings({"model": "stories-llama", "max-length": 512}, root)
            (bundle / "tokenizer.json").unlink()
            with self.assertRaisesRegex(ValueError, "bundle directory is missing tokenizer.json"):
                validate_settings({"model": "stories-llama", "llama-source": str(source), "llama-bundle": str(bundle)}, root)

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

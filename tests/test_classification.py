import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fedlora.classification.data import DEVICES, holdout, source_data, training_data
from fedlora.classification.model import PARAMETERS
from fedlora.classification.runtime import ADAPTER, compare_predictions
from fedlora.dashboard import classification_settings


class ClassificationDemoTests(unittest.TestCase):
    def test_each_desk_has_different_labels_and_disjoint_evaluation_reports(self):
        self.assertEqual(len({device.labels for device in DEVICES}), len(DEVICES))
        for device in DEVICES:
            train = training_data(device, 17)
            validation = holdout(device)
            self.assertEqual(len(set(train)), device.examples)
            self.assertEqual({label for _, label in train}, set(device.labels))
            self.assertTrue(set(validation).isdisjoint(train + source_data()))
            self.assertEqual(sum(label not in device.labels for _, label in validation), 72)
        self.assertLess(PARAMETERS, 5_000_000)

    def test_tcp_demo_evaluates_before_training_and_compares_isolated_controls(self):
        with tempfile.TemporaryDirectory() as path:
            directory = Path(path) / "run"
            result = subprocess.run(
                [sys.executable, "-m", "fedlora.demos.classification", "--output", str(directory), "--rounds", "2"],
                env=os.environ | {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
                capture_output=True, text=True, timeout=40,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
            kinds = [event["event"] for event in events]
            self.assertLess(kinds.index("initial"), kinds.index("dispatch"))
            self.assertLess(kinds.index("client-upload"), kinds.index("commit"))
            self.assertLess(kinds.index("final"), kinds.index("local-only"))
            summary = json.loads((directory / "results.json").read_text())
            self.assertGreater(summary["version"], 0)
            self.assertEqual(summary["pretrained"]["overall"]["count"], 432)
            self.assertEqual(summary["federated"]["overall"]["count"], 432)
            self.assertEqual(set(summary["local_only"]), {device.id for device in DEVICES})
            self.assertTrue((directory / ADAPTER).is_file())
            models = compare_predictions(directory, "The clearing ledger has a position break.")
            for values in models.values():
                self.assertEqual(len(values), 4)
                self.assertAlmostEqual(sum(value["probability"] for value in values), 1.0, places=6)

    def test_settings_reject_invalid_web_requests(self):
        self.assertEqual(classification_settings({})["method"], "compact")
        for request in ([], {"rounds": 0}, {"seed": -1}, {"method": "invalid"}, {"dropout": True}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                classification_settings(request)

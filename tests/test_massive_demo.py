import unittest

from fedlora.demos.massive.data import partition
from fedlora.demos.massive.runtime import validate


class MassiveDemoTests(unittest.TestCase):
    def test_calibration_devices_and_official_holdouts_are_disjoint(self):
        rows = [
            {"partition": split, "domain": domain, "scenario": domain,
             "intent": f"{domain}_intent", "utt": f"{split}-{domain}-{index}"}
            for domain in ("alarm", "calendar", "weather", "music", "cooking")
            for split, count in (("train", 10), ("dev", 2), ("test", 3))
            for index in range(count)
        ]
        for clients in (3, 4, 5):
            with self.subTest(clients=clients):
                args = (rows, clients, 17)
                manifest, calibration, shards, holdouts = partition(*args)
                self.assertEqual(partition(*args), (manifest, calibration, shards, holdouts))
                self.assertEqual(len(manifest["devices"]), clients)
                self.assertEqual(len(calibration), 10)
                domains = [domain for device in manifest["devices"] for domain in device["domains"]]
                self.assertEqual(len(domains), len(set(domains)))
                self.assertEqual(len(domains), 5)
                train_texts = [row["text"] for row in calibration + sum(shards.values(), [])]
                self.assertCountEqual(train_texts, [row["utt"] for row in rows if row["partition"] == "train"])
                for split in ("dev", "test"):
                    self.assertCountEqual(
                        [row["text"] for row in holdouts[split]], [row["utt"] for row in rows if row["partition"] == split],
                    )

    def test_dashboard_settings_bounds(self):
        self.assertEqual(validate({})["clients"], 3)
        self.assertEqual(validate({"clients": 5, "dropout": 0.3})["dropout"], 0.3)
        for request in ([], {"clients": 0}, {"clients": 6}, {"dropout": True}, {"method": "invalid"}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                validate(request)

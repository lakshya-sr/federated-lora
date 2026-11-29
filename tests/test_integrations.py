import unittest
from importlib.util import find_spec

import numpy as np

from fedlora import fixture
from fedlora.adapters import check_adapter, project
from fedlora.profiles import device_profiles
from fedlora.simulation import Job


class OptionalIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("flwr"), "requires Flower")
    def test_flower_record_roundtrip(self):
        from fedlora.client_app import app as client_app
        from fedlora.flower_records import decode_adapter, encode_adapter
        from fedlora.server_app import app as server_app

        original = fixture.initial_adapter(0, 4)
        result = decode_adapter(encode_adapter(original))
        self.assertIsNotNone(client_app)
        self.assertIsNotNone(server_app)
        check_adapter(result, original)
        np.testing.assert_array_equal(result["projection"].a, original["projection"].a)
        np.testing.assert_array_equal(result["projection"].b, original["projection"].b)

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers", "peft")),
        "requires the training extra",
    )
    def test_tiny_gpt_neo_client_updates_adapter(self):
        from fedlora.backends import get_backend

        backend = get_backend("gpt-neo", 17)
        profile = device_profiles()[-1]
        initial = project(backend.initial_adapter(16), profile.rank)
        trained = backend.train(Job(profile, tick=0, version=0, initial=initial))
        check_adapter(trained, initial)
        self.assertTrue(any(np.count_nonzero(layer.b) for layer in trained.values()))
        self.assertTrue(np.isfinite(backend.evaluate(trained)["synthetic_loss"]))

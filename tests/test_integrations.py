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
        check_adapter(trained.adapter, initial)
        self.assertTrue(any(np.count_nonzero(layer.b) for layer in trained.adapter.values()))
        self.assertTrue(np.isfinite(backend.evaluate(trained.adapter)["synthetic_loss"]))
        self.assertGreater(trained.supervised_tokens, 0)

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers")),
        "requires PyTorch and Transformers",
    )
    def test_dolly_batches_mask_prompt_and_padding(self):
        from fedlora.dolly import DollyData, Example
        from fedlora.dolly_batches import DollyBatches

        class ByteTokenizer:
            eos_token_id = 2

            def encode(self, text, **options):
                return list(text.encode("ascii"))

        rows = (
            Example("Ask", "", "yes", "qa"),
            Example("Ask something longer", "Context", "z" * 100, "qa"),
        )
        data = DollyData(rows, (), (), "fixture")
        batch = DollyBatches(data, ByteTokenizer(), 64).batch((0, 1))
        labels = batch["labels"]
        self.assertEqual(labels[0][labels[0] != -100].tolist(), [121, 101, 115, 2])
        self.assertEqual(labels[1][labels[1] != -100].unique().tolist(), [122])
        self.assertTrue((labels[batch["attention_mask"] == 0] == -100).all())
        self.assertEqual(batch["input_ids"].shape, (2, 64))

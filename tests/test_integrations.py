import unittest
from importlib.util import find_spec

import numpy as np

from fedlora import fixture
from fedlora.adapters import check_adapter, project
from fedlora.profiles import device_profiles
from fedlora.simulation import Job


class OptionalIntegrationTests(unittest.TestCase):

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers", "peft")),
        "requires the training extra",
    )
    def test_tinystories_supervised_projection_matches_reference_loss_and_gradients(self):
        import torch

        from fedlora.demos.tinystories import TinyStoriesDemo
        from fedlora.language_model import LanguageModel
        from fedlora.peft_weights import load_adapter

        reference = LanguageModel("gpt-neo", 17)
        initial = reference.initial_adapter(2)
        for factors in initial.values():
            factors.b.fill(0.01)
        original, optimized = reference._build(2), reference._build(2)
        for model in (original, optimized):
            load_adapter(model, initial)
        batch = {
            "input_ids": torch.tensor([[4, 5, 6, 7, 0], [8, 9, 10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
            "labels": torch.tensor([[-100, -100, 6, 7, -100], [-100, -100, -100, 11, 12]]),
        }
        dense_loss = reference._batch_loss(original, batch)
        selected_loss = TinyStoriesDemo("tinystories", 17)._batch_loss(optimized, batch)
        torch.testing.assert_close(dense_loss, selected_loss, atol=1e-6, rtol=1e-6)
        dense_loss.backward()
        selected_loss.backward()
        for left, right in zip(original.parameters(), optimized.parameters(), strict=True):
            if left.requires_grad:
                torch.testing.assert_close(left.grad, right.grad, atol=1e-6, rtol=1e-5)

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers", "peft")),
        "requires the training extra",
    )
    def test_tinystories_worker_reloads_dispatched_weights_and_resets_backbone_methods(self):
        from dataclasses import replace

        from fedlora.demos.tinystories import TinyStoriesDemo
        from fedlora.language_model import LanguageModel
        from fedlora.peft_weights import read_adapter

        demo = TinyStoriesDemo("gpt-neo", 17)
        profile = device_profiles()[-1]
        initial = demo.initial_adapter(profile.rank)
        updated = demo.initial_adapter(profile.rank)
        for factors in updated.values():
            factors.b.fill(0.01)
        job = Job(profile, 0, 0, initial)
        worker = demo._client_model(job)
        self.assertIs(worker, demo._client_model(replace(job, initial=updated, version=1)))
        self.assertTrue(all(np.allclose(pair.b, 0.01) for pair in read_adapter(worker).values()))
        self.assertIs(worker, demo._client_model(job))
        self.assertTrue(all(not pair.b.any() for pair in read_adapter(worker).values()))

        fixed = demo._client_model(replace(job, method="ffa-lora"))
        self.assertIsNot(fixed, worker)
        self.assertTrue(all(not p.requires_grad for name, p in fixed.named_parameters() if ".lora_A." in name))
        flora = replace(job, method="flora", backbone_delta=updated)
        plain = LanguageModel("gpt-neo", 17)._client_model(flora)
        for _ in range(2):
            candidate = demo._client_model(flora)
            for left, right in zip(candidate.parameters(), plain.parameters(), strict=True):
                np.testing.assert_array_equal(left.detach().numpy(), right.detach().numpy())
    @unittest.skipUnless(find_spec("flwr"), "requires Flower")
    def test_flower_record_roundtrip(self):
        from fedlora.distributed.flower_client import app as client_app
        from fedlora.flower_records import decode_adapter, encode_adapter
        from fedlora.distributed.flower_server import app as server_app

        original = fixture.initial_adapter(0, 4)
        result = decode_adapter(encode_adapter(original))
        self.assertIsNotNone(client_app)
        self.assertIsNotNone(server_app)
        check_adapter(result, original)
        np.testing.assert_array_equal(result["projection"].a, original["projection"].a)
        np.testing.assert_array_equal(result["projection"].b, original["projection"].b)

        b_only = encode_adapter(original, only_b=True)
        self.assertEqual(list(b_only), ["projection:b"])
        result = decode_adapter(b_only, shared_a=original)
        np.testing.assert_array_equal(result["projection"].a, original["projection"].a)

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
        all(find_spec(module) for module in ("torch", "transformers", "peft")),
        "requires the training extra",
    )
    def test_fp16_keeps_the_adapter_in_fp32(self):
        import torch

        from fedlora.language_model import LanguageModel

        backend = LanguageModel("gpt-neo", 17)
        profile = device_profiles(precision_profile="fp16")[-1]
        initial = backend.initial_adapter(profile.rank)
        job = Job(profile, 0, 0, initial)
        model = backend._client_model(job)
        for parameter in model.parameters():
            self.assertEqual(parameter.dtype, torch.float32 if parameter.requires_grad else torch.float16)
        result = backend.train(job)
        job.validate(result.adapter)
        self.assertTrue(any(np.count_nonzero(pair.b) for pair in result.adapter.values()))

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers", "peft", "bitsandbytes")),
        "requires the training and low-precision extras",
    )
    def test_nf4_client_trains_and_uploads_a_finite_adapter(self):
        import torch
        from bitsandbytes.nn import LinearNF4

        from fedlora.language_model import LanguageModel

        backend = LanguageModel("gpt-neo", 17)
        fp16 = device_profiles(precision_profile="fp16")[-1]
        nf4 = device_profiles(precision_profile="mixed")[-1]
        initial = backend.initial_adapter(nf4.rank)
        job = Job(nf4, 0, 0, initial, "ffa-lora")
        model = backend._client_model(job)
        layers = [layer for layer in model.modules() if isinstance(layer, LinearNF4)]
        self.assertTrue(layers)
        for layer in layers:
            self.assertEqual(layer.weight.dtype, torch.uint8)
            self.assertEqual(layer.weight.numel() * 2, layer.in_features * layer.out_features)
            self.assertIsNotNone(layer.weight.quant_state)
        self.assertIs(model.get_input_embeddings().weight, model.get_output_embeddings().weight)
        result = backend.train(job)
        job.validate(result.adapter)
        reference = backend.train(Job(fp16, 0, 0, initial, "ffa-lora"))
        self.assertLess(result.frozen_parameter_bytes, reference.frozen_parameter_bytes)
        self.assertTrue(any(np.count_nonzero(pair.b) for pair in result.adapter.values()))

    @unittest.skipUnless(
        all(find_spec(module) for module in ("torch", "transformers", "peft")),
        "requires the training extra",
    )
    def test_tiny_peft_freezes_a_and_merges_flora_backbone(self):
        import torch

        from fedlora.language_model import LanguageModel, _load_adapter, _merge_backbone_delta

        backend = LanguageModel("gpt-neo", 17)
        profile = device_profiles()[-1]
        initial = backend.initial_adapter(profile.rank)
        job = Job(profile, 0, 0, initial, "ffa-lora")
        trained = backend.train(job).adapter
        job.validate(trained)
        self.assertTrue(any(np.count_nonzero(pair.b) for pair in trained.values()))

        applied_as_adapter = backend._build(profile.rank).eval()
        applied_to_backbone = backend._build(profile.rank).eval()
        _load_adapter(applied_as_adapter, trained)
        _merge_backbone_delta(applied_to_backbone, trained)
        input_ids = torch.tensor([[3, 8, 15, 23]])
        with torch.inference_mode():
            torch.testing.assert_close(
                applied_to_backbone(input_ids=input_ids).logits,
                applied_as_adapter(input_ids=input_ids).logits,
                atol=1e-6, rtol=1e-5,
            )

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
        budgeted = list(DollyBatches(data, ByteTokenizer(), 64).budgeted_batches((0, 1), max_tokens=64, max_examples=8))
        self.assertEqual(len(budgeted), 2)
        self.assertEqual(sum(int(item["labels"][:, 1:].ne(-100).sum()) for item in budgeted), int(labels[:, 1:].ne(-100).sum()))

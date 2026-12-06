import tempfile
import unittest
from pathlib import Path

import numpy as np

from fedlora import fixture
from fedlora.inference.engine import available_models, parse_chat, repeated_trigram_tokens
from fedlora.checkpoint import CHECKPOINT_NAME, ModelConfig, read_checkpoint, save_checkpoint
from fedlora.simulation import RunConfig, TrainingResult, simulate


class ChatTests(unittest.TestCase):
    def test_checkpoint_contains_the_final_global_adapter_and_appears_in_chat(self):
        config = RunConfig(ticks=2, outages="none")
        initial = fixture.initial_adapter(config.seed, config.global_rank)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run = output / "20261205-210000-f443aa"
            run.mkdir()
            path = run / CHECKPOINT_NAME
            saved = []

            def train(jobs):
                return {job.profile.client_id: TrainingResult(fixture.train(job, config.seed)) for job in jobs}

            def evaluate(adapter):
                return fixture.evaluate(adapter, config.seed)

            def finish(version, adapter):
                model = ModelConfig("tinystories", config.seed, 64, config.method, version, dolly=True)
                save_checkpoint(path, model, adapter)
                saved.append((model, adapter))

            rows = list(simulate(config, initial, train, evaluate, save_final=finish))
            self.assertEqual(len(saved), 1)
            model, adapter = read_checkpoint(path)
            self.assertEqual(model, saved[0][0])
            self.assertEqual(model.version, rows[-1]["version"])
            self.assertEqual(evaluate(adapter), evaluate(saved[0][1]))
            for layer, factors in saved[0][1].items():
                np.testing.assert_array_equal(adapter[layer].a, factors.a)
                np.testing.assert_array_equal(adapter[layer].b, factors.b)
            entry = next(model for model in available_models(output) if model.checkpoint)
            self.assertEqual(entry.id, f"run:{run.name}")
            self.assertTrue(entry.describe()["dolly"])

            legacy = output / "20261205-210001-f443aa"
            legacy.mkdir()
            legacy_config = ModelConfig("tinystories-2k", config.seed, 64, version=1, dolly=True)
            save_checkpoint(legacy / CHECKPOINT_NAME, legacy_config, adapter)
            self.assertEqual([item.id for item in available_models(output)], ["base:tinystories", entry.id])

    def test_chat_validates_turn_order_and_generation_options(self):
        payload = {"model": "base:tinystories", "messages": [{"role": "user", "text": "Once upon a time"}]}
        parsed = parse_chat(payload)
        self.assertEqual((parsed.max_tokens, parsed.temperature), (48, 0.8))
        self.assertEqual((parsed.prompt_mode, parsed.adapter_strength), ("story", 0.25))
        tuned = parse_chat(payload | {"prompt_mode": "dolly", "adapter_strength": 0.65})
        self.assertEqual((tuned.prompt_mode, tuned.adapter_strength), ("dolly", 0.65))
        with self.assertRaisesRegex(ValueError, "Adapter strength"):
            parse_chat(payload | {"adapter_strength": 1.1})
        with self.assertRaisesRegex(ValueError, "Story continuation"):
            parse_chat(payload | {"prompt_mode": "unknown"})
        with self.assertRaisesRegex(ValueError, "end with a user"):
            parse_chat(payload | {"messages": payload["messages"] + [{"role": "assistant", "text": "The end"}]})
        with self.assertRaisesRegex(ValueError, "alternating"):
            parse_chat(payload | {"messages": [{"role": "assistant", "text": "The end"}]})
        with self.assertRaisesRegex(ValueError, "Max tokens"):
            parse_chat(payload | {"max_tokens": True})

    def test_corrupt_checkpoint_keeps_pretrained_models_in_the_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            run = output / "20261205-210000-f443aa"
            run.mkdir()
            (run / CHECKPOINT_NAME).write_bytes(b"invalid checkpoint")
            with self.assertLogs("fedlora.chat", level="WARNING") as warnings:
                ids = [model.id for model in available_models(output)]
            self.assertEqual(ids, ["base:tinystories"])
            self.assertIn(f"checkpoint skipped run={run.name}", warnings.output[0])

    def test_repeated_trigram_filter_only_blocks_known_completions(self):
        self.assertEqual(repeated_trigram_tokens([1, 2]), set())
        self.assertEqual(repeated_trigram_tokens([1, 2, 3, 1, 2, 4, 1, 2]), {3, 4})
        self.assertEqual(repeated_trigram_tokens([1, 2, 3, 4]), set())

    def test_inference_discovers_an_explicit_checkpoint_outside_the_run_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "exported-model.npz"
            save_checkpoint(path, ModelConfig("tinystories", 17, 64, version=1), fixture.initial_adapter(17, 4))
            base, trained = list(available_models(root / "runs", (path, path)))
            self.assertEqual(base.id, "base:tinystories")
            self.assertEqual(trained.checkpoint, path.resolve())
            self.assertTrue(trained.id.startswith("checkpoint:"))

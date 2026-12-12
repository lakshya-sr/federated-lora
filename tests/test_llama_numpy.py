"""Check NumPy LLaMA training and adapter publishing."""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from fedlora.adapters import Factors


@unittest.skipUnless(find_spec("gguf"), "requires gguf")
class LlamaPublisherTests(unittest.TestCase):
    def setUp(self):
        from fedlora.demos.llama.export import AdapterPublisher
        from fedlora.demos.llama.model import PREFIX

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = directory / "published"
        (directory / "base.json").write_text('{"weights_sha256": "base"}', encoding="utf-8")
        config = {
            "model_type": "llama", "hidden_act": "silu", "hidden_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 32,
            "vocab_size": 20, "max_position_embeddings": 32, "rms_norm_eps": 1e-5, "eos_token_id": 2,
        }
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        self.publisher = AdapterPublisher(directory, self.output)
        prefix = f"{PREFIX}model.layers.0.self_attn."
        self.q_name, self.v_name = f"{prefix}q_proj", f"{prefix}v_proj"
        self.a = np.arange(32, dtype=np.float32).reshape(2, 16)
        self.q_b = np.arange(32, dtype=np.float32).reshape(16, 2)
        self.v_b = np.arange(16, dtype=np.float32).reshape(8, 2)
        self.adapter = {self.q_name: Factors(self.a, self.q_b), self.v_name: Factors(self.a, self.v_b)}

    def test_publishes_fp32_qv_for_grouped_query_attention(self):
        import gguf

        with self.publisher as publisher:
            publisher.submit(1, self.adapter)
            publisher.submit(2, self.adapter)
        for version in (1, 2):
            directory = self.output / f"version-{version}"
            reader = gguf.GGUFReader(directory / "global_lora.gguf")
            fields = {name: field.contents() for name, field in reader.fields.items()}
            self.assertEqual(fields["general.architecture"], "llama")
            self.assertEqual(fields["general.type"], "adapter")
            self.assertEqual(fields["adapter.type"], "lora")
            self.assertEqual(fields["adapter.lora.alpha"], 2.0)
            q_rows = [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15]
            expected = {
                "blk.0.attn_q.weight.lora_a": self.a,
                "blk.0.attn_q.weight.lora_b": self.q_b[q_rows],
                "blk.0.attn_v.weight.lora_a": self.a,
                "blk.0.attn_v.weight.lora_b": self.v_b,
            }
            self.assertEqual({tensor.name for tensor in reader.tensors}, set(expected))
            for tensor in reader.tensors:
                self.assertEqual(tensor.tensor_type, gguf.GGMLQuantizationType.F32)
                np.testing.assert_array_equal(tensor.data, expected[tensor.name])
            with np.load(directory / "global_lora.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw[f"{self.q_name}.lora_B.weight"], self.q_b)
        self.assertEqual(json.loads((self.output / "latest.json").read_text())["version"], 2)

    def test_failed_conversion_preserves_last_complete_version(self):
        invalid = self.adapter | {self.v_name: Factors(self.a, self.q_b)}
        with self.assertRaisesRegex(ValueError, "incompatible LoRA factor shapes"):
            with self.publisher as publisher:
                publisher.submit(1, self.adapter)
                publisher.submit(2, invalid)
                publisher.submit(3, self.adapter)
        self.assertEqual({path.name for path in self.output.iterdir()}, {"version-1", "latest.json"})
        self.assertEqual(json.loads((self.output / "latest.json").read_text())["version"], 1)


@unittest.skipUnless(all(find_spec(name) for name in ("torch", "transformers", "peft")),
                     "requires the server training extras")
class LlamaParityTests(unittest.TestCase):
    def _verify(self, reference, directory, batch=None, *, steps=2, initial_b_std=0.005):
        import torch
        from peft import LoraConfig, get_peft_model

        from fedlora.demos.llama.backend import AdamW
        from fedlora.demos.llama.model import LlamaModel
        from fedlora.peft_weights import load_adapter, read_adapter

        torch.set_num_threads(1)
        model = LlamaModel(directory)
        reference = get_peft_model(
            reference.eval(),
            LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
        ).eval()
        rng = np.random.default_rng(5)
        adapter = {
            name: Factors(pair.a.copy(), rng.normal(0, initial_b_std, pair.b.shape).astype(np.float32))
            for name, pair in model.initial_adapter(3, 2).items()
        }
        load_adapter(reference, adapter)
        optimizer = torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad], lr=0.005)
        adam = AdamW(0.005)
        if batch is None:
            batch = {
                "input_ids": np.array([[1, 4, 7, 9, 2], [1, 2, 11, 2, 2]], dtype=np.int64),
                "attention_mask": np.array([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
                "labels": np.array([[-100, -100, 7, 9, 2], [-100, -100, 11, 2, -100]]),
            }
        self.assertTrue(all(not weight.flags.writeable for weight in model.weights.values()))
        for step in range(steps):
            optimizer.zero_grad()
            expected = reference(use_cache=False, **{key: torch.from_numpy(value) for key, value in batch.items()}).loss
            expected.backward()
            loss, gradients = model.loss(batch, adapter, backward=True)
            np.testing.assert_allclose(loss, expected.item(), atol=1e-5, rtol=1e-5)
            for name, grad in gradients.items():
                layer = reference.get_submodule(name)
                for side in ("a", "b"):
                    expected_grad = getattr(layer, f"lora_{side.upper()}").default.weight.grad
                    actual_grad = getattr(grad, side)
                    np.testing.assert_allclose(actual_grad, expected_grad.numpy(),
                                               atol=1e-5, rtol=1e-5, err_msg=f"{name} {side} step {step}")
            adam.update(adapter, gradients)
            optimizer.step()
            for name, pair in read_adapter(reference).items():
                np.testing.assert_allclose(adapter[name].a, pair.a, atol=1e-5, rtol=0)
                np.testing.assert_allclose(adapter[name].b, pair.b, atol=1e-5, rtol=0)

    def test_grouped_query_attention_and_untied_head(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        config = LlamaConfig(
            vocab_size=40, hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
            num_hidden_layers=2, intermediate_size=64, max_position_embeddings=32, eos_token_id=2,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            reference = LlamaForCausalLM(config)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
            np.savez(directory / "base_weights.npz",
                     **{key: value.detach().numpy() for key, value in reference.state_dict().items()})
            self._verify(reference, directory)

    @unittest.skipUnless(
        os.environ.get("FEDLORA_LLAMA_PARITY_SOURCE") and os.environ.get("FEDLORA_LLAMA_PARITY_BUNDLE"),
        "requires an exported pretrained base",
    )
    def test_pretrained_checkpoint(self):
        from safetensors.torch import load_file
        from tokenizers import Tokenizer
        from transformers import LlamaConfig, LlamaForCausalLM

        from fedlora.dolly import DollyData, Example
        from fedlora.dolly_tokens import DollyTokens

        source = Path(os.environ["FEDLORA_LLAMA_PARITY_SOURCE"])
        config = LlamaConfig.from_pretrained(source, local_files_only=True, attn_implementation="eager")
        weights = load_file(source / "model.safetensors")
        if config.tie_word_embeddings:
            if "model.embed_tokens.weight" not in weights:
                weights["model.embed_tokens.weight"] = weights["lm_head.weight"]
            if "lm_head.weight" not in weights:
                weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        reference = LlamaForCausalLM(config)
        reference.load_state_dict(weights, strict=True)
        directory = Path(os.environ["FEDLORA_LLAMA_PARITY_BUNDLE"])
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        data = DollyData((
            Example("Continue", "Once upon a time there was a boy.",
                    "He found a little dog.", "story"),
            Example("Continue", "A girl opened the door.",
                    "Her cat ran away.", "story"),
        ), (), (), "")
        tokens = DollyTokens(data, lambda text: tokenizer.encode(text, add_special_tokens=False).ids,
                            config.eos_token_id, 64)
        self._verify(reference, directory, tokens.batch([0, 1]), steps=1, initial_b_std=0)

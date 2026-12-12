"""LLaMA forward and analytical LoRA gradients on a frozen base."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...adapters import Adapter, Factors


PREFIX = "base_model.model."
TARGETS = ("q_proj", "v_proj")


def rms_norm(x, weight, eps):
    inv = np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    normalized = x * inv
    return normalized * weight, (inv, normalized, weight)


def rms_backward(gradient, cache):
    inv, normalized, weight = cache
    scaled = gradient * weight
    return inv * (scaled - normalized * np.mean(scaled * normalized, axis=-1, keepdims=True))


def rotate_half(x):
    left, right = np.split(x, 2, axis=-1)
    return np.concatenate((-right, left), axis=-1)


def probabilities(scores):
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class LlamaConfig:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    vocab: int
    context: int
    eps: float
    theta: float
    eos: int
    tied: bool

    @classmethod
    def read(cls, path: Path):
        config = json.loads(path.read_text(encoding="utf-8"))
        if (config["model_type"] != "llama" or config["hidden_act"] != "silu"
                or config.get("rope_scaling") or config.get("attention_bias") or config.get("mlp_bias")):
            raise ValueError("expected an unscaled, bias-free LLaMA with SwiGLU")
        return cls(
            config["hidden_size"], config["num_hidden_layers"], config["num_attention_heads"],
            config["num_key_value_heads"], config["intermediate_size"], config["vocab_size"],
            config["max_position_embeddings"], config["rms_norm_eps"], config.get("rope_theta", 10000),
            config["eos_token_id"], config.get("tie_word_embeddings", False),
        )


class LlamaModel:
    def __init__(self, directory: Path):
        self.config = LlamaConfig.read(directory / "config.json")
        config = self.config
        if (config.hidden % config.heads or config.heads % config.kv_heads
                or (config.hidden // config.heads) % 2):
            raise ValueError("incompatible LLaMA head dimensions")
        self.head_dim = config.hidden // config.heads
        self.groups = config.heads // config.kv_heads
        self.scale = np.float32(self.head_dim ** -0.5)
        self.layer_names = tuple(f"model.layers.{i}." for i in range(config.layers))
        self.weights = {}
        with np.load(directory / "base_weights.npz", allow_pickle=False) as weights:
            for name, shape in self.weight_shapes().items():
                array = weights[name].astype(np.float32, copy=False)
                if array.shape != shape:
                    raise ValueError(f"base tensor shape mismatch for {name}")
                array.flags.writeable = False
                self.weights[name] = array
        self.head = self.weights["model.embed_tokens.weight" if config.tied else "lm_head.weight"]
        frequencies = config.theta ** (-np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim)
        angles = np.outer(np.arange(config.context, dtype=np.float32), frequencies)
        angles = np.concatenate((angles, angles), axis=-1)
        self.cos, self.sin = np.cos(angles), np.sin(angles)
        self.frozen_bytes = sum(weight.nbytes for weight in self.weights.values())

    def weight_shapes(self):
        c = self.config
        shapes = {"model.embed_tokens.weight": (c.vocab, c.hidden), "model.norm.weight": (c.hidden,)}
        if not c.tied:
            shapes["lm_head.weight"] = (c.vocab, c.hidden)
        kv_width = c.kv_heads * self.head_dim
        for layer in self.layer_names:
            shapes.update({
                layer + "input_layernorm.weight": (c.hidden,),
                layer + "post_attention_layernorm.weight": (c.hidden,),
                layer + "self_attn.q_proj.weight": (c.hidden, c.hidden),
                layer + "self_attn.k_proj.weight": (kv_width, c.hidden),
                layer + "self_attn.v_proj.weight": (kv_width, c.hidden),
                layer + "self_attn.o_proj.weight": (c.hidden, c.hidden),
                layer + "mlp.gate_proj.weight": (c.intermediate, c.hidden),
                layer + "mlp.up_proj.weight": (c.intermediate, c.hidden),
                layer + "mlp.down_proj.weight": (c.hidden, c.intermediate),
            })
        return shapes

    def initial_adapter(self, seed: int, rank: int) -> Adapter:
        rng = np.random.default_rng(seed)
        adapter = {}
        for layer in self.layer_names:
            for target in TARGETS:
                name = layer + "self_attn." + target
                out_features, in_features = self.weights[name + ".weight"].shape
                bound = in_features ** -0.5
                a = rng.uniform(-bound, bound, (rank, in_features)).astype(np.float32)
                adapter[PREFIX + name] = Factors(a, np.zeros((out_features, rank), dtype=np.float32))
        return adapter

    def _heads(self, x, heads):
        return x.reshape(*x.shape[:2], heads, self.head_dim).transpose(0, 2, 1, 3)

    def _unheads(self, x):
        return x.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)

    def _layer(self, x, layer, weights, adapter, allowed, cos, sin):
        normalized, norm = rms_norm(x, weights[layer + "input_layernorm.weight"], self.config.eps)
        attention = layer + "self_attn."
        q_name, v_name = attention + "q_proj", attention + "v_proj"
        q_factors, v_factors = adapter[PREFIX + q_name], adapter[PREFIX + v_name]
        q_low, v_low = normalized @ q_factors.a.T, normalized @ v_factors.a.T
        q = self._heads(normalized @ weights[q_name + ".weight"].T + q_low @ q_factors.b.T, self.config.heads)
        k = self._heads(normalized @ weights[attention + "k_proj.weight"].T, self.config.kv_heads)
        v = self._heads(normalized @ weights[v_name + ".weight"].T + v_low @ v_factors.b.T, self.config.kv_heads)
        q = q * cos + rotate_half(q) * sin
        k = np.repeat(k * cos + rotate_half(k) * sin, self.groups, axis=1)
        v = np.repeat(v, self.groups, axis=1)
        scores = (q @ k.swapaxes(-1, -2)) * self.scale
        probs = probabilities(np.where(allowed, scores, -np.inf))
        residual = x + self._unheads(probs @ v) @ weights[attention + "o_proj.weight"].T

        mlp_input, mlp_norm = rms_norm(residual, weights[layer + "post_attention_layernorm.weight"], self.config.eps)
        gate = mlp_input @ weights[layer + "mlp.gate_proj.weight"].T
        sigmoid = np.exp(-np.logaddexp(0, -gate))
        silu = gate * sigmoid
        up = mlp_input @ weights[layer + "mlp.up_proj.weight"].T
        output = residual + (silu * up) @ weights[layer + "mlp.down_proj.weight"].T
        cache = (normalized, norm, q_low, v_low, q, k, v, probs, gate, sigmoid, silu, up, mlp_norm)
        return output, cache

    def _backward_layer(self, gradient, layer, weights, adapter, cache, cos, sin, grads):
        normalized, norm, q_low, v_low, q, k, v, probs, gate, sigmoid, silu, up, mlp_norm = cache
        mlp_gradient = gradient @ weights[layer + "mlp.down_proj.weight"]
        gate_gradient = mlp_gradient * up * sigmoid * (1 + gate * (1 - sigmoid))
        up_gradient = mlp_gradient * silu
        mlp_input_gradient = (
            gate_gradient @ weights[layer + "mlp.gate_proj.weight"]
            + up_gradient @ weights[layer + "mlp.up_proj.weight"]
        )
        residual_gradient = gradient + rms_backward(mlp_input_gradient, mlp_norm)

        attention = layer + "self_attn."
        mixed_gradient = self._heads(residual_gradient @ weights[attention + "o_proj.weight"], self.config.heads)
        prob_gradient = mixed_gradient @ v.swapaxes(-1, -2)
        logits_gradient = probs * (prob_gradient - (prob_gradient * probs).sum(axis=-1, keepdims=True))
        q_gradient = (logits_gradient @ k) * self.scale
        k_gradient = (logits_gradient.swapaxes(-1, -2) @ q) * self.scale
        v_gradient = probs.swapaxes(-1, -2) @ mixed_gradient

        def sum_groups(x):
            return x.reshape(x.shape[0], self.config.kv_heads, self.groups, *x.shape[2:]).sum(axis=2)

        k_gradient = sum_groups(k_gradient)
        q_gradient = self._unheads(q_gradient * cos - rotate_half(q_gradient) * sin)
        k_gradient = self._unheads(k_gradient * cos - rotate_half(k_gradient) * sin)
        v_gradient = self._unheads(sum_groups(v_gradient))
        input_gradient = k_gradient @ weights[attention + "k_proj.weight"]

        for target, output_gradient, low in zip(TARGETS, (q_gradient, v_gradient), (q_low, v_low), strict=True):
            name = attention + target
            factors = adapter[PREFIX + name]
            low_gradient = output_gradient @ factors.b
            grads[PREFIX + name] = Factors(
                low_gradient.reshape(-1, factors.rank).T @ normalized.reshape(-1, self.config.hidden),
                output_gradient.reshape(-1, output_gradient.shape[-1]).T @ low.reshape(-1, factors.rank),
            )
            input_gradient += output_gradient @ weights[name + ".weight"] + low_gradient @ factors.a
        return residual_gradient + rms_backward(input_gradient, norm)

    def loss(self, batch, adapter: Adapter, *, backward=False, weights=None):
        weights = self.weights if weights is None else weights
        ids, labels, attention = (batch[key] for key in ("input_ids", "labels", "attention_mask"))
        width = ids.shape[1]
        if not 2 <= width <= self.config.context:
            raise ValueError("batch width is outside the model context")
        cos, sin = self.cos[:width], self.sin[:width]
        allowed = np.tri(width, dtype=bool) & attention[:, None, None, :].astype(bool)
        hidden = weights["model.embed_tokens.weight"][ids]
        caches = []
        for layer in self.layer_names:
            hidden, cache = self._layer(hidden, layer, weights, adapter, allowed, cos, sin)
            if backward:
                caches.append(cache)
        hidden, norm = rms_norm(hidden, weights["model.norm.weight"], self.config.eps)
        targets = labels[:, 1:]
        supervised = targets != -100
        target = targets[supervised]
        if not target.size:
            raise ValueError("batch has no supervised response tokens")
        logits = hidden[:, :-1][supervised] @ self.head.T
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        sums = exps.sum(axis=-1, keepdims=True)
        indices = np.arange(target.size)
        loss = float(np.mean(np.log(sums[:, 0]) - shifted[indices, target]))
        grads = {}
        if backward:
            dlogits = exps / sums
            dlogits[indices, target] -= 1
            dlogits /= target.size
            gradient = np.zeros_like(hidden)
            gradient[:, :-1][supervised] = dlogits @ self.head
            gradient = rms_backward(gradient, norm)
            for layer, cache in zip(reversed(self.layer_names), reversed(caches), strict=True):
                gradient = self._backward_layer(gradient, layer, weights, adapter, cache, cos, sin, grads)
        return loss, grads

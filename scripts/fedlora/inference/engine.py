"""CPU text generation for the dashboard's pretrained and federated models."""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

from ..adapters import Factors
from ..checkpoint import CHECKPOINT_NAME, TEXT_MODELS, ModelConfig, read_checkpoint, read_checkpoint_config


RUN_DIRECTORY = re.compile(r"\d{8}-\d{6}-[a-f0-9]{6}")
MAX_RESPONSE_TOKENS = 128
DEFAULT_ADAPTER_STRENGTH = 0.25
logger = logging.getLogger("fedlora.chat")


@dataclass(frozen=True)
class ChatModel:
    id: str
    config: ModelConfig
    checkpoint: Path | None = None

    def describe(self) -> dict:
        config = self.config
        return {
            "id": self.id, "model": config.model, "name": TEXT_MODELS[config.model],
            "method": config.method, "version": config.version, "context": min(config.context, 512),
            "dolly": config.dolly, "run_id": self.checkpoint.parent.name if self.checkpoint else None,
            "adapter_strength": DEFAULT_ADAPTER_STRENGTH if self.checkpoint else 0.0,
        }


def available_models(output: Path, checkpoints: tuple[Path, ...] = ()) -> Iterator[ChatModel]:
    yield ChatModel("base:tinystories", ModelConfig("tinystories", seed=17, context=256))
    runs = {}
    for path in checkpoints:
        resolved = path.resolve()
        runs[resolved] = f"checkpoint:{sha256(str(resolved).encode()).hexdigest()[:16]}"
    for path in sorted(output.glob(f"*/{CHECKPOINT_NAME}"), reverse=True):
        if RUN_DIRECTORY.fullmatch(path.parent.name):
            runs.setdefault(path.resolve(), f"run:{path.parent.name}")
    for path, model_id in runs.items():
        try:
            config = read_checkpoint_config(path)
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
            logger.warning("checkpoint skipped run=%s error=%s", path.parent.name, type(error).__name__)
            continue
        if config.model == "tinystories":
            yield ChatModel(model_id, config, path)


def missing_training_packages() -> list[str]:
    return [name for name in ("torch", "transformers", "peft") if find_spec(name) is None]


@dataclass(frozen=True)
class ChatRequest:
    model: str
    messages: list[dict]
    max_tokens: int
    temperature: float
    prompt_mode: str
    adapter_strength: float


def parse_chat(payload: dict) -> ChatRequest:
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), str):
        raise ValueError("Choose a chat model.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 17 or len(messages) % 2 == 0:
        raise ValueError("The conversation must end with a user message.")
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict) or message.get("role") != ("assistant" if index % 2 else "user")
            or not isinstance(message.get("text"), str) or not 1 <= len(message["text"].strip()) <= 3000
        ):
            raise ValueError("Send alternating nonempty messages of at most 3,000 characters.")
    max_tokens = payload.get("max_tokens", 48)
    if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_RESPONSE_TOKENS:
        raise ValueError(f"Max tokens must be between 1 and {MAX_RESPONSE_TOKENS}.")
    temperature = payload.get("temperature", 0.8)
    if type(temperature) not in (float, int) or not 0 <= temperature <= 1.5:
        raise ValueError("Temperature must be from 0 to 1.5.")
    prompt_mode = payload.get("prompt_mode", "story")
    if prompt_mode not in ("story", "dolly"):
        raise ValueError("Choose Story continuation or Dolly instruction mode.")
    strength = payload.get("adapter_strength", DEFAULT_ADAPTER_STRENGTH)
    if type(strength) not in (float, int) or not 0 <= strength <= 1:
        raise ValueError("Adapter strength must be between 0 and 1.")
    return ChatRequest(payload["model"], messages, max_tokens, float(temperature), prompt_mode, float(strength))


@lru_cache(maxsize=2)
def load_model(source: ChatModel, adapter_strength: float):
    start = perf_counter()
    logger.info("model loading model=%s device=cpu adapter_strength=%g", source.id, adapter_strength)
    from ..language_model import LanguageModel

    config = source.config
    adapter = None
    if source.checkpoint and adapter_strength > 0:
        _, adapter = read_checkpoint(source.checkpoint)
        if adapter_strength != 1:
            # LoRA applies B @ A. Scaling B scales the update while leaving the checkpoint intact.
            adapter = {name: Factors(pair.a, pair.b * adapter_strength) for name, pair in adapter.items()}
    trainer = LanguageModel(config.model, config.seed, max_length=config.context)
    model, tokenizer = trainer.model_for_inference(adapter), trainer.tokenizer
    logger.info("model loaded model=%s seconds=%.3f", source.id, perf_counter() - start)
    return model, tokenizer


def prompt_tokens(tokenizer, messages: list[dict], dolly: bool, budget: int) -> list[int]:
    history = "\n".join(message["text"] for message in messages[:-1])
    latest = messages[-1]["text"].strip()

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    if not dolly:
        return encode(f"{history}\n\n{latest}" if history else latest)[-budget:] or [tokenizer.eos_token_id]

    from ..dolly_batches import RESPONSE_MARKER, dolly_prompt

    marker = encode(RESPONSE_MARKER)
    space = budget - len(marker)
    if space < 1:
        raise ValueError("The checkpoint's context is too short for a Dolly instruction.")
    instruction = encode(dolly_prompt(latest))
    if history and len(instruction) < space:
        prefix = dolly_prompt(latest, history)
        instruction = encode(prefix)
    return instruction[:space] + marker


def repeated_trigram_tokens(tokens: list[int]) -> set[int]:
    prefix = tuple(tokens[-2:])
    return {
        third for first, second, third in zip(tokens, tokens[1:], tokens[2:])
        if (first, second) == prefix
    }


def generate(
    source: ChatModel,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    *,
    prompt_mode: str = "story",
    adapter_strength: float = DEFAULT_ADAPTER_STRENGTH,
) -> Iterator[dict]:
    import torch

    strength = adapter_strength if source.checkpoint else 0.0
    model, tokenizer = load_model(source, strength)
    context = min(source.config.context, 512, model.config.max_position_embeddings)
    limit = min(max_tokens, context // 2)
    prompt = prompt_tokens(tokenizer, messages, prompt_mode == "dolly", context - limit)
    tokens = torch.tensor([prompt], dtype=torch.long)
    produced = []
    content = ""
    start = perf_counter()
    yield {
        "type": "start", "prompt_tokens": len(prompt), "max_tokens": limit,
        "prompt_mode": prompt_mode, "adapter_strength": strength,
    }
    with torch.inference_mode():
        for _ in range(limit):
            logits = model(input_ids=tokens, use_cache=False).logits[0, -1].float()
            if strength > 0:
                repeated = repeated_trigram_tokens(produced)
                if repeated:
                    logits[list(repeated)] = -torch.inf
            values, indices = logits.topk(min(40, logits.numel()))
            if not content.strip() or content.endswith("\n\n"):
                visible = [
                    token == tokenizer.eos_token_id or bool(tokenizer.decode([token], skip_special_tokens=True).strip())
                    for token in indices.tolist()
                ]
                if any(visible):
                    values[~torch.tensor(visible)] = -torch.inf
            if temperature == 0:
                selected = values.argmax()
            else:
                selected = torch.multinomial(torch.softmax((values - values.max()) / temperature, dim=0), 1)
            index = int(indices[selected].item())
            if index == tokenizer.eos_token_id:
                break
            produced.append(index)
            tokens = torch.cat((tokens, tokens.new_tensor([[index]])), dim=1)
            content = tokenizer.decode(produced, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            yield {"type": "text", "text": content.rstrip("\ufffd"), "tokens": len(produced)}
    yield {"type": "done", "tokens": len(produced), "seconds": perf_counter() - start}

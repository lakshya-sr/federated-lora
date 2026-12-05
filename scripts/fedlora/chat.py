"""CPU text generation for the dashboard's pretrained and federated models."""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

from .checkpoint import CHECKPOINT_NAME, TEXT_MODELS, ModelConfig, read_checkpoint, read_checkpoint_config


RUN_DIRECTORY = re.compile(r"\d{8}-\d{6}-[a-f0-9]{6}")
MAX_RESPONSE_TOKENS = 128
logger = logging.getLogger(__name__)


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
        }


def available_models(output: Path) -> Iterator[ChatModel]:
    yield ChatModel("base:tinystories", ModelConfig("tinystories", seed=17, context=256))
    yield ChatModel("base:tinystories-2k", ModelConfig("tinystories-2k", seed=17, context=128))
    for path in sorted(output.glob(f"*/{CHECKPOINT_NAME}"), reverse=True):
        if not RUN_DIRECTORY.fullmatch(path.parent.name):
            continue
        try:
            config = read_checkpoint_config(path)
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as error:
            logger.warning("checkpoint skipped run=%s error=%s", path.parent.name, type(error).__name__)
            continue
        yield ChatModel(f"run:{path.parent.name}", config, path)


def missing_training_packages() -> list[str]:
    return [name for name in ("torch", "transformers", "peft") if find_spec(name) is None]


def parse_chat(payload: dict) -> tuple[str, list[dict], int, float]:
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
    return payload["model"], messages, max_tokens, float(temperature)


@lru_cache(maxsize=2)
def load_model(source: ChatModel):
    start = perf_counter()
    logger.info("model loading model=%s device=cpu", source.id)
    from .language_model import LanguageModel

    config = source.config
    adapter = read_checkpoint(source.checkpoint)[1] if source.checkpoint else None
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

    from .dolly_batches import RESPONSE_MARKER, dolly_prompt

    marker = encode(RESPONSE_MARKER)
    space = budget - len(marker)
    if space < 1:
        raise ValueError("The checkpoint's context is too short for a Dolly instruction.")
    instruction = encode(dolly_prompt(latest))
    if history and len(instruction) < space:
        prefix = dolly_prompt(latest, history)
        instruction = encode(prefix)
    return instruction[:space] + marker


def generate(source: ChatModel, messages: list[dict], max_tokens: int, temperature: float) -> Iterator[dict]:
    import torch

    model, tokenizer = load_model(source)
    context = min(source.config.context, 512, model.config.max_position_embeddings)
    limit = min(max_tokens, context // 2)
    prompt = prompt_tokens(tokenizer, messages, source.config.dolly, context - limit)
    tokens = torch.tensor([prompt], dtype=torch.long)
    produced = []
    content = ""
    start = perf_counter()
    yield {"type": "start", "prompt_tokens": len(prompt), "max_tokens": limit}
    with torch.inference_mode():
        for _ in range(limit):
            logits = model(input_ids=tokens, use_cache=False).logits[0, -1].float()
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

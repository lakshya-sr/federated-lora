"""Tokenize Dolly prompts with response-only labels."""

from dataclasses import dataclass, field
from typing import Sequence

import torch
from transformers import PreTrainedTokenizerBase

from .dolly import DollyData


RESPONSE_MARKER = "\n\nResponse:\n"


def dolly_prompt(instruction: str, context: str = "") -> str:
    prompt = f"Instruction: {instruction}"
    if context:
        prompt += f"\nContext: {context}"
    return prompt


@dataclass
class DollyBatches:
    data: DollyData
    tokenizer: PreTrainedTokenizerBase
    max_length: int
    encoded: dict[int, tuple[list[int], list[int]]] = field(default_factory=dict, init=False)

    def _encode(self, index: int) -> tuple[list[int], list[int]]:
        if index in self.encoded:
            return self.encoded[index]
        row = self.data.rows[index]
        header = self.tokenizer.encode(dolly_prompt(row.instruction, row.context), add_special_tokens=False, verbose=False)
        marker = self.tokenizer.encode(RESPONSE_MARKER, add_special_tokens=False)
        response = self.tokenizer.encode(row.response, add_special_tokens=False, verbose=False)

        # Keep the instruction and response marker even for very long responses.
        response_budget = self.max_length - len(marker) - max(1, self.max_length // 4)
        if not response or response_budget < 1 or self.tokenizer.eos_token_id is None:
            raise ValueError(f"cannot encode Dolly response at index {index}")
        if len(response) < response_budget:
            response.append(self.tokenizer.eos_token_id)
        response = response[:response_budget]
        prompt_tokens = header[:self.max_length - len(marker) - len(response)] + marker
        result = (prompt_tokens + response, [-100] * len(prompt_tokens) + response)
        self.encoded[index] = result
        return result

    def batch(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        examples = [self._encode(index) for index in indices]
        width = max(len(tokens) for tokens, _ in examples)
        shape = (len(examples), width)
        inputs = torch.full(shape, self.tokenizer.eos_token_id, dtype=torch.long)
        attention = torch.zeros(shape, dtype=torch.long)
        labels = torch.full(shape, -100, dtype=torch.long)
        for row, (source, target) in enumerate(examples):
            inputs[row, :len(source)] = torch.tensor(source)
            attention[row, :len(source)] = 1
            labels[row, :len(target)] = torch.tensor(target)
        return {"input_ids": inputs, "attention_mask": attention, "labels": labels}

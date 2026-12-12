"""PyTorch batches for the existing Dolly evaluation and research runners."""

from dataclasses import dataclass
from functools import cached_property

import torch
from transformers import PreTrainedTokenizerBase

from .dolly import DollyData
from .dolly_tokens import RESPONSE_MARKER, DollyTokens, dolly_prompt

# The inference module uses the same prompt formatter.
__all__ = ["DollyBatches", "RESPONSE_MARKER", "dolly_prompt"]


@dataclass
class DollyBatches:
    data: DollyData
    tokenizer: PreTrainedTokenizerBase
    max_length: int

    @cached_property
    def tokens(self) -> DollyTokens:
        return DollyTokens(
            self.data,
            lambda text: self.tokenizer.encode(text, add_special_tokens=False, verbose=False),
            self.tokenizer.eos_token_id,
            self.max_length,
        )

    def batch(self, indices):
        return {name: torch.from_numpy(array) for name, array in self.tokens.batch(indices).items()}

    def budgeted_batches(self, indices, *, max_tokens, max_examples):
        for batch in self.tokens.budgeted_batches(indices, max_tokens=max_tokens, max_examples=max_examples):
            yield {name: torch.from_numpy(array) for name, array in batch.items()}

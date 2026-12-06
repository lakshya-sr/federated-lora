"""Compatibility imports for the original inference module."""

from .inference.engine import (
    ChatModel, ChatRequest, available_models, generate, load_model, logger,
    missing_training_packages, parse_chat, prompt_tokens, repeated_trigram_tokens,
)

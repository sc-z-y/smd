"""Seeded Margin Decoding (SMD): prompt-side candidate selection + decoding-side repetition suppression."""

from .decoding import SMDContrast, SelfRepeatLock
from .prompts import (
    KEYLESS_SYSTEM,
    SCS_ALPHABET,
    SCS_SYSTEM,
    build_negative_prompt,
    generate_key,
    make_scs_prompt,
)
from .utils import build_chat_prompt, load_model_and_tokenizer

__all__ = [
    "SMDContrast",
    "SelfRepeatLock",
    "SCS_SYSTEM",
    "KEYLESS_SYSTEM",
    "SCS_ALPHABET",
    "generate_key",
    "make_scs_prompt",
    "build_negative_prompt",
    "build_chat_prompt",
    "load_model_and_tokenizer",
]

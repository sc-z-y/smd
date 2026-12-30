"""Shared model-loading and chat-template helpers."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def load_model_and_tokenizer(
    model_name_or_path: str,
    *,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    attn_implementation: str = "eager",
    trust_remote_code: bool = False,
):
    """Load a causal LM and tokenizer for SMD generation."""
    torch_dtype = _DTYPES.get(dtype.lower())
    if torch_dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = dict(
        device_map=device,
        attn_implementation=attn_implementation,
        trust_remote_code=trust_remote_code,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=torch_dtype, **kwargs)
    except TypeError:  # transformers < 4.56 expects torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=torch_dtype, **kwargs
        )
    model.eval()
    return model, tokenizer


def build_chat_prompt(tokenizer, user: str, system: str | None = None,
                      enable_thinking: bool | None = False) -> str:
    """Format a chat prompt with an optional system message."""
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    kwargs = {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, **kwargs
        )
    except TypeError:  # tokenizer does not support enable_thinking
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

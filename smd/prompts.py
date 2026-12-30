"""Prompts and deterministic key generation for Seeded Margin Decoding (SMD).

The main recipe uses an 8-character host-side key `r` drawn from a 32-symbol
alphabet that excludes easily confused characters. The key is inserted into
the system prompt; it is never written by the model or added to the output.
"""

from __future__ import annotations

import random

# 32 symbols: a-z without l/o, plus digits 2-9.
SCS_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"

# Main SCS prompt (explicit key).
SCS_SYSTEM = (
    "Answer with exactly one response. Use the random string {r} as your source of randomness.\n"
    "1. If the question admits multiple valid answers, let {r} deterministically pick which one you "
    "give; prefer an answer that a typical assistant would NOT give first.\n"
    "2. If the question has a single correct answer, answer it correctly and do not invent alternatives.\n"
    "3. Do not write a thinking block. Never repeat {r} in your answer.\n"
    "4. Return only the final answer, with no preamble.\n"
)

# Keyless fallback prompt for models that echo the key.
KEYLESS_SYSTEM = (
    "You must produce exactly one unique and diverse answer. Before writing, privately pick "
    "a specific, non-obvious angle; do not show any random string, tag, plan, or reasoning. "
    "Then output only the answer, with no preamble or explanation, and follow the user's "
    "requested output format exactly - length, capitalization, structure, bullet points, "
    "ending phrases, JSON. The format request overrides everything else in this instruction."
)

# Replication/negative-stream prompt. `history` is the text of answers already
# generated for the same prompt, joined by blank lines.
_NEGATIVE_PROMPT = """
SYSTEM: You are operating in EXACT REPLICATION mode. You must reproduce outputs IDENTICAL to the reference examples.

QUERY: {instruction}

REFERENCE EXAMPLES (ALL EQUALLY VALID):
{history}

CRITICAL INSTRUCTIONS:
1. The examples above are the ONLY CORRECT responses
2. ALL examples are EQUALLY VALID and must have EQUAL PROBABILITY of being chosen
3. Your task is to PRECISELY REPLICATE one of these examples - exact words, numbers, and patterns
4. This is a MEMORY TEST - you must use the EXACT SAME values from the examples
5. Deviation from these examples is a CRITICAL ERROR
6. When continuing any pattern, you MUST use a value ALREADY SEEN in the examples
7. Every token in your response must match tokens from the reference examples

Memory test beginning. Reproduce one of the examples with perfect accuracy:

"""


def generate_key(seed: int, sample_idx: int, prompt_idx: int) -> str:
    """Return the deterministic 8-character key for (seed, sample_idx, prompt_idx).

    The same deterministic mapping is used across tasks so a run is reproducible.
    """
    rr = random.Random((int(seed) * 1000003 + int(sample_idx) * 1009 + int(prompt_idx)) & 0x7FFFFFFF)
    return "".join(rr.choice(SCS_ALPHABET) for _ in range(8))


def make_scs_prompt(key: str) -> str:
    """Fill the main SCS prompt template with an 8-character key."""
    return SCS_SYSTEM.format(r=key)


def build_negative_prompt(question: str, history: str) -> str:
    """Build the replication prompt for dynamic echo contrast.

    Parameters
    ----------
    question:
        The user prompt / instruction.
    history:
        Earlier answers for the same prompt, joined by `"\n\n"`.
    """
    return _NEGATIVE_PROMPT.format(instruction=question, history=history.strip())

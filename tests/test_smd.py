import re
import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smd import (
    KEYLESS_SYSTEM,
    SCS_ALPHABET,
    SCS_SYSTEM,
    SelfRepeatLock,
    SMDContrast,
    build_negative_prompt,
    generate_key,
    make_scs_prompt,
)


class TestSMDCore(unittest.TestCase):
    def test_key_deterministic_and_alphabet(self):
        self.assertEqual(len(SCS_ALPHABET), 32)
        k1 = generate_key(42, 3, 17)
        k2 = generate_key(42, 3, 17)
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 8)
        self.assertTrue(all(c in SCS_ALPHABET for c in k1))
        self.assertNotEqual(k1, generate_key(42, 4, 17))

    def test_scs_prompt_contains_key(self):
        key = generate_key(42, 1, 0)
        prompt = make_scs_prompt(key)
        self.assertIn(key, prompt)
        self.assertIn("single correct answer", prompt)
        self.assertIn("do not invent alternatives", prompt)
        self.assertIn("Return only the final answer", prompt)
        self.assertNotEqual(prompt, SCS_SYSTEM.format(r="different"))

    def test_keyless_fallback_prompt(self):
        self.assertIn("privately pick", KEYLESS_SYSTEM)
        self.assertIn("format request overrides", KEYLESS_SYSTEM)

    def test_negative_prompt_contains_history(self):
        q = "What is a good gift?"
        history = "A journal.\n\nA scarf."
        neg = build_negative_prompt(q, history)
        self.assertIn(q, neg)
        self.assertIn("A journal.", neg)
        self.assertIn("EXACT REPLICATION", neg)

    def test_self_repeat_lock(self):
        # prompt token: 1, generated: 2,3,4,2,3 -> next token 4 is banned.
        scores = torch.zeros(1, 10)
        proc = SelfRepeatLock(prompt_len=1, n=3)
        out = proc(torch.tensor([[1, 2, 3, 4, 2, 3]]), scores)
        self.assertEqual(out[0, 4].item(), float("-inf"))
        self.assertEqual(out[0, 5].item(), 0.0)

    def test_smd_contrast_with_tiny_model(self):
        from transformers import GPT2Config, GPT2LMHeadModel

        torch.manual_seed(0)
        cfg = GPT2Config(vocab_size=32, n_positions=64, n_embd=8, n_layer=1, n_head=1)
        model = GPT2LMHeadModel(cfg).eval()
        neg_ids = torch.tensor([[1, 2, 3]])
        neg_attn = torch.ones_like(neg_ids)
        proc = SMDContrast(model, neg_ids, neg_attn, theta=0.5, tau=1.0, prompt_len=2)
        input_ids = torch.tensor([[4, 5]])
        scores = torch.randn(1, 32)
        out = proc(input_ids, scores.clone())
        self.assertEqual(out.shape, scores.shape)
        self.assertEqual(len(proc.alphas), 1)
        self.assertFalse(torch.allclose(out, scores))

        # Ensure the processor works through Hugging Face generate.
        gen = model.generate(
            torch.tensor([[4, 5]]), max_new_tokens=2, do_sample=False,
            pad_token_id=0, eos_token_id=31,
            logits_processor=[proc],
        )
        self.assertEqual(gen.shape[0], 1)


if __name__ == "__main__":
    unittest.main()

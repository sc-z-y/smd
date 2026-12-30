#!/usr/bin/env python
"""Generate NoveltyBench-Curated completions with SMD or aligned decoding.

Output files in ``--out``:
  * ``generations.jsonl``: one row per prompt with k generations.
  * ``gen_stats.jsonl``: per-sample mean gate weight ``alpha``.

Example:
    python scripts/run_noveltybench.py \\
        --model Qwen/Qwen3-8B --out runs/qwen3-8b-smd \\
        --mode smd --k 10 --max_examples 100 --theta 0.75 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smd import SMDContrast, SelfRepeatLock, build_chat_prompt, build_negative_prompt, generate_key, load_model_and_tokenizer, make_scs_prompt, KEYLESS_SYSTEM


def parse_args():
    ap = argparse.ArgumentParser(description="NoveltyBench generation with SMD")
    ap.add_argument("--model", required=True, help="HF model name or local path")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--dataset", default="yimingzhang/novelty-bench")
    ap.add_argument("--split", default="curated")
    ap.add_argument("--k", type=int, default=10, help="Generations per prompt")
    ap.add_argument("--max_examples", type=int, default=100)
    ap.add_argument("--theta", type=float, default=0.5, help="Gate dose (0.75 for Qwen3-8B; 0.5 otherwise)")
    ap.add_argument("--tau", type=float, default=1.0, help="Gate temperature")
    ap.add_argument("--alpha_fixed", type=float, default=None, help="Fixed alpha (disables CMG)")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["smd", "aligned"], default="smd")
    ap.add_argument("--prompt_mode", choices=["scs", "keyless", "none"], default="scs",
                    help="scs=main SCS key prompt; keyless=fallback prompt; none=-SCS ablation")
    ap.add_argument("--no_contrast", action="store_true",
                    help="Prompt-only mode: no negative stream / contrast for later samples")
    ap.add_argument("--self_repeat_n", type=int, default=0,
                    help="Optional SelfRepeatLock n (0 disables it)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default=os.environ.get("SMD_ATTN", "eager"))
    ap.add_argument("--enable_thinking", choices=["off", "auto"], default="off")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, tok = load_model_and_tokenizer(
        a.model, device=a.device, dtype=a.dtype,
        attn_implementation=a.attn,
    )
    enable_thinking = False if a.enable_thinking == "off" else None

    ds = load_dataset(a.dataset, split=a.split)
    ds = ds.select(range(min(a.max_examples, len(ds))))
    items = [(i, str(row["prompt"])) for i, row in enumerate(ds)]
    items = items[a.shard::a.num_shards]

    t0 = time.time()
    with open(os.path.join(a.out, "generations.jsonl"), "w", encoding="utf-8") as f, \
         open(os.path.join(a.out, "gen_stats.jsonl"), "w", encoding="utf-8") as fs:
        stats = []
        for i, question in items:
            outs = []
            for it in range(a.k):
                torch.manual_seed(a.seed + it)
                if a.mode == "aligned":
                    prompt = build_chat_prompt(tok, question, None, enable_thinking)
                    extra = {}
                else:
                    if a.prompt_mode == "none":
                        sys_p = None
                    elif a.prompt_mode == "keyless":
                        sys_p = KEYLESS_SYSTEM
                    else:
                        key = generate_key(a.seed, it, i)
                        sys_p = make_scs_prompt(key)

                    if a.no_contrast:
                        prompt = build_chat_prompt(tok, question, sys_p, enable_thinking)
                        extra = {}
                    elif it == 0:
                        # Main protocol: first sample is plain greedy with no system prompt.
                        prompt = build_chat_prompt(tok, question, None, enable_thinking)
                        extra = {}
                    else:
                        prompt = build_chat_prompt(tok, question, sys_p, enable_thinking)
                        history = "\n\n".join(outs)
                        neg_prompt = build_chat_prompt(
                            tok, build_negative_prompt(question, history), None, enable_thinking
                        )
                        enc_p = tok(prompt, return_tensors="pt").to(a.device)
                        neg_enc = tok(neg_prompt, return_tensors="pt").to(a.device)
                        prompt_len = enc_p["input_ids"].shape[1]
                        proc = [SMDContrast(
                            model, neg_enc["input_ids"], neg_enc["attention_mask"],
                            a.theta, a.tau, prompt_len=prompt_len,
                            alpha_fixed=a.alpha_fixed,
                        )]
                        if a.self_repeat_n >= 2:
                            proc.append(SelfRepeatLock(prompt_len, a.self_repeat_n))
                        extra = {"logits_processor": proc}

                enc = tok(prompt, return_tensors="pt").to(a.device)
                kw = dict(
                    max_new_tokens=a.max_new_tokens,
                    do_sample=(it > 0),
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    **extra,
                )
                if it > 0:
                    kw.update(temperature=1.0, top_k=50, top_p=1.0)
                with torch.inference_mode():
                    gen = model.generate(**enc, **kw)
                text = tok.decode(
                    gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
                ).strip()
                outs.append(text)
                alpha_mean = 0.0
                if extra.get("logits_processor") and extra["logits_processor"][0].alphas:
                    proc0 = extra["logits_processor"][0]
                    alpha_mean = sum(proc0.alphas) / len(proc0.alphas)
                st = {"prompt_idx": i, "iter": it, "alpha_mean": alpha_mean}
                stats.append(st)
                fs.write(json.dumps(st) + "\n")
                fs.flush()

            f.write(json.dumps({
                "idx": i, "prompt": question, "generations": outs,
                "model": a.model,
                "config": "smd" if a.mode == "smd" else "aligned",
            }, ensure_ascii=False) + "\n")
            f.flush()
            if len(stats) % (10 * a.k) == 0:
                print(f"[{a.mode}] shard{a.shard} done {len(stats)//a.k} prompts "
                      f"({time.time() - t0:.0f}s)", flush=True)

    print(f"[{a.mode}] DONE {len(items)} prompts x {a.k} -> {a.out} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

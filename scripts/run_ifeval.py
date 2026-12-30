#!/usr/bin/env python
"""IFEval generation + official strict/loose evaluation for SMD vs aligned.

SMD on IFEval is prompt-only (k=1 greedy, no dynamic echo contrast): the SCS
prompt (or keyless fallback) is applied to every prompt. The input JSONL is
expected to have one object per prompt with ``key``, ``prompt``,
``instruction_id_list`` and ``kwargs`` fields (the standard IFEval input
format).

The official Google ``instruction_following_eval`` package is vendored under
``evaluation/instruction_following_eval``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from smd import KEYLESS_SYSTEM, build_chat_prompt, generate_key, load_model_and_tokenizer, make_scs_prompt


def strip_ssot(text: str) -> str:
    """Extract the final answer text if SSoT-style tags are present."""
    text = re.sub(r"<random_string>.*?</random_string>", "", text, flags=re.S | re.I)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.S | re.I)
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S | re.I)
    if m:
        return m[-1].strip()
    text = re.sub(r"</?(?:answer|thinking|random_string)>", "", text, flags=re.I)
    return text.strip()


def parse_args():
    ap = argparse.ArgumentParser(description="IFEval generation and evaluation")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="IFEval input JSONL path")
    ap.add_argument("--arm", choices=["aligned", "smd"], default="smd")
    ap.add_argument("--prompt_mode", choices=["scs", "keyless"], default="scs")
    ap.add_argument("--max_new_tokens", type=int, default=1280)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--enable_thinking", choices=["auto", "off"], default="off")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default=os.environ.get("SMD_ATTN", "sdpa"))
    return ap.parse_args()


def main():
    args = parse_args()
    rows = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(args.out, exist_ok=True)
    raw_path = os.path.join(args.out, "responses_raw.jsonl")

    if os.path.exists(raw_path) and not args.force:
        got = {}
        for line in open(raw_path, encoding="utf-8"):
            obj = json.loads(line)
            got[obj["key"]] = obj["response"]
        missing = [r["key"] for r in rows if r["key"] not in got]
        if missing:
            raise SystemExit(
                f"Resume failed: {len(missing)} missing responses (first key={missing[0]}). "
                "Use --force to regenerate."
            )
        outs = [got[r["key"]] for r in rows]
        print(f"[ifeval] reused {len(outs)} generations", flush=True)
    else:
        model, tokenizer = load_model_and_tokenizer(
            args.model, device=args.device, dtype=args.dtype,
            attn_implementation=args.attn,
        )
        tokenizer.padding_side = "left"
        enable_thinking = None if args.enable_thinking == "auto" else False

        sys_prompts = []
        for i, row in enumerate(rows):
            if args.arm == "aligned":
                sys_p = None
            elif args.prompt_mode == "keyless":
                sys_p = KEYLESS_SYSTEM
            else:
                sys_p = make_scs_prompt(generate_key(args.seed, 0, i))
            sys_prompts.append(sys_p)

        prompts = [
            build_chat_prompt(tokenizer, row["prompt"], sys_p, enable_thinking)
            for row, sys_p in zip(rows, sys_prompts)
        ]
        done = {}
        if os.path.exists(raw_path):
            for line in open(raw_path, encoding="utf-8"):
                obj = json.loads(line)
                done[obj["key"]] = obj["response"]
        todo = [i for i, row in enumerate(rows) if row["key"] not in done]
        print(f"[ifeval] {len(done)} done, {len(todo)} to generate", flush=True)
        t0 = time.time()
        for start in range(0, len(todo), args.batch_size):
            idx = todo[start:start + args.batch_size]
            batch_prompts = [prompts[i] for i in idx]
            enc = tokenizer(
                batch_prompts, return_tensors="pt", padding=True, truncation=True
            ).to(args.device)
            with torch.inference_mode():
                generated = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            input_len = enc["input_ids"].shape[1]
            decoded = tokenizer.batch_decode(
                generated[:, input_len:], skip_special_tokens=True
            )
            with open(raw_path, "a", encoding="utf-8") as f:
                for i, text in zip(idx, decoded):
                    text = text.strip()
                    f.write(json.dumps({"key": rows[i]["key"], "response": text},
                                       ensure_ascii=False) + "\n")
                    done[rows[i]["key"]] = text
            print(f"[ifeval] {len(done)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
        outs = [done[r["key"]] for r in rows]

    from instruction_following_eval import evaluation_lib as EL

    p2r = {row["prompt"]: out for row, out in zip(rows, outs)}
    p2r_clean = {row["prompt"]: strip_ssot(out) for row, out in zip(rows, outs)}
    inputs = [
        EL.InputExample(
            key=row["key"], instruction_id_list=row["instruction_id_list"],
            prompt=row["prompt"], kwargs=row["kwargs"],
        )
        for row in rows
    ]
    strict = [EL.test_instruction_following_strict(ex, p2r) for ex in inputs]
    loose = [EL.test_instruction_following_loose(ex, p2r) for ex in inputs]
    strict_c = [EL.test_instruction_following_strict(ex, p2r_clean) for ex in inputs]
    loose_c = [EL.test_instruction_following_loose(ex, p2r_clean) for ex in inputs]

    def prompt_acc(results):
        return sum(1 for x in results if x.follow_all_instructions) / len(results)

    def inst_acc(results):
        total = sum(len(x.follow_instruction_list) for x in results)
        return sum(sum(x.follow_instruction_list) for x in results) / total

    summary = {
        "arm": args.arm, "prompt_mode": args.prompt_mode, "n": len(rows),
        "gen_sec": None,
        "prompt_acc_strict": round(prompt_acc(strict), 4),
        "prompt_acc_loose": round(prompt_acc(loose), 4),
        "inst_acc_strict": round(inst_acc(strict), 4),
        "inst_acc_loose": round(inst_acc(loose), 4),
        "avg_resp_chars": round(sum(len(o) for o in outs) / len(outs), 1),
        "clean_prompt_acc_strict": round(prompt_acc(strict_c), 4),
        "clean_prompt_acc_loose": round(prompt_acc(loose_c), 4),
        "clean_inst_acc_strict": round(inst_acc(strict_c), 4),
        "clean_inst_acc_loose": round(inst_acc(loose_c), 4),
    }
    with open(os.path.join(args.out, "responses.jsonl"), "w", encoding="utf-8") as f:
        for row, out, s, l, sc, lc in zip(rows, outs, strict, loose, strict_c, loose_c):
            f.write(json.dumps({
                "key": row["key"], "response": out,
                "strict": s.follow_instruction_list, "loose": l.follow_instruction_list,
                "clean_strict": sc.follow_instruction_list,
                "clean_loose": lc.follow_instruction_list,
                "ids": row["instruction_id_list"],
            }, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""ProtoQA coverage generation with SMD (Max Answers@3).

The ProtoQA split is expected as a parquet file with columns ``question`` and
``answer-clusters`` (each cluster contains an ``answers`` list). Set ``--data``
to the local path, e.g. the ProtoQA dev parquet.

Example:
    python scripts/run_protoqa.py \\
        --model Qwen/Qwen3-8B-Instruct --arm smd --scs v2 --theta 0.5 \\
        --k 3 --max_new_tokens 128 --data data/protoqa/val.parquet \\
        --out runs/protoqa-qwen3-8b-smd
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smd import (
    KEYLESS_SYSTEM,
    SMDContrast,
    build_chat_prompt,
    build_negative_prompt,
    generate_key,
    load_model_and_tokenizer,
    make_scs_prompt,
)

HEAD = (
    "Answer the following question with one short, specific phrase. "
    "Do not explain. Finish with \"The answer is <answer>\"."
)


def protoqa_prompt(tokenizer, question, system=None, enable_thinking=False):
    user = f"{HEAD}\n\nQuestion: {question}"
    return build_chat_prompt(tokenizer, user, system, enable_thinking)


def norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"^(the answer is|answer:)\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,;:!?\"'()[]")
    s = re.sub(r"^(a|an|the)\s+", "", s)
    return s


def extract_answer(text: str) -> str:
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S | re.I)
    if m:
        return m[-1].strip()
    m = re.findall(r"answer\s+is[:\s]*(.+)$", text, re.S | re.I)
    if m:
        return m[-1].split("\n")[0].strip()
    return text.strip().split("\n")[0]


def match_cluster(pred: str, cluster_strings) -> bool:
    p = norm(pred)
    if not p:
        return False
    for s in cluster_strings:
        s = norm(s)
        if not s:
            continue
        if p == s:
            return True
        if re.fullmatch(r"[\d.]+", s):
            if re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d.])", p):
                return True
            continue
        if re.fullmatch(r"[\d.]+", p):
            continue
        if len(p) >= 3 and len(s) >= 3 and (p in s or s in p):
            return True
    return False


def parse_args():
    ap = argparse.ArgumentParser(description="ProtoQA coverage generation with SMD")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", required=True, help="Path to ProtoQA dev parquet")
    ap.add_argument("--arm", choices=["aligned", "smd"], default="smd")
    ap.add_argument("--scs", choices=["v2", "lite", "none"], default="v2",
                    help="v2=explicit SCS key; lite=keyless fallback; none=-SCS")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--alpha_fixed", type=float, default=None)
    ap.add_argument("--self_repeat_n", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--enable_thinking", choices=["auto", "off"], default="off")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--attn", default=os.environ.get("SMD_ATTN", "sdpa"))
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    model, tok = load_model_and_tokenizer(
        a.model, device=a.device, dtype=a.dtype, attn_implementation=a.attn
    )
    enable_thinking = a.enable_thinking != "off"

    df = pd.read_parquet(a.data)
    if a.limit:
        df = df.iloc[a.offset:a.offset + a.limit].reset_index(drop=True)
    questions = [str(q) for q in df["question"]]
    clusters = []
    for ac in df["answer-clusters"]:
        if isinstance(ac, dict):
            clusters.append([list(map(str, c)) for c in ac["answers"]])
        else:
            clusters.append([])
    n = len(questions)
    print(f"[protoqa] {n} questions | arm={a.arm} scs={a.scs} theta={a.theta} k={a.k}",
          flush=True)

    def system_for(it, idx):
        if a.arm != "smd" or it == 0 or a.scs == "none":
            return None
        if a.scs == "lite":
            return KEYLESS_SYSTEM
        return make_scs_prompt(generate_key(a.seed, it, idx))

    state_path = os.path.join(a.out, "gen_state.jsonl")
    done = {}
    if a.resume and os.path.exists(state_path):
        for line in open(state_path, encoding="utf-8"):
            r = json.loads(line)
            done[(r["idx"], r["it"])] = r["text"]
        print(f"[protoqa] resume: {len(done)} generations loaded", flush=True)

    sf = open(state_path, "a", encoding="utf-8")
    t0 = time.time()
    new_count = 0
    for i, q in enumerate(questions):
        gidx = a.offset + i
        outs = []
        for it in range(a.k):
            if (gidx, it) in done:
                outs.append(done[(gidx, it)])
                continue
            torch.manual_seed(a.seed + it)
            if a.arm == "aligned" or it == 0:
                prompt = protoqa_prompt(tok, q, None, enable_thinking)
                extra = {}
            else:
                prompt = protoqa_prompt(tok, q, system_for(it, gidx), enable_thinking)
                history = "\n\n".join(outs)
                neg_prompt = protoqa_prompt(
                    tok, build_negative_prompt(q, history), None, enable_thinking
                )
                enc_p = tok(prompt, return_tensors="pt").to(a.device)
                neg_enc = tok(neg_prompt, return_tensors="pt").to(a.device)
                plen = enc_p["input_ids"].shape[1]
                proc = [SMDContrast(
                    model, neg_enc["input_ids"], neg_enc["attention_mask"],
                    a.theta, a.tau, prompt_len=plen, alpha_fixed=a.alpha_fixed,
                )]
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
                kw.update(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k)
            with torch.inference_mode():
                gen = model.generate(**enc, **kw)
            text = tok.decode(
                gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True
            ).strip()
            outs.append(text)
            procs = extra.get("logits_processor")
            alpha_mean = (sum(procs[0].alphas) / len(procs[0].alphas)) if procs and procs[0].alphas else 0.0
            sf.write(json.dumps({
                "idx": gidx, "it": it, "text": text, "alpha_mean": alpha_mean,
            }, ensure_ascii=False) + "\n")
            sf.flush()
            done[(gidx, it)] = text
            new_count += 1
        if (i + 1) % 20 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (n - i - 1) / 60
            print(f"[protoqa] {i + 1}/{n} ({elapsed / 60:.1f} min, eta {eta:.0f} min)",
                  flush=True)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    sf.close()

    answers = [[extract_answer(done[(a.offset + i, it)]) for it in range(a.k)]
               for i in range(n)]
    cov, hit = [], []
    for i in range(n):
        got = set()
        for ans in answers[i]:
            for ci, cl in enumerate(clusters[i]):
                if match_cluster(ans, cl):
                    got.add(ci)
        cov.append(len(got))
        hit.append(sum(
            1 for ans in answers[i]
            if any(match_cluster(ans, cl) for cl in clusters[i])
        ))

    summary = {
        "arm": a.arm, "scs": a.scs, "n": n, "k": a.k, "offset": a.offset,
        "theta": a.theta, "tau": a.tau, "alpha_fixed": a.alpha_fixed,
        "max_answers@k": round(sum(cov) / len(cov), 4),
        "coverage_norm": round(sum(min(c, a.k) for c in cov) / (len(cov) * a.k), 4),
        "valid_rate": round(sum(hit) / (len(hit) * a.k), 4),
        "clusters_per_q": round(sum(len(c) for c in clusters) / len(clusters), 2),
        "model": a.model, "max_new_tokens": a.max_new_tokens, "seed": a.seed,
        "new_generations": new_count,
    }
    with open(os.path.join(a.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for i, q in enumerate(questions):
            f.write(json.dumps({
                "id": str(df["id"][i]), "question": q, "answers": answers[i],
                "clusters_hit": cov[i], "n_clusters": len(clusters[i]),
            }, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

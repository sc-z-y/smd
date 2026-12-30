#!/usr/bin/env python
"""NoveltyBench-Curated prompt-only generation with an OpenAI-compatible API.

Arms:
  baseline : user prompt only
  key      : SMD SCS prompt with a host-side key (key not shown in output)

Requires OPENAI_API_KEY and optionally OPENAI_BASE_URL.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smd import generate_key, make_scs_prompt


def make_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY before running this script.")
    base_url = os.environ.get("OPENAI_BASE_URL")
    return OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)


def main():
    ap = argparse.ArgumentParser(description="API-based NoveltyBench generation")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", choices=["baseline", "key"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default="yimingzhang/novelty-bench")
    ap.add_argument("--split", default="curated")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    client = make_client()
    ds = load_dataset(a.dataset, split=a.split)
    prompts = [(str(row["prompt"]), i) for i, row in enumerate(ds)][:a.n]
    print(f"[api-nb] {a.model} arm={a.arm} n={len(prompts)} k={a.k}", flush=True)

    out_path = os.path.join(a.out, "generations.jsonl")
    done_ids = set()
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                done_ids.add(json.loads(line)["idx"])
            except Exception:
                pass
        prompts = [p for p in prompts if p[1] not in done_ids]
        print(f"[api-nb] resume: {len(done_ids)} done, {len(prompts)} left", flush=True)

    lock = threading.Lock()
    stats = []
    t0 = time.time()

    def call(messages, idx, it):
        last = None
        for attempt in range(8):
            try:
                kw = dict(model=a.model, messages=messages, max_tokens=a.max_tokens)
                if it == 0:
                    kw["temperature"] = 0.0
                else:
                    kw.update(temperature=a.temperature, top_p=1.0)
                resp = client.chat.completions.create(**kw)
                text = (resp.choices[0].message.content or "").strip()
                if not text:
                    raise ValueError("empty content")
                usage = resp.usage
                return text, {
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                    "finish_reason": getattr(resp.choices[0], "finish_reason", None),
                }
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(3 * (attempt + 1))
        print(f"[api-nb] WARN failed idx={idx} it={it}: {str(last)[:80]}", flush=True)
        return "", {"prompt_tokens": None, "completion_tokens": None, "error": str(last)[:120]}

    def one(item):
        question, idx = item
        gens = []
        for it in range(a.k):
            if a.arm == "baseline":
                messages = [{"role": "user", "content": question}]
            else:
                key = generate_key(a.seed, it, idx)
                messages = [
                    {"role": "system", "content": make_scs_prompt(key)},
                    {"role": "user", "content": question},
                ]
            text, usage = call(messages, idx, it)
            gens.append(text)
            usage.update(model=a.model, arm=a.arm, idx=idx, it=it)
            with lock:
                stats.append(usage)
        rec = {"id": f"curated-{idx}", "idx": idx, "prompt": question,
               "generations": gens, "model": a.model, "config": a.arm}
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futures = [ex.submit(one, item) for item in prompts]
        done = 0
        for future in futures:
            future.result()
            done += 1
            if done % 10 == 0:
                print(f"[api-nb] {done}/{len(prompts)} ({time.time() - t0:.0f}s)", flush=True)

    with open(os.path.join(a.out, "api_stats.jsonl"), "w", encoding="utf-8") as f:
        for row in stats:
            f.write(json.dumps(row) + "\n")
    print(f"[api-nb] DONE {a.model}/{a.arm} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

# Seeded Margin Decoding (SMD)

Code for **Seeded Margin Decoding (SMD)**, a training-free decoding method for
quality-preserving semantic diversity. SMD separates two decisions:

- **SCS (Seeded Candidate Selection)**: a host-side deterministic key is
  injected into a short system prompt to encourage a non-modal valid answer.
  The key is never emitted in the answer.
- **GEC (Gated Echo Contrast)**: Echo Contrast (EC) subtracts a replication
  direction built from earlier answers; a Confidence-Margin Gate (CMG) sets the
  per-token weight from the gap between the negative and anchor streams.

At decoding step `t`, with anchor logits `z_a`, negative-stream logits `z_n`,
dose `theta`, and scale `tau`:

```text
margin_t = max(z_n) - max(z_a)
alpha_t  = theta * sigmoid(margin_t / tau)
z_final  = z_a - alpha_t * (z_n - z_a)
```

The first sample uses plain greedy decoding; later samples use the SCS prompt
and GEC against the answers already generated for the prompt. The default and
paper setting is `tau = 1.0`, with `theta = 0.75` for Qwen3-8B and `theta = 0.5`
for the other models. For models that echo the key, SMD uses a keyless fallback
prompt (`--prompt_mode keyless`).

## Repository layout

```text
smd/
├── smd/
│   ├── prompts.py        # SCS / keyless prompts, deterministic key, negative prompt
│   ├── decoding.py       # SMDContrast (EC + CMG) and optional SelfRepeatLock
│   └── utils.py          # model/tokenizer loading and chat template helper
├── scripts/
│   ├── run_noveltybench.py     # main NoveltyBench-Curated generation
│   ├── run_protoqa.py          # ProtoQA coverage generation (Max Answers@3)
│   ├── run_ifeval.py           # IFEval generation + official strict/loose evaluation
│   └── run_api_noveltybench.py # prompt-only generation via OpenAI-compatible API
├── evaluation/
│   └── instruction_following_eval/  # vendored Google IFEval evaluation code
├── tests/
│   └── test_smd.py
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Datasets are not bundled in this repository.

- **NoveltyBench-Curated** is loaded from Hugging Face via
  `datasets.load_dataset("yimingzhang/novelty-bench", split="curated")`.
- **ProtoQA** expects a parquet split with `question` and `answer-clusters`
  columns; pass it with `--data /path/to/val.parquet`.
- **IFEval** expects the official input JSONL with `key`, `prompt`,
  `instruction_id_list`, and `kwargs` fields; pass it with `--data`.

## Quick start

### NoveltyBench-Curated

Main SCS recipe (Qwen3-8B uses `theta=0.75`; other models use `0.5`):

```bash
python scripts/run_noveltybench.py \
  --model Qwen/Qwen3-8B \
  --out runs/qwen3-8b-smd \
  --mode smd --prompt_mode scs \
  --k 10 --max_examples 100 --theta 0.75 --seed 42
```

Keyless fallback (e.g., Qwen3.5 models):

```bash
python scripts/run_noveltybench.py \
  --model Qwen/Qwen3.5-4B \
  --out runs/qwen3.5-4b-smd \
  --mode smd --prompt_mode keyless \
  --k 10 --max_examples 100 --theta 0.5 --seed 42
```

Aligned baseline:

```bash
python scripts/run_noveltybench.py \
  --model Qwen/Qwen3-8B \
  --out runs/qwen3-8b-aligned \
  --mode aligned --k 10 --max_examples 100 --seed 42
```

Outputs in `--out`:

- `generations.jsonl`: `{idx, prompt, generations, model, config}`
- `gen_stats.jsonl`: `{prompt_idx, iter, alpha_mean}`

Use `--theta 0` (or omit the contrast by running `--mode aligned`) for the
`−GEC` control, and `--prompt_mode none` for the `−SCS` control. `--no_contrast`
gives a prompt-only run. Use the official NoveltyBench partition/quality
evaluation to compute `D` and `Q` from `generations.jsonl`.

### ProtoQA

```bash
python scripts/run_protoqa.py \
  --model Qwen/Qwen3-8B-Instruct \
  --data /path/to/protoqa/val.parquet \
  --out runs/protoqa-qwen3-8b-smd \
  --arm smd --scs v2 --k 3 --theta 0.5 --max_new_tokens 128
```

Outputs `predictions.jsonl` and `summary.json` with `max_answers@k` and
`valid_rate`. Use `--arm aligned` for the baseline and `--scs lite` for the
keyless fallback.

### IFEval

```bash
python scripts/run_ifeval.py \
  --model Qwen/Qwen3-8B-Instruct \
  --data /path/to/ifeval_input_data.jsonl \
  --out runs/ifeval-qwen3-8b-smd \
  --arm smd --prompt_mode scs --batch_size 4 --max_new_tokens 1280
```

Outputs `responses_raw.jsonl`, `responses.jsonl`, and `summary.json` with
official prompt-level and instruction-level strict/loose accuracy. Use
`--arm aligned` for the baseline and `--prompt_mode keyless` for the fallback.

### Closed-model prompt-only API

Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` for an
OpenAI-compatible endpoint):

```bash
python scripts/run_api_noveltybench.py \
  --model your-model --arm key --out runs/api-key \
  --n 100 --k 10 --concurrency 8
```

Use `--arm baseline` for the prompt-only baseline.

## Shared generation settings

- `k=10` prompts, first sample greedy, samples `2..k` drawn with `T=1.0`,
  `top_k=50`, `top_p=1.0`, `max_new_tokens=512` for NoveltyBench.
- Sample seed: `torch.manual_seed(seed + sample_idx)`.
- Sample key: deterministic 8-character string from
  `a-z` without `l/o` plus `2-9`, derived from
  `(seed * 1000003 + sample_idx * 1009 + prompt_idx) & 0x7FFFFFFF`.
- `SelfRepeatLock` is an optional n-gram repetition guard (`--self_repeat_n`),
  disabled by default.
- `--alpha_fixed` can be used to disable the Confidence-Margin Gate.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Acknowledgments

The evaluation utilities and task protocols build on NoveltyBench, ProtoQA, and
the official Google IFEval evaluation code (Apache License 2.0 headers
retained under `evaluation/instruction_following_eval/`). The IFEval evaluator
is redistributed for convenience.

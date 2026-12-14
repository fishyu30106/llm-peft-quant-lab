# Reproducing the experiments

This guide covers everything needed to rerun the experiments from scratch: the hardware and software stack, the deterministic GSM8K split and its SHA256 checks, the five-stage `src/run_suite.py` pipeline, the equivalent single-script commands, and the CPU-only analysis and test steps.

After a complete run you should see the same coverage line at the top of `reports/generated/summary_tables.md` as the published one: `training 3/3, GSM8K 12/12, perplexity 11/12, inference bench 8/12`.

## Contents

1. [What gets produced](#1-what-gets-produced)
2. [Hardware and software stack](#2-hardware-and-software-stack)
3. [Install](#3-install)
4. [Dataset and zero-leakage split](#4-dataset-and-zero-leakage-split)
5. [The five-stage pipeline](#5-the-five-stage-pipeline)
6. [Single-script commands](#6-single-script-commands)
7. [Local CPU analysis and tests](#7-local-cpu-analysis-and-tests)
8. [Acceptance checklist](#8-acceptance-checklist)
9. [Known pitfalls](#9-known-pitfalls)

## 1. What gets produced

| Stage | Jobs | Artifacts under `results/` |
|---|---|---|
| `baselines` | Base model, 0-shot and 4-shot GSM8K; base WikiText-2 perplexity | `eval_gsm8k/base_bf16_*_metrics.json`, `eval_ppl/base_bf16_ppl.json` |
| `train` | LoRA r=16, QLoRA r=16 (NF4-DQ), LoRA r=8 | `train/<exp>/adapter/`, `train/<exp>/train_summary.json` |
| `eval_quant` | 10 GSM8K evaluations of the fine-tuned and quantized models | `eval_gsm8k/<exp>_metrics.json`, `<exp>_preds.jsonl` |
| `ppl` | 10 WikiText-2 perplexity evaluations | `eval_ppl/<exp>_ppl.json` |
| `bench` | 8 prefill/decode benchmark configurations | `bench/<exp>_bench.json` |

Every job also writes a log with its exact command line to `results/logs/`. `src/analyze_and_plot.py` then turns these artifacts into `reports/generated/summary_tables.md`, `summary_metrics.json`, `error_analysis.json`, `bad_cases.md` and the six figures.

## 2. Hardware and software stack

The recorded run used Google Colab Pro with one GPU. The versions below are the ones captured in the `env_info` blocks of the result files.

| Component | Recorded value |
|---|---|
| GPU | 1 × NVIDIA L4, compute capability SM 8.9 (Ada Lovelace) |
| GPU memory reported at runtime | 22,563.1 MiB |
| NVIDIA driver | 580.82.07 |
| Python | 3.13.16 |
| PyTorch | 2.14.1+cu130 (CUDA 13.0) |
| `transformers` | 5.24.0 |
| `peft` | 0.22.0 |
| `bitsandbytes` | 0.50.2 |
| `accelerate` | 1.16.0 |
| `datasets` | 4.8.5 |
| `trl` | 1.19.0 (present in the image, never imported) |

The package itself requires Python 3.10 or later and CI runs on 3.12 and 3.13. The numbers in the report were measured with the stack in the table; other versions may differ.

The recorded environment does not include a git commit SHA, the operating system and kernel version, a full `pip freeze`, or a complete `nvidia-smi` dump. For a bit-level rerun, capture those four yourself before starting.

## 3. Install

```bash
git clone https://github.com/fishyu30106/llm-peft-quant-lab.git
cd llm-peft-quant-lab

pip install -e ".[gpu,dev]"   # training, evaluation and benchmarking plus pytest and ruff
```

`.[gpu]` installs `torch>=2.14`, `transformers>=5.24`, `peft>=0.22`, `accelerate>=1.16`, `bitsandbytes>=0.50` and `datasets>=4.8`. `pip install -e .` alone gives the CPU-only core (NumPy, SciPy, Matplotlib), which is enough for data preparation, statistics, plotting and the test suite.

To pin the reference stack exactly:

```bash
pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install transformers==5.24.0 peft==0.22.0 bitsandbytes==0.50.2 accelerate==1.16.0 datasets==4.8.5
```

## 4. Dataset and zero-leakage split

### 4.1 Split definition

| Item | Value |
|---|---|
| Source | `openai/gsm8k`, config `main` (7,473 train, 1,319 test) |
| Train / validation / test | 6,973 / 500 / 1,319 |
| Seed | 42 |
| Strategy | `random.Random(seed).shuffle(train_indices)`; the first 500 shuffled indices become the validation split, the rest the training split. The official test split is copied unchanged. |
| Overlap check | Questions are normalized with NFKC, lowercased and whitespace-collapsed, then hashed. All pairwise overlaps between splits are 0, and the 4 few-shot exemplars overlap the test set in 0 questions. |
| Perplexity data | `Salesforce/wikitext`, config `wikitext-2-raw-v1`, test split |

The test split is never used for training, validation, prompt selection or few-shot exemplars. Both fine-tuning and evaluation use the same prompt template, `Question: {question}\nLet's solve this step by step.\nAnswer:\n`, and every answer ends with `#### <number>`.

### 4.2 Rebuild the split

The repository ships only `data/split_manifest.json`. The three JSONL files are rebuilt from the official dataset, and the rebuild is idempotent: if the manifest matches, the existing files are reused.

```bash
python -c "from src.data_utils import prepare_gsm8k_splits; prepare_gsm8k_splits('data', seed=42, val_size=500)"
```

### 4.3 Check the digests

```bash
make verify-data
# same as: python -m src.data_utils --data_dir data --results_dir results
```

This recomputes every digest in the manifest, asserts zero overlap between splits, and checks the 12 prediction files against the test question digest. A clean run ends with `VERIFY_DATA_OK`. Pass `--results_dir ''` to check the splits alone.

To check the files by hand:

```bash
shasum -a 256 data/train.jsonl data/val.jsonl data/test.jsonl
```

| Split | Rows | File SHA256 |
|---|---|---|
| train | 6,973 | `56596492102dd15fa55ffff20b0f3ee0fb796cc54336594f73e4ec98967f017b` |
| val | 500 | `47fb7508120ee3aea460c46091d0600bac3a9eb3028898e9cfb35e14be694a4f` |
| test | 1,319 | `752adc99f23132275139f1f7be57126b08735a55daf0c56859ee6df70abafbac` |

Each split also has an order-independent digest of its normalized questions:

| Split | Question SHA256 |
|---|---|
| train | `eefd2aba0604f7d86dad3111dbddb3df74297bb4441fa3891492fe77cfbaeaa9` |
| val | `31acb9bd748d2b784a2e00ec9ab0640859e4a757fbc2dbe6049c8ae2d308ef84` |
| test | `d95d74ef031ea6ac88a8828e0857c1b83e69c05dd628c3ddce378a67dcc4a487` |

The file digest depends on the exact bytes that `datasets` downloads, so it can change if the upstream data changes. The question digest identifies the evaluation set itself; treat the test digest as the one that must match.

## 5. The five-stage pipeline

`src/run_suite.py` runs the stages in order and skips any job whose output already exists, so it is safe to rerun a stage after an interruption.

```bash
python src/run_suite.py --stage all            # baselines -> train -> eval_quant -> ppl -> bench

python src/run_suite.py --stage baselines      # or run stages individually
python src/run_suite.py --stage train
python src/run_suite.py --stage eval_quant
python src/run_suite.py --stage ppl
python src/run_suite.py --stage bench
```

| Flag | Default | Purpose |
|---|---|---|
| `--work_dir` | `/content/drive/MyDrive/llm-peft-quant-lab` | Repository checkout and output location |
| `--local_cache_dir` | `/content/hf_cache` | Hugging Face cache, exported as `HF_HOME` |
| `--local_merged_dir` | `/content/merged_models` | Location of the merged BF16 checkpoint |
| `--model_id` | `Qwen/Qwen2.5-3B` | Base model |
| `--seed` | 42 | Training seed |

Outside Colab, pass `--work_dir`, `--local_cache_dir` and `--local_merged_dir` for your machine. The script changes into `--work_dir`, so run it from the repository root with that flag pointing at the checkout.

### 5.1 What each stage does

**`baselines`** evaluates the base model in BF16 on the test split with greedy decoding and a 384-token budget: 0-shot at batch size 48, 4-shot at batch size 32, then the WikiText-2 perplexity.

**`train`** runs the three fine-tuning jobs with identical hyperparameters apart from the method:

| Job | Method | r | alpha | Optimizer |
|---|---|---|---|---|
| `lora_r16_bf16` | LoRA | 16 | 32 | `adamw_torch` |
| `qlora_r16_nf4dq` | QLoRA (NF4 + double quantization, BF16 compute) | 16 | 32 | `paged_adamw_8bit` |
| `lora_r8_bf16` | LoRA | 8 | 16 | `adamw_torch` |

All three use dropout 0.05, one epoch, per-device batch size 8 with gradient accumulation 2 (436 optimizer steps), learning rate 2e-4, `max_length` 512, evaluation every 100 steps and gradient checkpointing. The loss covers answer tokens only. Each job saves its adapter to `results/train/<exp>/adapter/`; intermediate `checkpoint-*` directories are removed afterwards.

**`eval_quant`** first merges the `lora_r16_bf16` adapter into the BF16 base on CPU and saves the checkpoint to `--local_merged_dir`, then runs the ten evaluations below. Merging into quantized weights is not defined, so the quantized cells are produced by loading the merged checkpoint at the requested precision, and the QLoRA adapter is evaluated unmerged.

| Job | Weights evaluated | Adapter | Batch size |
|---|---|---|---|
| `lora_r16_bf16_merged` | Merged BF16 checkpoint (reference) | merged | 48 |
| `lora_r16_bf16_unmerged` | BF16 base | r16, unmerged | 48 |
| `lora_r16_fp16_merged` | Merged checkpoint loaded in FP16 | merged | 48 |
| `lora_r8_bf16_merged` | BF16 base | r8, merged at load time | 48 |
| `qlora_r16_nf4dq` | Base in NF4-DQ | QLoRA r16, unmerged | 32 |
| `lora_r16_int8_t6` | Merged checkpoint, INT8 with outlier threshold 6.0 | merged | 32 |
| `lora_r16_int8_t0` | Merged checkpoint, INT8 with threshold 0.0 | merged | 32 |
| `lora_r16_int4_nf4_dq` | Merged checkpoint, NF4 + double quantization | merged | 32 |
| `lora_r16_int4_nf4` | Merged checkpoint, NF4 | merged | 32 |
| `lora_r16_int4_fp4` | Merged checkpoint, FP4 | merged | 32 |

**`ppl`** computes WikiText-2 perplexity with a 1024-token window and stride 512 for the base model and nine fine-tuned or quantized configurations. `lora_r16_bf16_unmerged` is not part of this stage, which is why coverage reads 11/12.

**`bench`** measures the eight serving configurations with CUDA events: prefill at 128, 512 and 1024 tokens, and decode with 256-token prompts generating 128 tokens at batch sizes 1, 4, 8 and 16, after 2 warm-up iterations and over 5 timed iterations.

### 5.2 Storage layout on Colab

The default paths keep large files off Google Drive:

| Location | Holds |
|---|---|
| `/content/hf_cache` | Model and dataset cache |
| `/content/merged_models/` | Merged BF16 checkpoint, rebuilt automatically if the VM restarts |
| `/content/drive/MyDrive/llm-peft-quant-lab` | Code, data splits, adapters, results and logs |

With this layout Drive holds about 335 MB and the results bundle about 9.2 MB. The training stage is the longest: about 35 minutes for each LoRA run and 52 minutes for QLoRA on an L4, so it is the stage most likely to span sessions.

## 6. Single-script commands

These mirror the commands `run_suite.py` dispatches, with the Colab paths replaced by their local equivalents. Run them from the repository root. The suite also adds a checkpoint-recovery flag to every training and evaluation job so that an interrupted run continues from its latest `checkpoint-*` directory; `python src/train_peft.py --help` lists it.

### 6.1 Smoke test

```bash
python src/train_peft.py --method lora --exp_name lora_smoke \
    --data_dir data --output_dir results/train/lora_smoke \
    --max_steps 5 --max_train_samples 64 --max_val_samples 32
```

### 6.2 Training

```bash
# LoRA r=16
python src/train_peft.py --method lora --model_id Qwen/Qwen2.5-3B \
  --data_dir data --output_dir results/train/lora_r16_bf16 --exp_name lora_r16_bf16 \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
  --epochs 1.0 --batch_size 8 --grad_accum 2 --lr 2e-4 --max_length 512 \
  --seed 42 --eval_steps 100 --save_steps 200 --logging_steps 20 \
  --optim adamw_torch
# QLoRA r=16
python src/train_peft.py --method qlora --model_id Qwen/Qwen2.5-3B \
  --data_dir data --output_dir results/train/qlora_r16_nf4dq --exp_name qlora_r16_nf4dq \
  --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
  --epochs 1.0 --batch_size 8 --grad_accum 2 --lr 2e-4 --max_length 512 \
  --seed 42 --eval_steps 100 --save_steps 200 --logging_steps 20 \
  --optim paged_adamw_8bit
# LoRA r=8
python src/train_peft.py --method lora --model_id Qwen/Qwen2.5-3B \
  --data_dir data --output_dir results/train/lora_r8_bf16 --exp_name lora_r8_bf16 \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0.05 \
  --epochs 1.0 --batch_size 8 --grad_accum 2 --lr 2e-4 --max_length 512 \
  --seed 42 --eval_steps 100 --save_steps 200 --logging_steps 20 \
  --optim adamw_torch```

### 6.3 Merging the reference checkpoint

```bash
python examples/merge_adapter.py \
  --adapter_path results/train/lora_r16_bf16/adapter \
  --output_dir merged_models/lora_r16_bf16
```

This runs on CPU. `--merge_adapter` on `src/eval_gsm8k.py`, `src/eval_ppl.py` and `src/bench_inference.py` merges on the GPU at load time instead.

### 6.4 GSM8K evaluation

```bash
# Base model
python src/eval_gsm8k.py --model_id Qwen/Qwen2.5-3B --precision bf16 \
  --data_dir data --split test --batch_size 48 --max_new_tokens 384 \
  --output_dir results/eval_gsm8k --exp_name base_bf16_0shotpython src/eval_gsm8k.py --model_id Qwen/Qwen2.5-3B --precision bf16 \
  --data_dir data --split test --batch_size 32 --max_new_tokens 384 \
  --output_dir results/eval_gsm8k --exp_name base_bf16_4shot --few_shot
# Reference: merged BF16 checkpoint
python src/eval_gsm8k.py --model_id merged_models/lora_r16_bf16 --precision bf16 \
  --data_dir data --split test --batch_size 48 --max_new_tokens 384 \
  --output_dir results/eval_gsm8k --exp_name lora_r16_bf16_merged
# Quantized: INT8 with outlier threshold 6.0
python src/eval_gsm8k.py --model_id merged_models/lora_r16_bf16 --precision int8_t6 \
  --data_dir data --split test --batch_size 32 --max_new_tokens 384 \
  --output_dir results/eval_gsm8k --exp_name lora_r16_int8_t6```

`--precision` accepts `bf16`, `fp16`, `int8_t6`, `int8_t0`, `int4_nf4_dq`, `int4_nf4` and `int4_fp4`. Add `--adapter_path <dir>` to attach an adapter and `--merge_adapter` to merge it at load time. Each run writes one JSON line per test problem to `<exp_name>_preds.jsonl`.

### 6.5 Perplexity

```bash
python src/eval_ppl.py --model_id Qwen/Qwen2.5-3B --precision bf16 \
  --stride 512 --max_length 1024 --output_json results/eval_ppl/base_bf16_ppl.json
```

### 6.6 Benchmark

```bash
python src/bench_inference.py --model_id merged_models/lora_r16_bf16 \
  --precision bf16 --prefill_lens 128,512,1024 --decode_batches 1,4,8,16 \
  --decode_prompt_len 256 --decode_new_tokens 128 --warmup 2 --iters 5 \
  --output_json results/bench/lora_r16_bf16_merged_bench.json \
  --exp_name lora_r16_bf16_merged
```

## 7. Local CPU analysis and tests

None of the following needs a GPU.

```bash
python -m py_compile src/*.py          # sources byte-compile
ruff check src tests examples          # lint
pytest -v                              # test suite
make verify-data                       # split and prediction digests

python src/analyze_and_plot.py \
  --results_dir results --figures_dir figures --output_dir reports/generated
```

`make test`, `make lint`, `make analyze` and `make verify-data` are shortcuts for the same commands. `analyze_and_plot.py` reads only the files under `results/`, recomputes every statistic from the per-example predictions and regenerates the six figures; pass `--no_figures` to rebuild the tables alone.

`src/stats.py` implements the statistics in pure Python and NumPy: the exact McNemar test, the Tango score and Wald intervals for paired proportions, TOST, and the percentile bootstrap.

## 8. Acceptance checklist

After a full run, confirm each item against the published values in `reports/generated/summary_tables.md`.

- [ ] `make verify-data` prints `VERIFY_DATA_OK`, and the test question digest is `d95d74ef031ea6ac88a8828e0857c1b83e69c05dd628c3ddce378a67dcc4a487`.
- [ ] `pytest -v` passes and `ruff check src tests examples` reports no errors.
- [ ] The coverage line reads `training 3/3, GSM8K 12/12, perplexity 11/12, inference bench 8/12`.
- [ ] Each of the 12 files `results/eval_gsm8k/*_preds.jsonl` has 1,319 lines with unique indices `0..1318`.
- [ ] LoRA r=16: GSM8K EM 69.75%, WikiText-2 perplexity 7.70, peak training memory 13.65 GiB.
- [ ] INT8 (threshold 6.0): GSM8K EM 69.83%, McNemar p = 1.0000 against the reference.
- [ ] INT4 NF4-DQ: GSM8K EM 63.15%, McNemar p = 6.03e-07; INT4 FP4: 55.72%, p = 8.18e-22.
- [ ] Base model 4-shot: GSM8K EM 79.00%, McNemar p = 1.04e-13.
- [ ] `figures/fig1_training_curves.png` through `figures/fig6_adapter_merge_overhead.png` are regenerated.

Training and generation are seeded and greedy, so GSM8K scores should reproduce exactly on the same hardware and library versions. Different GPUs or library versions can change individual generations; compare confidence intervals and test verdicts rather than the second decimal.

## 9. Known pitfalls

**`warmup_ratio` is gone in `transformers` 5.24.** `src/train_peft.py` computes the warm-up length itself (3% of optimizer steps, about 13 of 436) and passes `warmup_steps`.

**Completion-only masking is implemented locally.** `src/sft_collator.py` builds the label mask by hand (prompt tokens set to −100, the end-of-sequence token kept as a supervised label) so the behavior does not depend on which `trl` version happens to be installed.

**INT8 models are loaded in FP16.** The bitsandbytes 8-bit kernels expect FP16 activations; loading a BF16 model would cast every layer on the way in. The FP16 control (`lora_r16_fp16_merged`) isolates that choice.

**Adapters cannot be merged into quantized weights.** Only BF16 and FP16 go through `merge_and_unload()`. The r=16 reference is merged on CPU and saved; r=8 is merged on the GPU when loaded. The two paths are numerically equivalent to within rounding.

**Evaluation batch size varies by precision.** 48 for BF16 and FP16, 32 for every quantized configuration and for the 4-shot baseline. Prompts are left-padded, so batch size can perturb individual generations.

**QLoRA also changes the optimizer.** Its run uses `paged_adamw_8bit`; the LoRA runs use `adamw_torch`.

**Reported generated-token counts are low by about 0.8%.** Qwen2.5 uses one token ID for both padding and end-of-sequence, so the counter excludes legitimate stop tokens. Exact match is unaffected.

**GB and GiB both appear in raw artifacts.** Training and perplexity files record weights in decimal GB; GSM8K and benchmark files record GiB. The published tables use GiB throughout; convert before comparing artifacts directly.

**Bandwidth in the published tables is recomputed.** `analyze_and_plot.py` derives it from weight bytes and a GQA-corrected KV-cache size (36 layers × 2 KV heads × 128 head dimensions × 2 bytes per token). The `estimated_effective_bandwidth_gbs` field written by older benchmark runs used the full hidden size for the cache and should not be quoted.

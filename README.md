# llm-peft-quant-lab

[![CI](https://github.com/fishyu30106/llm-peft-quant-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/fishyu30106/llm-peft-quant-lab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/fishyu30106/llm-peft-quant-lab/blob/main/pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C)](https://pytorch.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

**`llm-peft-quant-lab` is a reproducible study of parameter-efficient fine-tuning and low-bit quantization for a 3B language model (Built with Qwen).** It trains LoRA and QLoRA adapters for [`Qwen/Qwen2.5-3B`](https://huggingface.co/Qwen/Qwen2.5-3B) on GSM8K, scores a nine-cell quantization and deployment grid on all 1,319 GSM8K test problems with paired McNemar tests and TOST equivalence bounds, and profiles prefill and decode against a GQA-aware roofline on a single NVIDIA L4.

Every number below is produced by `src/analyze_and_plot.py` from the per-example predictions in `results/` and is published verbatim in [`reports/generated/summary_tables.md`](reports/generated/summary_tables.md).

[Key findings](#key-findings) · [Results](#results) · [Figures](#figures) · [Trained adapters](#trained-adapters) · [Quickstart](#quickstart) · [Reproduction](#reproduction) · [Repository structure](#repository-structure) · [Limitations](#limitations) · [License](#license) · [Citation](#citation)

## Key findings

All contrasts are against `lora_r16_bf16_merged` (BF16 LoRA, r = 16, merged) on the 1,319-problem GSM8K test set. Deltas are in percentage points (pp); p-values are two-sided exact McNemar tests on matched predictions.

- **INT8 with outlier decomposition and FP16 are statistically equivalent to BF16.** INT8 (threshold 6.0) scores 69.83% EM (95% CI 67.32–72.25) against 69.75% (67.25–72.18): Δ = +0.08 pp, p = 1.0000, TOST-equivalent within ±2 pp (p = 0.0285). FP16 merged: 69.90%, Δ = +0.15 pp, p = 0.9050, TOST-equivalent (p = 0.0028).
- **INT4 costs real accuracy, and in this grid the data type matters more than the bit width.** NF4-DQ: 63.15%, Δ = −6.60 pp (95% CI −9.17 to −4.05), p = 6.03e-07. NF4: 62.70%, Δ = −7.05 pp, p = 1.48e-07. FP4: 55.72%, Δ = −14.03 pp (−16.85 to −11.22), p = 8.18e-22. NF4 beats FP4 by +6.97 pp (4.06 to 9.89, p = 3.69e-06); double quantization shows no detectable accuracy cost (+0.45 pp, p = 0.6137).
- **QLoRA recovers most of what post-training INT4 loses.** The QLoRA adapter on an NF4-DQ base reaches 68.01% (65.50–70.51): +4.85 pp over post-training NF4-DQ of the merged LoRA model (95% CI 2.30 to 7.42, p = 0.0002), and −1.74 pp against BF16 LoRA (−4.09 to 0.60, p = 0.1614). It trains with 2.605 GiB of weights instead of 5.860 GiB and peaks at 11.35 GiB instead of 13.65 GiB.
- **Half the rank matched r = 16 within ±2 pp on this run.** LoRA r = 8 scores 70.05% (67.55–72.48) against 69.75% for r = 16: Δ = +0.30 pp (−1.48 to 2.10), p = 0.8013, TOST-equivalent within ±2 pp (p = 0.0316), with 14,966,784 trainable parameters instead of 29,933,568.
- **Smaller weights did not make decoding faster, consistent with kernel and dispatch limits rather than the memory bus.** Merged BF16 decodes at 41.60 ms/token (148.7 GB/s, 49.6% of the L4's nominal 300 GB/s). NF4-DQ moves 32.6% as many weight bytes yet takes 61.63 ms/token (32.8 GB/s, 10.9%); INT8 (threshold 6.0) takes 194.08 ms/token (17.6 GB/s, 5.9%). Leaving the adapter unmerged is 2.26× slower than merging it (94.01 vs 41.60 ms/token) for an equivalent model.

A 4-shot prompted base model scores higher than any fine-tuned variant, 79.00% (76.80–81.12), +9.25 pp over merged LoRA (p = 1.04e-13). This is not a clean prompting-versus-fine-tuning comparison; see [Limitations](#limitations).

## Results

Memory is in GiB (1024³ bytes). EM 95% CIs are percentile bootstrap intervals (10,000 resamples, seed 42). `N/A` marks the reference row itself or a configuration that was not benchmarked.

### Table 1 — PEFT training

| Model | Total params | Trainable params | Trainable % | Weight GiB | Pre-train GiB | Peak train VRAM GiB | Wall min | tok/s | Final train loss | Best eval loss | GSM8K EM % | WikiText-2 PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_r16_bf16 | 3,115,872,256 | 29,933,568 | 0.9607 | 5.860 | 5.75 | 13.65 | 34.88 | 648.0 | 0.2883 | 0.2795 | 69.75 | 7.70 |
| qlora_r16_nf4dq | 3,115,872,256 | 29,933,568 | 0.9607 | 2.605 | 2.50 | 11.35 | 51.88 | 435.6 | 0.3248 | 0.3138 | 68.01 | 8.06 |
| lora_r8_bf16 | 3,100,905,472 | 14,966,784 | 0.4827 | 5.804 | 5.75 | 13.48 | 34.90 | 647.6 | 0.2892 | 0.2810 | 70.05 | 7.69 |

### Table 2 — Quantization and deployment trade-off

| Model | GSM8K EM % | EM 95% CI | Delta vs BF16 merged | McNemar exact p | Strict #### EM % | Format % | WikiText-2 PPL | Weight GiB | Load VRAM GiB | Eval peak VRAM GiB | TTFT@512 ms | TPOT bs1 ms/tok | Throughput bs1 tok/s | Throughput bs16 tok/s | Eff BW bs1 GB/s | Eff BW % of L4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_bf16_0shot | 69.83 | [67.32, 72.33] | +0.08 pp | 1.0000 | 18.50 | 47.38 | 7.66 | 5.748 | 5.75 | 6.83 | N/A | N/A | N/A | N/A | N/A | N/A |
| base_bf16_4shot | 79.00 | [76.80, 81.12] | +9.25 pp | 1.04e-13 | 77.86 | 97.42 | 7.66 | 5.748 | 5.75 | 7.98 | N/A | N/A | N/A | N/A | N/A | N/A |
| lora_r16_bf16_merged | 69.75 | [67.25, 72.18] | N/A | N/A | 69.75 | 99.17 | 7.70 | 5.748 | 5.75 | 6.83 | 79.9 | 41.60 | 24.0 | 336.9 | 148.7 | 49.6 |
| lora_r16_bf16_unmerged | 70.51 | [68.01, 72.93] | +0.76 pp | 0.2820 | 70.51 | 98.79 | N/A | 5.859 | 5.86 | 7.61 | 126.8 | 94.01 | 10.6 | 155.8 | 67.1 | 22.4 |
| lora_r16_fp16_merged | 69.90 | [67.40, 72.33] | +0.15 pp | 0.9050 | 69.83 | 99.39 | 7.70 | 5.748 | 5.75 | 6.83 | 82.2 | 39.88 | 25.1 | 350.4 | 155.1 | 51.7 |
| lora_r8_bf16_merged | 70.05 | [67.55, 72.48] | +0.30 pp | 0.8013 | 70.05 | 99.32 | 7.69 | 5.748 | 5.76 | 6.83 | N/A | N/A | N/A | N/A | N/A | N/A |
| qlora_r16_nf4dq | 68.01 | [65.50, 70.51] | -1.74 pp | 0.1614 | 68.01 | 99.24 | 8.06 | 1.984 | 2.03 | 3.20 | 176.0 | 135.31 | 7.4 | 111.4 | 15.8 | 5.3 |
| lora_r16_int8_t6 | 69.83 | [67.32, 72.25] | +0.08 pp | 1.0000 | 69.83 | 99.24 | 7.76 | 3.164 | 3.17 | 4.04 | 262.0 | 194.08 | 5.2 | 74.7 | 17.6 | 5.9 |
| lora_r16_int8_t0 | 67.70 | [65.13, 70.20] | -2.05 pp | 0.0883 | 67.63 | 99.55 | 7.94 | 3.164 | 3.17 | 4.04 | 129.7 | 103.21 | 9.7 | 148.8 | 33.1 | 11.0 |
| lora_r16_int4_nf4_dq | 63.15 | [60.50, 65.73] | -6.60 pp | 6.03e-07 | 63.08 | 99.24 | 8.13 | 1.872 | 1.92 | 2.65 | 122.3 | 61.63 | 16.2 | 239.1 | 32.8 | 10.9 |
| lora_r16_int4_nf4 | 62.70 | [60.12, 65.28] | -7.05 pp | 1.48e-07 | 62.62 | 99.32 | 8.13 | 1.872 | 2.05 | 2.77 | N/A | N/A | N/A | N/A | N/A | N/A |
| lora_r16_int4_fp4 | 55.72 | [52.99, 58.38] | -14.03 pp | 8.18e-22 | 55.50 | 97.27 | 9.54 | 1.872 | 2.05 | 2.77 | 118.1 | 60.46 | 16.5 | 244.8 | 33.5 | 11.2 |

Latency columns: time to first token for a 512-token prompt, time per output token (TPOT) at batch size 1, and decode throughput at batch sizes 1 and 16. Effective bandwidth is decimal GB/s against the L4's nominal 300 GB/s, recomputed from weight bytes plus GQA KV-cache bytes.

### Table 3 — Key pairwise contrasts

Delta is EM(B) − EM(A). "A only" and "B only" count problems that exactly one model of the pair answered correctly. The CI is Tango's score interval.

| Contrast (B vs. A) | Delta pp | Delta 95% CI | Bootstrap 95% CI | A only | B only | McNemar exact p |
|---|---|---|---|---|---|---|
| Base 0-shot vs. BF16 merged | +0.08 | [-2.75, 2.90] | [-2.81, 2.88] | 179 | 180 | 1.0000 |
| Base 4-shot vs. BF16 merged | +9.25 | [6.86, 11.69] | [6.90, 11.68] | 76 | 198 | 1.04e-13 |
| BF16 unmerged vs. BF16 merged | +0.76 | [-0.50, 2.05] | [-0.45, 2.05] | 30 | 40 | 0.2820 |
| FP16 merged vs. BF16 merged | +0.15 | [-1.12, 1.43] | [-1.14, 1.44] | 34 | 36 | 0.9050 |
| LoRA r8 vs. BF16 merged | +0.30 | [-1.48, 2.10] | [-1.44, 2.05] | 69 | 73 | 0.8013 |
| QLoRA r16 vs. BF16 merged | -1.74 | [-4.09, 0.60] | [-4.09, 0.61] | 135 | 112 | 0.1614 |
| INT8 t6 vs. BF16 merged | +0.08 | [-1.91, 2.06] | [-1.90, 2.05] | 87 | 88 | 1.0000 |
| INT8 t0 vs. BF16 merged | -2.05 | [-4.33, 0.22] | [-4.32, 0.23] | 130 | 103 | 0.0883 |
| NF4-DQ vs. BF16 merged | -6.60 | [-9.17, -4.05] | [-9.17, -4.09] | 194 | 107 | 6.03e-07 |
| NF4 vs. BF16 merged | -7.05 | [-9.66, -4.46] | [-9.63, -4.47] | 202 | 109 | 1.48e-07 |
| FP4 vs. BF16 merged | -14.03 | [-16.85, -11.22] | [-16.83, -11.22] | 284 | 99 | 8.18e-22 |
| QLoRA r16 vs. NF4-DQ | +4.85 | [2.30, 7.42] | [2.27, 7.43] | 117 | 181 | 0.0002 |
| NF4 vs. FP4 | +6.97 | [4.06, 9.89] | [4.09, 9.78] | 149 | 241 | 3.69e-06 |
| NF4-DQ vs. NF4 | +0.45 | [-1.03, 1.96] | [-0.99, 1.90] | 46 | 52 | 0.6137 |
| INT8 t6 vs. INT8 t0 | +2.12 | [-0.13, 4.39] | [-0.08, 4.40] | 101 | 129 | 0.0748 |

### Table 4 — Equivalence tests (TOST)

`equivalent`: the 90% CI lies inside the margin. `inconclusive`: neither equivalence nor a difference was established.

| Contrast (B vs. A) | Margin | Delta pp | 90% CI | p(TOST) | Verdict |
|---|---|---|---|---|---|
| FP16 merged vs. BF16 merged | +/-2 pp | +0.15 | [-0.91, 1.22] | 0.0028 | equivalent |
| FP16 merged vs. BF16 merged | +/-2.5 pp | +0.15 | [-0.91, 1.22] | 0.0003 | equivalent |
| INT8 t6 vs. BF16 merged | +/-2 pp | +0.08 | [-1.58, 1.74] | 0.0285 | equivalent |
| INT8 t6 vs. BF16 merged | +/-2.5 pp | +0.08 | [-1.58, 1.74] | 0.0085 | equivalent |
| LoRA r8 vs. BF16 merged | +/-2 pp | +0.30 | [-1.19, 1.80] | 0.0316 | equivalent |
| LoRA r8 vs. BF16 merged | +/-2.5 pp | +0.30 | [-1.19, 1.80] | 0.0084 | equivalent |
| BF16 unmerged vs. BF16 merged | +/-2 pp | +0.76 | [-0.29, 1.83] | 0.0292 | equivalent |
| BF16 unmerged vs. BF16 merged | +/-2.5 pp | +0.76 | [-0.29, 1.83] | 0.0047 | equivalent |
| INT8 t0 vs. BF16 merged | +/-2 pp | -2.05 | [-3.96, -0.14] | 0.5162 | inconclusive |
| INT8 t0 vs. BF16 merged | +/-2.5 pp | -2.05 | [-3.96, -0.14] | 0.3477 | inconclusive |

## Figures

![Quantization Pareto frontier: GSM8K exact match against memory footprint for each quantized configuration](figures/fig3_quant_pareto_frontier.png)

![Roofline view of decode: latency, throughput and effective memory bandwidth per configuration](figures/fig4_roofline_latency_throughput.png)

| Figure | Contents |
|---|---|
| [fig1_training_curves.png](figures/fig1_training_curves.png) | Training and evaluation loss across optimizer steps for the three PEFT runs |
| [fig2_peft_vram_speed_tradeoff.png](figures/fig2_peft_vram_speed_tradeoff.png) | PEFT memory and throughput trade-off |
| [fig3_quant_pareto_frontier.png](figures/fig3_quant_pareto_frontier.png) | Accuracy versus memory Pareto frontier of the quantization grid |
| [fig4_roofline_latency_throughput.png](figures/fig4_roofline_latency_throughput.png) | Decode latency, throughput and effective bandwidth |
| [fig5_error_taxonomy_flips.png](figures/fig5_error_taxonomy_flips.png) | Error taxonomy and paired flips between configurations |
| [fig6_adapter_merge_overhead.png](figures/fig6_adapter_merge_overhead.png) | Serving overhead of merged versus unmerged adapters |

## Trained adapters

The adapters are published on the Hugging Face Hub. Weight files are excluded from this repository, so load the adapters by Hub name or download them locally.

| Adapter | Base model precision | Rank / alpha | Trainable params | GSM8K EM % | Size | `adapter_model.safetensors` SHA256 |
|---|---|---|---|---|---|---|
| [`qwen2.5-3b-gsm8k-lora-r16`](https://huggingface.co/fishyu30106/qwen2.5-3b-gsm8k-lora-r16) | BF16 | 16 / 32 | 29,933,568 | 69.75 | 114.25 MiB | `e364691c4248c8f9ed47e2aa0587e4298fafe51c52c2d7021ad62c0eaab3bcf9` |
| [`qwen2.5-3b-gsm8k-lora-r8`](https://huggingface.co/fishyu30106/qwen2.5-3b-gsm8k-lora-r8) | BF16 | 8 / 16 | 14,966,784 | 70.05 | 57.16 MiB | `592df7835ca2f0d184d42e49adc2c2509bf080c7784f5a9bef826f6f168f9b4b` |
| [`qwen2.5-3b-gsm8k-qlora-nf4-r16`](https://huggingface.co/fishyu30106/qwen2.5-3b-gsm8k-qlora-nf4-r16) | NF4 + double quantization | 16 / 32 | 29,933,568 | 68.01 | 114.25 MiB | `ee1a564db49e533c13b31c5fbc80f36feca9f75dc848df6f8127dd4b5a80ad98` |

```bash
pip install -e ".[gpu,dev]"

# LoRA r=16 on a BF16 base, adapter kept as separate layers
python examples/infer_lora.py \
    --adapter_path fishyu30106/qwen2.5-3b-gsm8k-lora-r16 \
    --question "A bakery bakes 12 trays of 9 muffins and sells 60. How many are left?" \
    --verbose

# Same adapter merged into the BF16 weights: identical math, no adapter overhead
python examples/infer_lora.py \
    --adapter_path fishyu30106/qwen2.5-3b-gsm8k-lora-r16 --merge \
    --question "Liam saves $7 every weekday and $12 on Saturday. He does not save on Sunday. How much does he save in 3 weeks?"

# QLoRA r=16 on an NF4 base that bitsandbytes quantizes at load time (needs a CUDA GPU)
python examples/infer_qlora.py \
    --adapter_path fishyu30106/qwen2.5-3b-gsm8k-qlora-nf4-r16 \
    --question "A train travels 84 km in 1.5 hours. At the same speed, how far in 4 hours?"
```

To serve the merged model with vLLM or SGLang, export a standalone BF16 checkpoint on CPU:

```bash
huggingface-cli download fishyu30106/qwen2.5-3b-gsm8k-lora-r16 --local-dir adapters/lora-r16
python examples/merge_adapter.py --adapter_path adapters/lora-r16 --output_dir merged_models/lora_r16_bf16
```

All three adapters were independently verified on an NVIDIA L4 (`torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `bitsandbytes 0.51.0`) on a 64-problem GSM8K smoke check (`bs=16`, `max_new_tokens=384`): all three loaded cleanly with 96.9%–100.0% format compliance, `lora-r16` and `lora-r8` completed GPU `merge_and_unload()` with 0 leftover LoRA modules and top-1 next-token agreement (`max_abs_logit_diff` 0.30 / 0.38 in BF16, 2.1× faster generation), and `qlora-nf4-r16` ran in 2.45 GiB peak VRAM.

## Quickstart

```bash
git clone https://github.com/fishyu30106/llm-peft-quant-lab.git
cd llm-peft-quant-lab

pip install -e ".[gpu,dev]"     # GPU stack and development tools
pip install -e .                # or: CPU-only core for data preparation, statistics and plotting

python -m src.data_utils --data_dir data --results_dir results   # verify splits and predictions
pytest -v                                                        # CPU-only test suite
```

## Reproduction

The experiment is a five-stage, resumable pipeline that was run on Google Colab Pro with a single NVIDIA L4 (Python 3.13.16, PyTorch 2.14.1+cu130, transformers 5.24.0, peft 0.22.0, bitsandbytes 0.50.2).

```bash
# Rebuild the deterministic GSM8K split and check it against the recorded SHA256 digests
python -c "from src.data_utils import prepare_gsm8k_splits; prepare_gsm8k_splits('data', seed=42, val_size=500)"
make verify-data

# Run everything: baselines -> train -> eval_quant -> ppl -> bench
python src/run_suite.py --stage all

# Or run the stages individually; finished jobs are skipped
python src/run_suite.py --stage train

# Rebuild tables, statistics and figures on CPU
python src/analyze_and_plot.py --results_dir results --figures_dir figures --output_dir reports/generated
```

The full procedure, including hardware and software pins, digest checks, single-script commands and an acceptance checklist, is in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Repository structure

```text
llm-peft-quant-lab/
├── src/
│   ├── run_suite.py          # Resumable five-stage experiment orchestrator
│   ├── train_peft.py         # LoRA / QLoRA completion-only supervised fine-tuning
│   ├── sft_collator.py       # Completion-only dataset and padding collator
│   ├── eval_gsm8k.py         # GSM8K exact-match evaluation (0/4-shot, seven precisions)
│   ├── eval_ppl.py           # WikiText-2 sliding-window perplexity
│   ├── bench_inference.py    # Prefill and decode latency, throughput, roofline
│   ├── roofline.py           # GQA-aware KV-cache and bandwidth arithmetic
│   ├── analyze_and_plot.py   # Tables, statistics, error analysis and figures
│   ├── stats.py              # McNemar, paired confidence intervals, TOST, bootstrap
│   ├── data_utils.py         # Deterministic GSM8K splits, prompting, answer parsing
│   └── common.py             # Seeding, environment capture, quantization configs, loaders
├── examples/                 # infer_lora.py, infer_qlora.py, merge_adapter.py
├── tests/                    # CPU-only pytest suite
├── configs/experiments.json
├── data/split_manifest.json  # Split sizes and SHA256 digests; the JSONL files are rebuilt locally
├── docs/
│   ├── REPRODUCTION.md
│   └── TECHNICAL_REPORT.md
├── figures/                  # fig1 ... fig6
├── reports/generated/        # summary_tables.md, summary_metrics.json, error_analysis.json, bad_cases.md
└── results/                  # train/, eval_gsm8k/, eval_ppl/, bench/, logs/
```

Further reading: [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) for the full analysis, [`reports/generated/summary_metrics.json`](reports/generated/summary_metrics.json) for every value in machine-readable form, and [`reports/generated/bad_cases.md`](reports/generated/bad_cases.md) for representative failures.

## Limitations

- **Single 3B base model.** Every experiment uses `Qwen/Qwen2.5-3B`; larger models, other architectures, and instruction-tuned checkpoints may show different quantization sensitivity and rank trade-offs.
- **Narrow evaluation scope.** Evaluation covers only the 1,319-problem GSM8K test split and WikiText-2 perplexity. Other math benchmarks, general instruction following, broader capabilities, and safety were not evaluated.
- **One run per configuration.** All results come from a single seed (42) and a single training run per adapter. With 1,319 test problems, a 95% CI on one EM score is about 5 pp wide.
- **Fine-tuning is under-converged.** Each adapter was trained for one epoch, and the QLoRA validation loss was still falling at the end of training. The fine-tuned scores are a lower bound, not the ceiling, for each method.
- **The 4-shot comparison is confounded.** The prompted base model writes long chain-of-thought (240.83 generated tokens on average, 366 generations cut off at the 384-token budget) while the fine-tuned models answer in about 130 tokens (12 cut off). The two conditions differ in demonstrations, answer style and evaluation batch size, so the +9.25 pp gap does not isolate prompting from format.
- **QLoRA changes two things at once.** The QLoRA run uses `paged_adamw_8bit` where the LoRA runs use `adamw_torch`, so its −1.74 pp (not significant) is not a pure quantization effect.
- **Evaluation batch size is not held constant.** BF16 and FP16 cells run at batch size 48; all quantized cells and the 4-shot baseline run at 32.
- **Latency numbers describe bitsandbytes 0.50.2, not int8 or int4 in general.** Its dequantize-multiply-requantize kernels are not fused. Production kernels with fused dequantization should let low-bit weights approach the memory-bound floor, which these measurements do not reach.
- **Roofline figures are for relative comparison.** Effective bandwidth is derived from weight bytes and a GQA-corrected KV-cache estimate divided by measured time-per-output-token, against the L4's nominal 300 GB/s. It is not a bandwidth benchmark.
- **The 0-shot base score depends on lenient answer extraction.** It reaches 69.83% EM only through lenient extraction (including phrase/boxed patterns and last-number fallback); the strict `#### <number>` score is 18.50%. Fine-tuned models score the same under both rules.
- **Perplexity is missing for one cell.** `lora_r16_bf16_unmerged` has no WikiText-2 perplexity, and four cells (both baselines, `lora_r8_bf16_merged`, `lora_r16_int4_nf4`) were not benchmarked.

## License

**Built with Qwen / Improved using Qwen.** The code, scripts, documentation, and figures in this repository are released under the [Apache License 2.0](LICENSE). The trained LoRA and QLoRA adapter weights published on the Hugging Face Hub, as well as the Qwen2.5-3B tokenizer files archived under `results/train/*/adapter/`, are derived from `Qwen/Qwen2.5-3B` and are governed separately by the **[Qwen Research License Agreement](THIRD_PARTY_LICENSES/QWEN_RESEARCH_LICENSE)** (non-commercial research terms), not Apache-2.0.

> Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

See [NOTICE](NOTICE) for full third-party attribution and license boundaries.

## Citation

If you use this codebase or the experimental results, please cite (the BibTeX `license` field below applies to this code repository only):

```bibtex
@software{llm-peft-quant-lab,
  title   = {llm-peft-quant-lab: LoRA, QLoRA and Low-Bit Quantization of a 3B Language Model,
             Measured with Paired Statistics},
  author  = {llm-peft-quant-lab contributors},
  year    = {2026},
  url     = {https://github.com/fishyu30106/llm-peft-quant-lab},
  license = {Apache-2.0}
}
```

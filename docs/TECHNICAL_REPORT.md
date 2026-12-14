# Technical Report: LoRA, QLoRA and Low-Bit Quantization of a 3B Language Model

This report analyzes the experiments in `llm-peft-quant-lab`: three fine-tuning runs (LoRA r = 16, QLoRA r = 16 on NF4 weights, LoRA r = 8) of `Qwen/Qwen2.5-3B` on GSM8K, a nine-cell quantization and deployment grid evaluated on the full GSM8K test set, and a decode and prefill benchmark against a GQA-aware roofline.

Tables 1–4 are reproduced verbatim from [`reports/generated/summary_tables.md`](../reports/generated/summary_tables.md); every underlying metric is stored in [`reports/generated/summary_metrics.json`](../reports/generated/summary_metrics.json) and [`reports/generated/error_analysis.json`](../reports/generated/error_analysis.json). For rerunning instructions see [`REPRODUCTION.md`](REPRODUCTION.md).

## Contents

1. [Experimental setup](#1-experimental-setup)
2. [PEFT training dynamics and the large-vocabulary logits bottleneck](#2-peft-training-dynamics-and-the-large-vocabulary-logits-bottleneck)
3. [Nine-cell quantization grid and statistical equivalence](#3-nine-cell-quantization-grid-and-statistical-equivalence)
4. [GQA-aware roofline and kernel-bound anatomy](#4-gqa-aware-roofline-and-kernel-bound-anatomy)
5. [Error taxonomy](#5-error-taxonomy)
6. [Methodology and limitations](#6-methodology-and-limitations)

## 1. Experimental setup

### 1.1 Model and hardware

Qwen2.5-3B has 36 decoder layers, a hidden size of 2,048, an intermediate size of 11,008 and a 151,936-entry vocabulary. It uses grouped-query attention with 16 query heads and 2 key/value heads of dimension 128, so each token caches 256 key and 256 value values per layer instead of 2,048 of each.

All measurements were taken on Google Colab Pro with a single NVIDIA L4 (compute capability SM 8.9, 22,563.1 MiB of memory visible to PyTorch, nominal memory bandwidth 300 GB/s). The software stack was Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, `transformers` 5.24.0, `peft` 0.22.0, `bitsandbytes` 0.50.2 and `accelerate` 1.16.0.

### 1.2 Data

The official GSM8K training split (7,473 problems) was shuffled with `random.Random(42)` and divided into 6,973 training and 500 validation problems. The official test split (1,319 problems) was kept in its original order and never used for training, validation, prompt selection or few-shot exemplars. After normalization (NFKC, lowercase, collapsed whitespace), no question appears in two splits, and the 4 hand-written few-shot exemplars share no question with the test set.

Every model, fine-tuned or prompted, uses one prompt template:

```text
Question: {question}
Let's solve this step by step.
Answer:
```

The few-shot condition prepends four exemplars whose answers end in `#### <number>`.

Perplexity was measured on the test split of WikiText-2 (`wikitext-2-raw-v1`) with a 1,024-token window and a stride of 512.

### 1.3 Training

The three runs share every hyperparameter except the method, rank and optimizer.

| Setting | lora_r16_bf16 | qlora_r16_nf4dq | lora_r8_bf16 |
|---|---|---|---|
| Base weights | BF16 | NF4 + double quantization, BF16 compute | BF16 |
| Method | LoRA | QLoRA | LoRA |
| Rank r / alpha | 16 / 32 | 16 / 32 | 8 / 16 |
| Target modules | q, k, v, o, gate, up, down projections in all 36 layers | same | same |
| Dropout | 0.05 | 0.05 | 0.05 |
| Epochs | 1 | 1 | 1 |
| Batch size × accumulation | 8 × 2 | 8 × 2 | 8 × 2 |
| Optimizer steps | 436 | 436 | 436 |
| Learning rate | 2e-4 | 2e-4 | 2e-4 |
| Maximum length | 512 tokens | 512 tokens | 512 tokens |
| Optimizer | `adamw_torch` | `paged_adamw_8bit` | `adamw_torch` |
| Gradient checkpointing | on | on | on |
| Seed | 42 | 42 | 42 |

Alpha is twice the rank in every run, so the update scale alpha / r is 2.0 throughout. The loss covers answer tokens only: prompt positions are masked to −100 and the end-of-sequence token is supervised. Masking is implemented in `src/sft_collator.py` rather than taken from `trl`, so it does not change with the installed `trl` version. Examples longer than 512 tokens that would leave fewer than eight prompt tokens are dropped.

### 1.4 Evaluation

GSM8K is scored on all 1,319 test problems with greedy decoding and a budget of 384 new tokens. A prediction counts as correct when its extracted number matches the reference number after normalization. Extraction tries, in order, a `#### <number>` tag, a `\boxed{}` or "answer is" phrase, and finally the last number in the output. The published **EM** uses this full cascade; **strict #### EM** accepts only the first rule; **format compliance** is the share of generations parsed by any of the explicit patterns (`#### <number>`, `\boxed{}` or "answer is"), excluding last-number fallback.

Each configuration was evaluated in one batch size: 48 for BF16 and FP16, 32 for every quantized configuration and for the 4-shot baseline. Prompts are padded on the left.

### 1.5 Statistics

Because every model answers the same 1,319 problems, all comparisons are paired.

- **McNemar's test.** The two-sided exact binomial test on the discordant pairs, the problems that exactly one model of a pair answered correctly.
- **Confidence intervals for differences.** Tango's score interval for paired proportions, with a percentile bootstrap (10,000 resamples, seed 42) reported alongside.
- **Confidence intervals for single EM scores.** Percentile bootstrap with the same resamples.
- **Equivalence.** Two one-sided tests (TOST) with margins of ±2 and ±2.5 pp at alpha = 0.05. A contrast is `equivalent` when its 90% confidence interval lies inside the margin, `different` when equivalence fails and the two-sided test is significant, and `inconclusive` when neither holds.

## 2. PEFT training dynamics and the large-vocabulary logits bottleneck

### Table 1 — PEFT training

| Model | Total params | Trainable params | Trainable % | Weight GiB | Pre-train GiB | Peak train VRAM GiB | Wall min | tok/s | Final train loss | Best eval loss | GSM8K EM % | WikiText-2 PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_r16_bf16 | 3,115,872,256 | 29,933,568 | 0.9607 | 5.860 | 5.75 | 13.65 | 34.88 | 648.0 | 0.2883 | 0.2795 | 69.75 | 7.70 |
| qlora_r16_nf4dq | 3,115,872,256 | 29,933,568 | 0.9607 | 2.605 | 2.50 | 11.35 | 51.88 | 435.6 | 0.3248 | 0.3138 | 68.01 | 8.06 |
| lora_r8_bf16 | 3,100,905,472 | 14,966,784 | 0.4827 | 5.804 | 5.75 | 13.48 | 34.90 | 647.6 | 0.2892 | 0.2810 | 70.05 | 7.69 |

![Training and evaluation loss across optimizer steps for the three PEFT runs](../figures/fig1_training_curves.png)

### 2.1 What fine-tuning buys

One epoch is enough to teach the answer format. Format compliance rises from 47.38% for the 0-shot base model to 99.17% for the merged LoRA model, and the lenient and strict scores coincide from then on (69.75% under both rules). It is not enough to raise exact match: the fine-tuned models score 69.75% to 70.05%, the same as the 0-shot base model at 69.83%.

The validation loss tells the same story from the other side. LoRA r = 16 ends at 0.2795, LoRA r = 8 at 0.2810 and QLoRA at 0.3138, and for QLoRA the final evaluation is still the best one, so the curve had not flattened. WikiText-2 perplexity is nearly unchanged by LoRA (7.70 and 7.69 against 7.66 for the base model), which is what one epoch on 1.36 million GSM8K tokens should do.

### 2.2 Rank 8 matches rank 16

Halving the rank halves the trainable parameters (14,966,784 against 29,933,568) and leaves everything else unchanged: the same throughput (647.6 against 648.0 tokens/s), nearly the same peak memory (13.48 against 13.65 GiB) and the same validation loss within about 0.0015 (0.2810 against 0.2795). On the test set r = 8 is 0.30 pp ahead of r = 16 (p = 0.8013) and TOST declares the two equivalent within ±2 pp (p = 0.0316). For this task and data volume, r = 16 has more capacity than one epoch of GSM8K needs.

### 2.3 The cost of QLoRA

Quantizing the frozen base to 4-bit cuts resident weight memory from 5.860 to 2.605 GiB, a factor of 2.25. It does not cut peak training memory by the same factor: the peak falls from 13.65 to 11.35 GiB, a saving of 2.30 GiB or 16.9%. It is also slower, at 435.6 against 648.0 tokens per second (32.8% lower throughput, 51.88 against 34.88 minutes per epoch), because every forward pass dequantizes NF4 blocks on the fly.

![PEFT memory and throughput trade-off](../figures/fig2_peft_vram_speed_tradeoff.png)

### 2.4 Where the training memory goes

The gap between resident weights and peak memory is the part that quantization cannot touch. It is 7.79 GiB for LoRA (13.65 − 5.86) and 8.74 GiB for QLoRA (11.35 − 2.60), and it consists of activations, adapter gradients, optimizer state and the logits.

The logits dominate. With a 151,936-entry vocabulary, a batch of 8 sequences of 512 tokens produces 8 × 512 × 151,936 = 622 million logit values. The arithmetic below is derived from the model geometry, not profiled, but it shows the scale of the term.

| Tensor | Elements | BF16 | FP32 |
|---|---|---|---|
| lm_head weight (151,936 × 2,048) | 311.2 M | 0.58 GiB | 1.16 GiB |
| Logits, one 512-token sequence | 77.8 M | 0.14 GiB | 0.29 GiB |
| Logits, batch of 8 × 512 tokens | 622.3 M | 1.16 GiB | 2.32 GiB |

The logits for one batch are twice the size of the entire output projection. The loss is computed on a float copy of them, and the gradient of the loss with respect to the logits is of the same shape, so the logits path alone accounts for roughly 5.8 GiB at its peak (1.16 GiB in BF16 plus 2.32 GiB for the float copy plus 2.32 GiB for its gradient), before any activations are counted.

Gradient checkpointing is enabled for both methods, which trades recomputation for activation memory but cannot reduce the logits, because they sit at the output of the model. The result is a floor that is independent of weight precision: QLoRA saves 3.25 GiB of resident weights (5.860 − 2.605 GiB) but only 2.30 GiB at the peak. Reducing the peak further requires shrinking the logits tensor itself, through a shorter `max_length`, smaller micro-batches with more accumulation, or chunked loss computation.

## 3. Nine-cell quantization grid and statistical equivalence

### 3.1 The grid

The reference is `lora_r16_bf16_merged`: the r = 16 LoRA adapter merged into the BF16 base weights. Eight further cells vary precision, outlier handling, the 4-bit data type, double quantization, whether the adapter is merged, and whether the adapter was trained on quantized weights (nine grid cells in total including the reference). Two baselines and one capacity control sit outside the grid.

| Cell | Weights evaluated | Adapter | Eval batch |
|---|---|---|---|
| `base_bf16_0shot` (baseline) | Base model, BF16 | none | 48 |
| `base_bf16_4shot` (baseline) | Base model, BF16, 4 exemplars | none | 32 |
| `lora_r16_bf16_merged` (reference) | Merged BF16 checkpoint | merged | 48 |
| `lora_r16_bf16_unmerged` | Base model, BF16 | r16, unmerged | 48 |
| `lora_r16_fp16_merged` | Merged checkpoint in FP16 | merged | 48 |
| `lora_r16_int8_t6` | Merged checkpoint, INT8, outlier threshold 6.0 | merged | 32 |
| `lora_r16_int8_t0` | Merged checkpoint, INT8, threshold 0.0 | merged | 32 |
| `lora_r16_int4_nf4_dq` | Merged checkpoint, NF4 + double quantization | merged | 32 |
| `lora_r16_int4_nf4` | Merged checkpoint, NF4 | merged | 32 |
| `lora_r16_int4_fp4` | Merged checkpoint, FP4 | merged | 32 |
| `qlora_r16_nf4dq` | Base model, NF4 + double quantization | QLoRA r16, unmerged | 32 |
| `lora_r8_bf16_merged` (capacity control) | Base model, BF16 | r8, merged at load | 48 |

The nine grid cells are `lora_r16_bf16_merged` through `qlora_r16_nf4dq` in the table above. Post-training quantization happens when the merged checkpoint is loaded: bitsandbytes quantizes each linear layer in blocks, with no calibration data. The INT8 cells use LLM.int8() outlier decomposition, which keeps outlier feature columns in 16-bit and quantizes the rest; threshold 0.0 turns the decomposition off. QLoRA is the only cell whose adapter was trained against quantized weights, and it cannot be merged in place into packed 4-bit base weights (merging into a BF16 copy is possible in software, but its full-split GSM8K accuracy was not measured).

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

![Quantization Pareto frontier: GSM8K exact match against memory footprint](../figures/fig3_quant_pareto_frontier.png)

### Table 3 — Pairwise exact McNemar tests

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

### 3.2 Reading the grid

**16-bit and 8-bit with outliers are indistinguishable from the reference.** FP16, INT8 with threshold 6.0, the unmerged adapter and LoRA r = 8 all land within 0.76 pp of the reference with p ≥ 0.28, and TOST confirms equivalence within ±2 pp for each. The INT8 t6 contrast is as balanced as a paired comparison can be: 87 problems solved only by the reference, 88 only by INT8.

**A high p-value is not evidence of no effect; TOST is.** The INT8 t0 contrast shows why both are reported. Its delta is −2.05 pp with p = 0.0883, which fails the conventional significance threshold, but its 90% CI (−3.96 to −0.14) lies mostly outside the ±2 pp margin, so TOST returns `inconclusive`. With 233 discordant pairs (130 against, 103 for), the study cannot rule out a 2 pp loss from turning outlier handling off.

**INT4 hurts, and the 4-bit data type decides how much.** NF4 loses 6.60 pp (p = 6.03e-07) and FP4 loses 14.03 pp (p = 8.18e-22). The direct comparison between the two data types, both without double quantization, is +6.97 pp in favor of NF4 (95% CI 4.06 to 9.89, p = 3.69e-06). NF4's quantization grid is matched to the normal distribution of neural network weights; FP4's uniform grid wastes levels in the tails. Double quantization, which quantizes the block scales themselves to 8-bit, changes the score by +0.45 pp (p = 0.6137), showing no detectable accuracy cost in this comparison.

**Training on quantized weights recovers most of the loss.** QLoRA on an NF4-DQ base scores 68.01%, which is 4.85 pp above post-training NF4-DQ of the same rank-16 adapter (95% CI 2.30 to 7.42, p = 0.0002). Both models run on 4-bit weights of about 1.9 GiB. Against the BF16 reference, QLoRA is 1.74 pp lower, but that difference is not significant (p = 0.1614) and its CI spans zero (−4.09 to 0.60).

**Perplexity agrees with exact match at the coarse tier level.** WikiText-2 perplexity is 7.70 for the reference, 7.76 for INT8 t6, 7.94 for INT8 t0, 8.06 for QLoRA, 8.13 for both NF4 cells and 9.54 for FP4. Fine-grained rank swaps occur between close cells (for example, INT8 t6 vs. BF16 merged and QLoRA vs. INT8 t0), but the coarse separation among 16-bit/INT8, NF4, and FP4 aligns with the paired test results.

**The 4-shot base model outranks every fine-tuned cell.** At 79.00% it is 9.25 pp above the reference (95% CI 6.86 to 11.69, p = 1.04e-13), the largest gain in the study. Section 6 explains why this should not be read as a statement about prompting versus fine-tuning.

## 4. GQA-aware roofline and kernel-bound anatomy

Decode is memory-bound in principle: every generated token requires reading every weight once. The roofline for a decode step is therefore simple. The time per token cannot be shorter than the bytes read divided by the memory bandwidth, and the bytes read are the weights plus the KV cache entries touched in that step.

### 4.1 Getting the bytes right

Qwen2.5-3B uses grouped-query attention with 2 key/value heads of dimension 128. Each token adds 2 × 36 × 2 × 128 = 18,432 values per cache, or 36,864 bytes in 16-bit, to the KV cache. Caching the full hidden size instead, as an early version of the benchmark did, would overstate the cache by 8×.

The published bandwidth figures are recomputed in `analyze_and_plot.py` from recorded primitives rather than taken from the benchmark's own estimate:

```text
effective bandwidth = (weight bytes + GQA KV-cache bytes) / time per output token
```

with bandwidth in decimal GB/s and the L4's nominal 300 GB/s as the reference. At batch size 1 with a 384-token context the KV cache is about 14 MB, 0.23% of the 6.17 GB of BF16 weights read per step, so at this context length the correction matters little. It grows with batch size and context length, which is where the GQA-aware form becomes necessary. Dequantization metadata is not included, because it was not recorded for the benchmark runs.

### 4.2 Measurements

| Configuration | Weight GiB | TTFT@512 ms | TPOT bs1 ms/tok | Throughput bs1 tok/s | Throughput bs16 tok/s | Eff BW bs1 GB/s | Eff BW % of L4 |
|---|---|---|---|---|---|---|---|
| lora_r16_bf16_merged | 5.748 | 79.9 | 41.60 | 24.0 | 336.9 | 148.7 | 49.6 |
| lora_r16_fp16_merged | 5.748 | 82.2 | 39.88 | 25.1 | 350.4 | 155.1 | 51.7 |
| lora_r16_bf16_unmerged | 5.859 | 126.8 | 94.01 | 10.6 | 155.8 | 67.1 | 22.4 |
| lora_r16_int8_t0 | 3.164 | 129.7 | 103.21 | 9.7 | 148.8 | 33.1 | 11.0 |
| lora_r16_int8_t6 | 3.164 | 262.0 | 194.08 | 5.2 | 74.7 | 17.6 | 5.9 |
| lora_r16_int4_nf4_dq | 1.872 | 122.3 | 61.63 | 16.2 | 239.1 | 32.8 | 10.9 |
| lora_r16_int4_fp4 | 1.872 | 118.1 | 60.46 | 16.5 | 244.8 | 33.5 | 11.2 |
| qlora_r16_nf4dq | 1.984 | 176.0 | 135.31 | 7.4 | 111.4 | 15.8 | 5.3 |

The time-to-first-token column is the mean for a 512-token prompt. TPOT is the time per output token for a 256-token prompt at batch size 1, and the bandwidth columns are derived from it.

![Roofline view of decode: latency, throughput and effective memory bandwidth](../figures/fig4_roofline_latency_throughput.png)

### 4.3 The dense cells approach the memory-bound floor

Merged BF16 decodes at 41.60 ms per token, which corresponds to 148.7 GB/s or 49.6% of the L4's nominal bandwidth. FP16 is slightly faster (39.88 ms, 155.1 GB/s, 51.7%). For a dense model in a general-purpose framework, reaching half of nominal bandwidth at batch size 1 is a reasonable result: the rest of the time goes to kernel launch overhead, the non-matmul work in each layer (normalization, rotary embeddings, attention over the cache) and the many small matrix-vector products that a 3B model with a 2,048-wide hidden state issues per token.

The same two cells lead on every serving metric, including batch-16 throughput (336.9 and 350.4 tokens/s).

### 4.4 The quantized cells are compute-bound

If the 4-bit cells were memory-bound at the bandwidth the BF16 cell achieves, their time per token would be about 13.5 ms, because they read 2.01 GB instead of 6.17 GB per step. They measure 60.46 to 61.63 ms. The INT8 cells read 3.40 GB per step, which would allow about 22.8 ms, and they measure 103.21 ms (threshold 0.0) and 194.08 ms (threshold 6.0).

The gap is the dequantization work. bitsandbytes 0.50.2 stores 4-bit weights in blocks and dequantizes each block to 16-bit on the fly before the matrix multiplication, as a separate kernel from the multiplication itself. The GPU reads fewer bytes from memory but writes and reads the expanded 16-bit activations and spends arithmetic on the conversion. The result is a kernel-bound profile: 32.8 GB/s (10.9% of nominal) for NF4-DQ and 33.5 GB/s (11.2%) for FP4, roughly a fifth of what the dense cell achieves.

INT8 is worse, not better. The LLM.int8() path splits each matrix product into a quantized part and a 16-bit part over the outlier columns, which doubles the number of kernels per layer and adds a casting step. Turning the split off (threshold 0.0) roughly halves the time per token, from 194.08 to 103.21 ms, at a numerically lower EM that did not reach statistical significance against threshold 6.0 (Δ = −2.12 pp, p = 0.0748; TOST against the BF16 reference is inconclusive, Section 3.2).

The consequence for deployment is plain: on this stack, INT4 and INT8 weights save memory (1.872 and 3.164 GiB against 5.748) and save evaluation memory (2.65 to 4.04 GiB peak against 6.83) but cost between 1.45× (FP4) and 4.67× (INT8 t6) in decode latency. Production kernels fuse dequantization into the matrix multiplication and are built to be memory-bound; measured against them, low-bit weights should land near the 13.5 ms and 22.8 ms bounds above. These numbers characterize bitsandbytes as a research and prototyping path, not the best case for low-bit inference.

### 4.5 Merging the adapter is free accuracy and 2.26× faster decode

The unmerged adapter keeps the LoRA path as separate layers: for each of 252 adapted projections, the base multiplication is followed by two small matrix multiplications and an addition. Merged and unmerged are equivalent within ±2 pp (Table 4), so the separate path buys nothing in accuracy, and it costs 94.01 against 41.60 ms per token at batch size 1 and 155.8 against 336.9 tokens/s at batch size 16. The unmerged adapter adds 0.111 GiB to the weights (5.859 against 5.748 GiB), a small part of the difference; the rest is launch overhead and memory traffic from the extra kernels.

The QLoRA adapter cannot be merged in place into packed 4-bit weights and pays for it twice: 135.31 ms per token, the slowest 4-bit configuration, slower than the unmerged BF16 adapter despite reading a third of the bytes.

![Serving overhead of merged versus unmerged adapters](../figures/fig6_adapter_merge_overhead.png)

## 5. Error taxonomy

A generation can fail in two ways: it can run out of its 384-token budget before producing an answer (a hard truncation), or it can finish and give a wrong number (a reasoning error). The two have different fixes. Truncation is a budget or verbosity problem; a wrong number is a model problem.

### Table 5 — Truncation and format behavior

| Model | Correct (lenient) | Correct (strict ####) | Hard truncations | Hard truncations % | Avg generated tokens | Format % |
|---|---|---|---|---|---|---|
| base_bf16_0shot | 921 | 244 | 129 | 9.78% | 218.62 | 47.38 |
| base_bf16_4shot | 1,042 | 1,027 | 366 | 27.75% | 240.83 | 97.42 |
| lora_r16_bf16_merged | 920 | 920 | 12 | 0.91% | 129.93 | 99.17 |
| lora_r16_bf16_unmerged | 930 | 930 | 16 | 1.21% | 129.04 | 98.79 |
| lora_r16_fp16_merged | 922 | 921 | 9 | 0.68% | 129.52 | 99.39 |
| lora_r8_bf16_merged | 924 | 924 | 9 | 0.68% | 129.29 | 99.32 |
| qlora_r16_nf4dq | 897 | 897 | 10 | 0.76% | 127.57 | 99.24 |
| lora_r16_int8_t6 | 921 | 921 | 10 | 0.76% | 127.57 | 99.24 |
| lora_r16_int8_t0 | 893 | 892 | 6 | 0.45% | 127.45 | 99.55 |
| lora_r16_int4_nf4_dq | 833 | 832 | 9 | 0.68% | 124.53 | 99.24 |
| lora_r16_int4_nf4 | 827 | 826 | 9 | 0.68% | 124.80 | 99.32 |
| lora_r16_int4_fp4 | 735 | 732 | 36 | 2.73% | 132.15 | 97.27 |

Correct counts are the published percentages converted to counts out of 1,319; truncation counts and token averages are from `summary_metrics.json`. A hard truncation is a generation that used the whole budget or fell into a repetition loop. Average length excludes legitimate stop tokens (see Section 6).

### 5.1 The 0-shot base model fails at format, not arithmetic

The 0-shot base model answers 69.83% correctly under lenient extraction and 18.50% under the strict rule. Of its 921 lenient successes, 677 (51.33 pp) rely on lenient non-`####` extraction (phrase/boxed patterns or last-number fallback), and only 47.38% of its generations match an explicit answer format. Its EM matches the fine-tuned models, but its outputs are not in a format a downstream system could parse. Fine-tuning fixes this in one epoch: format compliance for every fine-tuned cell is between 98.79% and 99.55%, and lenient and strict scores differ by at most 3 problems.

### 5.2 Fine-tuning compresses the chain of thought

The fine-tuned cells answer in about 125 to 132 generated tokens, against 218.62 for the 0-shot base model and 240.83 for the 4-shot base model. Fewer than 1.3% of their generations hit the budget; the one exception is FP4 at 2.73%. The 4-shot base model, following long exemplars, exceeds the budget in 366 of 1,319 cases (27.75%), nearly three times the 0-shot rate. Its 79.00% is achieved despite losing more than a quarter of its generations to truncation, which suggests that a longer budget would raise it further.

The compressed chain of thought is a plausible reason the fine-tuned models do not exceed the base model's accuracy: they learned the short answer style of the GSM8K reference solutions, which leave out reasoning steps. More steps at inference time, whether from exemplars or from a longer training schedule with reasoning traces, may be where the remaining accuracy sits.

### 5.3 Quantization errors are reasoning errors

INT4 and FP4 do not break the format. Format compliance stays at 99.24% to 99.32% for the NF4 cells and 97.27% for FP4, and truncation rises only for FP4 (36 cases, 2.73%). The losses in Table 3 come from finished, well-formed answers with the wrong number. The discordant-pair counts show the asymmetry: against the reference, FP4 solves 99 problems the reference misses and misses 284 the reference solves; NF4-DQ solves 107 and misses 194. Against post-training NF4-DQ, QLoRA solves 181 problems that NF4-DQ misses and misses 117 that NF4-DQ solves, a net gain of 64.

This is the error profile of a precision loss and not of a behavioral change, which is why QLoRA, which trains the adapter against the quantized weights, recovers so much of it.

![Error taxonomy and paired flips between configurations](../figures/fig5_error_taxonomy_flips.png)

## 6. Methodology and limitations

**Single run, single seed.** Every configuration was trained and evaluated once. The paired design makes comparisons between configurations sensitive to differences of about 2 pp, but it cannot separate method effects from training-run variance. All "equivalent" verdicts are statements about these particular adapters.

**Fine-tuning is under-converged.** One epoch over 6,973 examples (436 optimizer steps) is a short schedule, and the QLoRA validation loss was still at its minimum on the final evaluation. The fine-tuned scores are what one epoch achieves, not what each method can achieve. Longer training would likely favor QLoRA and LoRA differently.

**The 4-shot comparison is confounded.** The 4-shot base model and the fine-tuned models share a prompt template and nothing else. They differ in the number of demonstrations, in answer style (long chain-of-thought against the short GSM8K style), in output length (240.83 against about 130 tokens), in truncation rate (27.75% against under 1.3%) and in evaluation batch size (32 against 48). The +9.25 pp gap (p = 1.04e-13) is real for these two systems but does not isolate prompting from fine-tuning.

**QLoRA changes the optimizer too.** The QLoRA run uses `paged_adamw_8bit` and the LoRA runs use `adamw_torch`. The −1.74 pp gap to the reference (p = 0.1614) combines a quantization effect with an optimizer effect.

**Evaluation batch size is not controlled.** BF16 and FP16 cells ran at batch size 48 and all quantized cells at 32, with left padding. Padding changes the numerics of batched attention slightly, so individual generations can differ between batch sizes. For the contrasts with symmetric discordant pairs (INT8 t6: 87 against 88; FP16: 34 against 36) this noise is plainly small; for INT8 t0 it is one more reason the result is inconclusive.

**The kernels are not production kernels.** All quantized latency and bandwidth figures describe bitsandbytes 0.50.2 on an L4 through `transformers`, with dequantization and multiplication in separate kernels and no fused attention beyond PyTorch's SDPA. Fused int8 and int4 kernels in serving engines are memory-bound and would give different, much faster, numbers. The latency ranking in Section 4 is a property of this software stack; the memory figures are not.

**Roofline figures are for relative comparison.** Effective bandwidth is derived, not measured with a memory profiler: it divides weight bytes plus an estimated KV-cache size by measured time per output token. It assumes every weight is read exactly once per token, excludes dequantization metadata that was not recorded, and uses the nominal 300 GB/s rather than a measured peak. The GQA correction is exact for the cache geometry, and it is small at batch size 1 and short contexts but would dominate at large batch or long context. No runs at longer context were measured.

**Latency was measured on few iterations.** Each decode configuration uses 2 warm-up and 5 timed iterations, on a shared cloud VM. Standard deviations are reported in `summary_metrics.json`; treat differences of a few percent between configurations as noise.

**The lenient extraction rule inflates the base model.** The published EM accepts non-`####` phrase/boxed patterns and last-number fallback. It changes nothing for fine-tuned models (at most 3 problems) but adds 51.33 pp for the 0-shot base model. Quoting the base model's EM without its strict score (18.50%) overstates its usable accuracy.

**Reported output lengths are low by about 0.8%.** Qwen2.5 uses one token ID for padding and end of sequence, so the generated-token counter leaves out legitimate stop tokens. Exact match is unaffected.

**Coverage is not complete.** WikiText-2 perplexity exists for 11 of 12 configurations (missing `lora_r16_bf16_unmerged`) and the benchmark for 8 of 12 (missing both baselines, `lora_r8_bf16_merged` and `lora_r16_int4_nf4`).

**Two merge paths were used.** The r = 16 reference was merged on CPU and saved; the r = 8 adapter was merged on the GPU at load time. The operations are the same (W + (alpha / r) · B · A) and differ only in rounding.

**The environment snapshot is incomplete.** The recorded run does not include a git commit SHA, operating system and kernel versions, a full `pip freeze`, or a complete `nvidia-smi` record, so exact reproduction requires the library pins in `REPRODUCTION.md` and matching hardware.

**Generality.** The results are for one 3B model (`Qwen/Qwen2.5-3B`), one 24 GB-class GPU (NVIDIA L4), two evaluation benchmarks (GSM8K test 1,319 problems and WikiText-2 perplexity), and one software stack. Error-taxonomy findings in particular are properties of these adapters on this task.

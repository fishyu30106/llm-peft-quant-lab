# Experiment summary

_Generated 2026-12-13T14:29:24.209222+00:00 - coverage: training 3/3, GSM8K 12/12, perplexity 11/12, inference bench 8/12._

`N/A` means the corresponding result artifact was not found. Memory is in GiB (1024^3 bytes); effective bandwidth is in decimal GB/s against the L4 nominal 300 GB/s.

## Table 1 - PEFT training

| Model | Total params | Trainable params | Trainable % | Weight GiB | Pre-train GiB | Peak train VRAM GiB | Wall min | tok/s | Final train loss | Best eval loss | GSM8K EM % | WikiText-2 PPL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lora_r16_bf16 | 3,115,872,256 | 29,933,568 | 0.9607 | 5.860 | 5.75 | 13.65 | 34.88 | 648.0 | 0.2883 | 0.2795 | 69.75 | 7.70 |
| qlora_r16_nf4dq | 3,115,872,256 | 29,933,568 | 0.9607 | 2.605 | 2.50 | 11.35 | 51.88 | 435.6 | 0.3248 | 0.3138 | 68.01 | 8.06 |
| lora_r8_bf16 | 3,100,905,472 | 14,966,784 | 0.4827 | 5.804 | 5.75 | 13.48 | 34.90 | 647.6 | 0.2892 | 0.2810 | 70.05 | 7.69 |

## Table 2 - Quantization and deployment trade-off

Delta vs BF16 merged is in percentage points (pp); McNemar p-values are two-sided exact tests on exactly matched GSM8K sample indices. EM 95% CIs are percentile bootstrap CIs (10,000 resamples, seed 42).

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

## Table 3 - Pairwise exact McNemar tests

Delta is EM(B) - EM(A) in pp. 'A only' / 'B only' count examples that exactly one model of the pair answered correctly. The CI is Tango's score interval; the bootstrap CI resamples the matched examples.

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

## Table 4 - Equivalence tests (TOST)

`equivalent`: the 90% CI lies inside the margin. `different`: equivalence not shown and the two-sided McNemar test is significant at 0.05. `inconclusive`: neither was established.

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

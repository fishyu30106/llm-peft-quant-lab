#!/usr/bin/env python3
"""Resumable master experiment runner for llm-peft-quant-lab on Colab L4.

Persists compact artifacts (splits, adapters, predictions, metrics, logs) to
``--work_dir`` (Google Drive) while keeping heavy caches and merged BF16 model
weights on fast local SSD (``--local_cache_dir``) to minimize Drive usage.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str]) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"\n[RUN] {' '.join(cmd)}", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n===== START {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(
                tok in line
                for tok in (
                    "trainable params",
                    "'loss':",
                    "'eval_loss':",
                    "exact_match",
                    "SUMMARY",
                    "PPL",
                    "ppl",
                    "Error",
                    "Traceback",
                    "Saving",
                    "DONE",
                    "[resume]",
                )
            ):
                print("  " + line.rstrip(), flush=True)
        ret = proc.wait()
        dt = time.perf_counter() - t0
        lf.write(f"===== END rc={ret} elapsed={dt:.1f}s =====\n")
    if ret != 0:
        raise RuntimeError(f"Command failed (rc={ret}); see log {log_path}")
    print(f"[OK] elapsed={dt:.1f}s -> {log_path.name}", flush=True)
    return dt


def ensure_merged_model(
    base_model_id: str,
    adapter_dir: Path,
    merged_dir: Path,
    env: dict[str, str],
) -> None:
    if (merged_dir / "config.json").exists() and any(merged_dir.glob("*.safetensors")):
        print(f"[SKIP] Merged model already exists at {merged_dir}", flush=True)
        return
    merged_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "import torch, gc; from transformers import AutoModelForCausalLM, AutoTokenizer; "
        "from peft import PeftModel; "
        f"tok=AutoTokenizer.from_pretrained({base_model_id!r}); "
        f"m=AutoModelForCausalLM.from_pretrained({base_model_id!r}, dtype=torch.bfloat16, device_map='cpu'); "
        f"m=PeftModel.from_pretrained(m, {str(adapter_dir)!r}); "
        "m=m.merge_and_unload(); "
        f"m.save_pretrained({str(merged_dir)!r}, safe_serialization=True); "
        f"tok.save_pretrained({str(merged_dir)!r}); "
        "del m; gc.collect(); print('MERGE_DONE')"
    )
    run_cmd([sys.executable, "-c", code], merged_dir / "merge.log", env)


def cleanup_checkpoints(train_dir: Path) -> None:
    for ckpt in train_dir.glob("checkpoint-*"):
        if ckpt.is_dir():
            shutil.rmtree(ckpt, ignore_errors=True)
            print(f"[CLEAN] Removed intermediate {ckpt}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage",
        choices=["baselines", "train", "eval_quant", "ppl", "bench", "all"],
        required=True,
    )
    p.add_argument("--work_dir", default="/content/drive/MyDrive/llm-peft-quant-lab")
    p.add_argument("--local_cache_dir", default="/content/hf_cache")
    p.add_argument("--local_merged_dir", default="/content/merged_models")
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    work = Path(args.work_dir)
    data_dir = work / "data"
    res_dir = work / "results"
    logs_dir = res_dir / "logs"
    train_root = res_dir / "train"
    eval_root = res_dir / "eval_gsm8k"
    ppl_root = res_dir / "eval_ppl"
    bench_root = res_dir / "bench"
    for d in (data_dir, res_dir, logs_dir, train_root, eval_root, ppl_root, bench_root):
        d.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["HF_HOME"] = args.local_cache_dir
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    os.chdir(work)

    stages = (
        ["baselines", "train", "eval_quant", "ppl", "bench"]
        if args.stage == "all"
        else [args.stage]
    )

    # ------------------------------------------------------------------
    # Stage 1: Baselines (Base 0-shot, Base 4-shot, Base WikiText-2 PPL)
    # ------------------------------------------------------------------
    if "baselines" in stages:
        for exp_name, extra in [
            ("base_bf16_0shot", ["--batch_size", "48"]),
            ("base_bf16_4shot", ["--few_shot", "--batch_size", "32"]),
        ]:
            mpath = eval_root / f"{exp_name}_metrics.json"
            if mpath.exists():
                print(f"[SKIP] {exp_name} already completed: {mpath}", flush=True)
                continue
            run_cmd(
                [
                    sys.executable,
                    "src/eval_gsm8k.py",
                    "--model_id",
                    args.model_id,
                    "--precision",
                    "bf16",
                    "--data_dir",
                    str(data_dir),
                    "--split",
                    "test",
                    "--max_new_tokens",
                    "384",
                    "--output_dir",
                    str(eval_root),
                    "--exp_name",
                    exp_name,
                    "--resume",
                    *extra,
                ],
                logs_dir / f"{exp_name}.log",
                env,
            )

        base_ppl = ppl_root / "base_bf16_ppl.json"
        if not base_ppl.exists():
            run_cmd(
                [
                    sys.executable,
                    "src/eval_ppl.py",
                    "--model_id",
                    args.model_id,
                    "--precision",
                    "bf16",
                    "--stride",
                    "512",
                    "--max_length",
                    "1024",
                    "--output_json",
                    str(base_ppl),
                ],
                logs_dir / "base_bf16_ppl.log",
                env,
            )

    # ------------------------------------------------------------------
    # Stage 2: Controlled PEFT Training (LoRA r=16, QLoRA r=16, LoRA r=8)
    # ------------------------------------------------------------------
    if "train" in stages:
        train_jobs = [
            ("lora_r16_bf16", "lora", 16, 32, "adamw_torch"),
            ("qlora_r16_nf4dq", "qlora", 16, 32, "paged_adamw_8bit"),
            ("lora_r8_bf16", "lora", 8, 16, "adamw_torch"),
        ]
        for exp_name, method, r, alpha, optim in train_jobs:
            out_dir = train_root / exp_name
            summary_path = out_dir / "train_summary.json"
            adapter_path = out_dir / "adapter"
            if summary_path.exists() and (adapter_path / "adapter_config.json").exists():
                print(f"[SKIP] {exp_name} already trained: {summary_path}", flush=True)
                cleanup_checkpoints(out_dir)
                continue
            run_cmd(
                [
                    sys.executable,
                    "src/train_peft.py",
                    "--method",
                    method,
                    "--model_id",
                    args.model_id,
                    "--data_dir",
                    str(data_dir),
                    "--output_dir",
                    str(out_dir),
                    "--exp_name",
                    exp_name,
                    "--lora_r",
                    str(r),
                    "--lora_alpha",
                    str(alpha),
                    "--lora_dropout",
                    "0.05",
                    "--epochs",
                    "1.0",
                    "--batch_size",
                    "8",
                    "--grad_accum",
                    "2",
                    "--lr",
                    "2e-4",
                    "--max_length",
                    "512",
                    "--seed",
                    str(args.seed),
                    "--eval_steps",
                    "100",
                    "--save_steps",
                    "200",
                    "--logging_steps",
                    "20",
                    "--optim",
                    optim,
                    "--resume",
                ],
                logs_dir / f"train_{exp_name}.log",
                env,
            )
            cleanup_checkpoints(out_dir)

    # Helpers for merged local SSD models
    merged_r16 = Path(args.local_merged_dir) / "lora_r16_bf16"
    lora_r16_adapter = train_root / "lora_r16_bf16" / "adapter"
    lora_r8_adapter = train_root / "lora_r8_bf16" / "adapter"
    qlora_r16_adapter = train_root / "qlora_r16_nf4dq" / "adapter"

    if any(s in stages for s in ("eval_quant", "ppl", "bench")):
        if not (lora_r16_adapter / "adapter_config.json").exists():
            raise FileNotFoundError(f"Missing trained adapter: {lora_r16_adapter}")
        ensure_merged_model(args.model_id, lora_r16_adapter, merged_r16, env)

    # ------------------------------------------------------------------
    # Stage 3: Full GSM8K Test Accuracy Matrix (1,319 samples each)
    # ------------------------------------------------------------------
    if "eval_quant" in stages:
        eval_jobs = [
            # (exp_name, model_id, precision, adapter_path, merge_adapter, batch_size)
            ("lora_r16_bf16_merged", str(merged_r16), "bf16", None, False, 48),
            ("lora_r16_bf16_unmerged", args.model_id, "bf16", str(lora_r16_adapter), False, 48),
            ("lora_r16_fp16_merged", str(merged_r16), "fp16", None, False, 48),
            ("lora_r8_bf16_merged", args.model_id, "bf16", str(lora_r8_adapter), True, 48),
            ("qlora_r16_nf4dq", args.model_id, "int4_nf4_dq", str(qlora_r16_adapter), False, 32),
            ("lora_r16_int8_t6", str(merged_r16), "int8_t6", None, False, 32),
            ("lora_r16_int8_t0", str(merged_r16), "int8_t0", None, False, 32),
            ("lora_r16_int4_nf4_dq", str(merged_r16), "int4_nf4_dq", None, False, 32),
            ("lora_r16_int4_nf4", str(merged_r16), "int4_nf4", None, False, 32),
            ("lora_r16_int4_fp4", str(merged_r16), "int4_fp4", None, False, 32),
        ]
        for exp_name, mid, prec, apath, merge_flag, bs in eval_jobs:
            mpath = eval_root / f"{exp_name}_metrics.json"
            if mpath.exists():
                print(f"[SKIP] {exp_name} already evaluated: {mpath}", flush=True)
                continue
            cmd = [
                sys.executable,
                "src/eval_gsm8k.py",
                "--model_id",
                mid,
                "--precision",
                prec,
                "--data_dir",
                str(data_dir),
                "--split",
                "test",
                "--batch_size",
                str(bs),
                "--max_new_tokens",
                "384",
                "--output_dir",
                str(eval_root),
                "--exp_name",
                exp_name,
                "--resume",
            ]
            if apath:
                cmd += ["--adapter_path", apath]
            if merge_flag:
                cmd += ["--merge_adapter"]
            run_cmd(cmd, logs_dir / f"eval_{exp_name}.log", env)

    # ------------------------------------------------------------------
    # Stage 4: Full WikiText-2 Sliding-Window Perplexity Matrix
    # ------------------------------------------------------------------
    if "ppl" in stages:
        ppl_jobs = [
            ("base_bf16", args.model_id, "bf16", None, False),
            ("lora_r16_bf16_merged", str(merged_r16), "bf16", None, False),
            ("lora_r16_fp16_merged", str(merged_r16), "fp16", None, False),
            ("lora_r8_bf16_merged", args.model_id, "bf16", str(lora_r8_adapter), True),
            ("qlora_r16_nf4dq", args.model_id, "int4_nf4_dq", str(qlora_r16_adapter), False),
            ("lora_r16_int8_t6", str(merged_r16), "int8_t6", None, False),
            ("lora_r16_int8_t0", str(merged_r16), "int8_t0", None, False),
            ("lora_r16_int4_nf4_dq", str(merged_r16), "int4_nf4_dq", None, False),
            ("lora_r16_int4_nf4", str(merged_r16), "int4_nf4", None, False),
            ("lora_r16_int4_fp4", str(merged_r16), "int4_fp4", None, False),
        ]
        for exp_name, mid, prec, apath, merge_flag in ppl_jobs:
            out_json = ppl_root / f"{exp_name}_ppl.json"
            if out_json.exists():
                print(f"[SKIP] {exp_name} PPL already exists", flush=True)
                continue
            cmd = [
                sys.executable,
                "src/eval_ppl.py",
                "--model_id",
                mid,
                "--precision",
                prec,
                "--stride",
                "512",
                "--max_length",
                "1024",
                "--output_json",
                str(out_json),
            ]
            if apath:
                cmd += ["--adapter_path", apath]
            if merge_flag:
                cmd += ["--merge_adapter"]
            run_cmd(cmd, logs_dir / f"ppl_{exp_name}.log", env)

    # ------------------------------------------------------------------
    # Stage 5: Chip-Level Roofline Latency / Throughput / BW Benchmark
    # ------------------------------------------------------------------
    if "bench" in stages:
        bench_jobs = [
            ("lora_r16_bf16_merged", str(merged_r16), "bf16", None, False),
            ("lora_r16_bf16_unmerged", args.model_id, "bf16", str(lora_r16_adapter), False),
            ("lora_r16_fp16_merged", str(merged_r16), "fp16", None, False),
            ("lora_r16_int8_t6", str(merged_r16), "int8_t6", None, False),
            ("lora_r16_int8_t0", str(merged_r16), "int8_t0", None, False),
            ("lora_r16_int4_nf4_dq", str(merged_r16), "int4_nf4_dq", None, False),
            ("lora_r16_int4_fp4", str(merged_r16), "int4_fp4", None, False),
            ("qlora_r16_nf4dq", args.model_id, "int4_nf4_dq", str(qlora_r16_adapter), False),
        ]
        for exp_name, mid, prec, apath, merge_flag in bench_jobs:
            out_json = bench_root / f"{exp_name}_bench.json"
            if out_json.exists():
                print(f"[SKIP] {exp_name} bench already exists", flush=True)
                continue
            cmd = [
                sys.executable,
                "src/bench_inference.py",
                "--model_id",
                mid,
                "--precision",
                prec,
                "--prefill_lens",
                "128,512,1024",
                "--decode_batches",
                "1,4,8,16",
                "--decode_prompt_len",
                "256",
                "--decode_new_tokens",
                "128",
                "--warmup",
                "2",
                "--iters",
                "5",
                "--output_json",
                str(out_json),
                "--exp_name",
                exp_name,
            ]
            if apath:
                cmd += ["--adapter_path", apath]
            if merge_flag:
                cmd += ["--merge_adapter"]
            run_cmd(cmd, logs_dir / f"bench_{exp_name}.log", env)

    print(f"\nSUITE_STAGE_{args.stage.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()

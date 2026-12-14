#!/usr/bin/env python3
"""Fine-tune Qwen2.5-3B on GSM8K with LoRA / QLoRA.

Design goals:
    * Version-proof: uses ``transformers.Trainer`` with an explicit, hand-rolled
      completion-only label mask (see ``src/sft_collator.py``). Loss is computed
      ONLY over the assistant answer tokens.
    * Observable: a ``TrainerCallback`` records step-level loss, eval loss,
      grad norm, learning rate, elapsed time and peak VRAM.
    * Reproducible: seeds everything, saves a complete run summary as JSON.

Usage (LoRA smoke test)::

    python3 src/train_peft.py --method lora --exp_name lora_smoke \
        --data_dir data --output_dir results/train/lora_smoke \
        --max_steps 5 --max_train_samples 64 --max_val_samples 32

Usage (QLoRA full run)::

    python3 src/train_peft.py --method qlora --exp_name qlora_r16 \
        --data_dir data --output_dir results/train/qlora_r16 --epochs 1
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed as hf_set_seed  # noqa: E402

from src.common import (  # noqa: E402
    collect_env_info,
    count_parameters,
    get_vram_stats,
    load_model_and_tokenizer,
    reset_vram_stats,
    save_json,
    set_seed,
)
from src.data_utils import format_sft_example, prepare_gsm8k_splits  # noqa: E402
from src.sft_collator import (  # noqa: E402
    DEFAULT_MIN_PROMPT_TOKENS,
    OVERLONG_POLICIES,
    CompletionSFTDataset,
    MaskedCollator,
)

__all__ = ["CompletionSFTDataset", "MaskedCollator", "main", "parse_args"]


# ---------------------------------------------------------------------------
# Callback: accumulate exact step-level telemetry for the run summary.
# ---------------------------------------------------------------------------
class TelemetryCallback(TrainerCallback):
    """Trainer callback recording loss / grad-norm / LR / elapsed / VRAM."""

    def __init__(self) -> None:
        self.loss_history: List[Dict[str, Any]] = []
        self.eval_history: List[Dict[str, Any]] = []
        self.start_time = time.perf_counter()

    def on_log(self, args, state, control, logs: Optional[Dict[str, Any]] = None, **kwargs):
        if not logs:
            return
        entry: Dict[str, Any] = {
            "step": int(state.global_step),
            "elapsed_sec": round(time.perf_counter() - self.start_time, 3),
        }
        for key in ("loss", "grad_norm", "learning_rate", "eval_loss"):
            if key in logs and logs[key] is not None:
                value = logs[key]
                entry[key] = float(value) if isinstance(value, (int, float)) else value
        try:
            entry.update(get_vram_stats())
        except Exception:
            pass
        if "eval_loss" in entry:
            self.eval_history.append(entry)
        elif "loss" in entry:
            self.loss_history.append(entry)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--method", choices=["lora", "qlora"], default="lora")
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--output_dir", default="results/train")
    p.add_argument("--exp_name", default="peft_run")

    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated list of Linear projection names to adapt.",
    )

    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1, help=">0 overrides --epochs (handy for smoke tests)")
    p.add_argument("--max_train_samples", type=int, default=0, help="0 = all")
    p.add_argument("--max_val_samples", type=int, default=0, help="0 = all")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument(
        "--min_prompt_tokens", type=int, default=DEFAULT_MIN_PROMPT_TOKENS,
        help="Minimum number of prompt tokens kept when an example exceeds --max_length.",
    )
    p.add_argument(
        "--on_overlong", choices=list(OVERLONG_POLICIES), default="drop",
        help="What to do with a completion that would leave fewer than --min_prompt_tokens "
             "prompt tokens: 'drop' skips the example, 'truncate' right-truncates the completion.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--merge_and_save", action="store_true", help="LoRA only: save merged BF16 model")
    p.add_argument("--resume", action="store_true", help="Auto-detect the latest checkpoint-* in output_dir")
    p.add_argument(
        "--optim",
        default="auto",
        help="Optimizer name ('auto' -> adamw_torch for LoRA, paged_adamw_8bit for QLoRA).",
    )
    p.add_argument(
        "--no_gradient_checkpointing",
        action="store_true",
        help="Disable gradient checkpointing (enabled by default for BOTH LoRA and QLoRA for fair comparison).",
    )
    return p.parse_args()


def _latest_checkpoint(output_dir: Path) -> Optional[str]:
    if not output_dir.is_dir():
        return None
    ckpts = [p for p in output_dir.glob("checkpoint-*") if p.is_dir()]
    if not ckpts:
        return None

    def _step(p: Path) -> int:
        try:
            return int(p.name.split("-", 1)[1])
        except ValueError:
            return -1

    return str(max(ckpts, key=_step))


def _build_dataset(
    split: Any,
    tokenizer: Any,
    max_length: int,
    max_samples: int,
    min_prompt_tokens: int = DEFAULT_MIN_PROMPT_TOKENS,
    on_overlong: str = "drop",
) -> CompletionSFTDataset:
    """Normalise the split returned by ``prepare_gsm8k_splits`` into text pairs."""
    rows = list(split)
    if max_samples > 0:
        rows = rows[:max_samples]

    examples: List[Dict[str, str]] = []
    for row in rows:
        formatted = format_sft_example(
            {"question": row.get("question", ""), "answer": row.get("answer", "")}
        )
        examples.append({"prompt": formatted["prompt"], "completion": formatted["completion"]})

    return CompletionSFTDataset(
        examples, tokenizer, max_length,
        min_prompt_tokens=min_prompt_tokens, on_overlong=on_overlong,
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    hf_set_seed(args.seed)
    reset_vram_stats()

    env_info: Dict[str, Any] = collect_env_info()

    # LoRA: BF16 base. QLoRA: 4-bit NF4 double-quantized base (via common.py).
    precision_mode = "int4_nf4_dq" if args.method == "qlora" else "bf16"
    model, tokenizer = load_model_and_tokenizer(
        args.model_id,
        precision_mode=precision_mode,
        device_map={"": 0},
        padding_side="right",
        attn_implementation="sdpa",
    )
    use_gc = not args.no_gradient_checkpointing
    if args.method == "qlora":
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=use_gc)
    elif use_gc and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model_memory_before_train_gib = 0.0
    if torch.cuda.is_available():
        model_memory_before_train_gib = torch.cuda.memory_allocated() / 1024**3

    # ---------------- PEFT wrap ----------------
    from peft import LoraConfig, get_peft_model

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    param_stats = count_parameters(model)
    total_params = param_stats["total"]
    trainable_params = param_stats["trainable"]
    trainable_pct = param_stats["trainable_pct"]

    # ---------------- Data ----------------
    splits = prepare_gsm8k_splits(args.data_dir)
    train_split = splits["train"]
    val_split = splits.get("validation", splits.get("val"))
    train_dataset = _build_dataset(
        train_split, tokenizer, args.max_length, args.max_train_samples,
        args.min_prompt_tokens, args.on_overlong,
    )
    eval_dataset = None
    if val_split is not None:
        eval_dataset = _build_dataset(
            val_split, tokenizer, args.max_length, args.max_val_samples,
            args.min_prompt_tokens, args.on_overlong,
        )

    n_train_tokens = train_dataset.count_tokens()
    collator = MaskedCollator(pad_token_id=int(tokenizer.pad_token_id))

    resolved_optim = args.optim
    if resolved_optim == "auto":
        resolved_optim = "paged_adamw_8bit" if args.method == "qlora" else "adamw_torch"

    steps_per_epoch = max(1, math.ceil(len(train_dataset) / (args.batch_size * args.grad_accum)))
    total_optim_steps = (
        args.max_steps if args.max_steps > 0
        else max(1, int(math.ceil(steps_per_epoch * args.epochs)))
    )
    # transformers 5.x no longer accepts warmup_ratio; 0.03 of the schedule is warmed up manually.
    warmup_steps = max(1, int(round(0.03 * total_optim_steps)))

    training_kwargs: Dict[str, Any] = dict(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_total_limit=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        optim=resolved_optim,
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )
    # transformers 5.x renamed evaluation_strategy -> eval_strategy.
    for strategy_key in ("eval_strategy", "evaluation_strategy"):
        try:
            training_args = TrainingArguments(
                **training_kwargs,
                **{strategy_key: "steps" if eval_dataset is not None else "no"},
            )
            break
        except TypeError:
            continue
    else:
        raise RuntimeError("Could not construct TrainingArguments with either eval_strategy key.")

    telemetry = TelemetryCallback()
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[telemetry],
    )

    resume_ckpt = _latest_checkpoint(out_dir) if args.resume else None
    print(f"[resume] checkpoint: {resume_ckpt}")

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    train_wall = time.perf_counter() - t0

    # ---------------- Save adapter ----------------
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    final_train_loss = None
    if hasattr(train_result, "training_loss"):
        final_train_loss = float(train_result.training_loss)
    elif telemetry.loss_history:
        final_train_loss = telemetry.loss_history[-1]["loss"]

    final_eval_loss = None
    if eval_dataset is not None:
        metrics = trainer.evaluate()
        final_eval_loss = float(metrics.get("eval_loss", 0.0)) if metrics else None

    best_eval_loss = None
    if telemetry.eval_history:
        best_eval_loss = min(e["eval_loss"] for e in telemetry.eval_history if "eval_loss" in e)

    vram = get_vram_stats()
    peak_alloc_gib = round(vram.get("max_allocated_gib", vram.get("max_allocated_gb", 0.0)), 4)
    peak_reserved_gib = round(vram.get("max_reserved_gib", vram.get("max_reserved_gb", 0.0)), 4)

    avg_tokens_per_sample = n_train_tokens / max(len(train_dataset), 1)
    if args.max_steps > 0:
        effective_train_tokens = int(
            round(args.max_steps * args.batch_size * args.grad_accum * avg_tokens_per_sample)
        )
    else:
        effective_train_tokens = int(round(n_train_tokens * args.epochs))

    summary: Dict[str, Any] = {
        "exp_name": args.exp_name,
        "method": args.method,
        "model_id": args.model_id,
        "env_info": env_info,
        "hyperparams": {
            **vars(args),
            "resolved_optim": resolved_optim,
            "gradient_checkpointing": use_gc,
            "warmup_steps": warmup_steps,
        },
        "data_stats": {
            "train_examples_in": train_dataset.num_examples_in,
            "train_examples_used": len(train_dataset),
            "train_prompt_truncated": train_dataset.num_prompt_truncated,
            "train_completion_truncated": train_dataset.num_completion_truncated,
            "train_dropped_overlong": train_dataset.num_dropped_overlong,
            "train_tokens": n_train_tokens,
        },
        "total_params": total_params,
        "storage_total_params": param_stats.get("storage_total", total_params),
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 6),
        "weight_memory_bytes": param_stats.get("weight_memory_bytes", 0),
        "weight_memory_gb": param_stats.get("weight_memory_gb", 0.0),
        "weight_memory_gib": param_stats.get("weight_memory_gib", 0.0),
        "quant_state_memory_bytes": param_stats.get("quant_state_memory_bytes", 0),
        "quant_state_memory_gb": param_stats.get("quant_state_memory_gb", 0.0),
        "quant_state_memory_gib": param_stats.get("quant_state_memory_gib", 0.0),
        "model_memory_before_train_gib": round(model_memory_before_train_gib, 4),
        "model_memory_before_train_gb": round(model_memory_before_train_gib, 4),  # legacy alias: GiB
        "peak_vram_allocated_gib": peak_alloc_gib,
        "peak_vram_reserved_gib": peak_reserved_gib,
        "peak_vram_allocated_gb": peak_alloc_gib,  # legacy alias: value is GiB
        "peak_vram_reserved_gb": peak_reserved_gib,  # legacy alias: value is GiB
        "train_wall_time_sec": round(train_wall, 3),
        "train_tokens": effective_train_tokens,
        "global_steps": int(trainer.state.global_step),
        "tokens_per_sec": round(effective_train_tokens / max(train_wall, 1e-9), 2),
        "final_train_loss": final_train_loss,
        "final_eval_loss": final_eval_loss,
        "best_eval_loss": best_eval_loss,
        "loss_history": telemetry.loss_history,
        "eval_history": telemetry.eval_history,
        "resume_checkpoint": resume_ckpt,
    }
    save_json(summary, out_dir / "train_summary.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:4000])

    # ---------------- Optional merge (LoRA only) ----------------
    if args.merge_and_save:
        if args.method != "lora":
            print("[merge] Skipping merge_and_save: only supported for LoRA.")
        else:
            merged_dir = out_dir / "merged_bf16"
            merged_dir.mkdir(parents=True, exist_ok=True)
            print(f"[merge] Saving merged BF16 model to {merged_dir}")
            merged = model.merge_and_unload()
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))
            del merged

    # ---------------- Cleanup ----------------
    del trainer, model, train_dataset, eval_dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if __name__ == "__main__":
    main()

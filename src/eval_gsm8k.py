#!/usr/bin/env python3
"""Evaluate a (possibly PEFT-adapted) causal LM on GSM8K.

Supports BF16 / FP16, 8-bit and 4-bit inference configurations, with optional
4-shot prompting for the base-model baseline. Every prediction is written to
``<exp_name>_preds.jsonl`` (one JSON object per test example, atomically, after
every batch) so an interrupted run can be resumed with ``--resume``.

Scoring semantics
-----------------
* ``pred_answer`` is extracted from the generated text by
  :func:`src.data_utils.extract_gsm8k_answer` (``####`` tag, then
  ``\\boxed{}``/``answer is`` phrases, then the last number in the text) and
  compared with the gold answer by numeric equality.
* ``correct`` is that exact match; ``strict_hash_acc`` additionally requires a
  literal ``####`` marker in the output.
* A ``"\\nQuestion:"`` marker is trimmed from the text only for few-shot
  prompts (``--trim_question_marker auto``, the historical behaviour); use
  ``always``/``never`` to force one policy for all runs.

``gen_tokens`` counts the non-pad tokens of the continuation. Qwen2.5 uses its
EOS token as the pad token, so a terminating EOS is *not* counted and a
generation that used the whole budget satisfies exactly
``gen_tokens == max_new_tokens``. New runs also record the explicit booleans
``finished_by_eos`` / ``hit_length_limit``.

Examples::

    # Base model, 4-shot, bf16
    python3 src/eval_gsm8k.py --model_id Qwen/Qwen2.5-3B \
        --precision bf16 --few_shot --split test --exp_name base_bf16_4shot

    # Merged LoRA checkpoint quantized to 8-bit (LLM.int8, threshold 6.0)
    python3 src/eval_gsm8k.py --model_id /path/to/merged \
        --precision int8_t6 --exp_name lora_r16_int8_t6
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    from src.common import (
        SUPPORTED_PRECISIONS,
        collect_env_info,
        get_vram_stats,
        load_model_and_tokenizer,
        read_jsonl,
        reset_vram_stats,
        save_json,
        set_seed,
        write_jsonl,
    )
    from src.data_utils import (
        answers_match,
        extract_gsm8k_answer,
        format_prompt,
        prepare_gsm8k_splits,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "src/common.py and src/data_utils.py are required but could not be imported."
    ) from exc

PRECISION_CHOICES = list(SUPPORTED_PRECISIONS)
DEFAULT_MAX_NEW_TOKENS = 384
QUESTION_MARKER = "\nQuestion:"
TRIM_POLICIES = ("auto", "always", "never")
PRED_FIELDS = ("idx", "question", "gold_answer", "raw_output", "pred_answer",
               "parse_mode", "correct", "gen_tokens")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B")
    p.add_argument(
        "--precision",
        choices=PRECISION_CHOICES,
        default="bf16",
        help="Inference precision/quantization mode.",
    )
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--merge_adapter", action="store_true")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--few_shot", action="store_true", help="Use 4-shot Base-style prompt")
    p.add_argument("--max_samples", type=int, default=0, help="0 = all")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument(
        "--trim_question_marker",
        choices=TRIM_POLICIES,
        default="auto",
        help="Trim the text at a hallucinated '\\nQuestion:' marker: 'auto' trims only for "
             "few-shot prompts (matches the published artifacts), 'always'/'never' force "
             "one policy. Trimming never changes how an already-extracted answer is scored.",
    )
    p.add_argument("--output_dir", default="results/eval")
    p.add_argument("--exp_name", default="eval")
    p.add_argument("--resume", action="store_true", help="Resume from existing preds JSONL")
    return p.parse_args(argv)


def build_prompt(question: str, few_shot: bool) -> str:
    """Build the canonical GSM8K prompt (optionally 4-shot) from data_utils."""
    return format_prompt(question, few_shot=few_shot)


def load_model(args: argparse.Namespace):
    """Load base model with requested precision, optional PEFT adapter."""
    model, tokenizer = load_model_and_tokenizer(
        args.model_id,
        precision_mode=args.precision,
        adapter_path=args.adapter_path,
        merge_adapter=args.merge_adapter,
        device_map={"": 0},
        padding_side="left",  # REQUIRED for batched decoder-only generation
        attn_implementation="sdpa",
    )
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model, tokenizer


def _weights_memory_bytes(model) -> int:
    """Sum the storage bytes of CUDA-resident parameter tensors (packed for 4-bit)."""
    return sum(
        p.data.element_size() * p.data.numel()
        for p in model.parameters()
        if p.data.is_cuda
    )


def trim_question_marker(text: str, enabled: bool) -> str:
    """Drop a hallucinated follow-up question and trailing whitespace.

    For few-shot prompts the model often continues the pattern after answering;
    the text is cut at the first ``"\\nQuestion:"`` and at a ``"Question:"``
    that starts within the first 80 characters. Everything before the cut is
    kept unchanged.
    """
    if enabled:
        idx = text.find(QUESTION_MARKER)
        if idx != -1:
            text = text[:idx]
        idx = text.find("Question:")
        if idx != -1 and idx < 80:
            text = text[:idx]
    return text.rstrip()


def count_generated_tokens(gen_rows, pad_token_id: int) -> List[int]:
    """Non-pad token count per sequence (the terminal EOS is pad and is not counted)."""
    return gen_rows.ne(pad_token_id).sum(dim=1).tolist()


def finish_flags(gen_rows, eos_token_id: Optional[int], pad_token_id: int) -> Dict[str, List[bool]]:
    """Per-sequence ``finished_by_eos`` / ``hit_length_limit`` flags from token ids."""
    if eos_token_id is None:
        is_eos = gen_rows.eq(pad_token_id)
    else:
        is_eos = gen_rows.eq(int(eos_token_id))
    hit_limit = (~is_eos.any(dim=1)).tolist() if eos_token_id == pad_token_id else (
        (~is_eos.any(dim=1)) & (~gen_rows.eq(pad_token_id).any(dim=1))
    ).tolist()
    return {
        "finished_by_eos": [not bool(h) for h in hit_limit],
        "hit_length_limit": [bool(h) for h in hit_limit],
    }


def _valid_row(row: Dict[str, Any], records: Dict[int, Dict[str, Any]]) -> bool:
    if not isinstance(row, dict):
        return False
    idx = row.get("idx")
    if not isinstance(idx, int) or idx not in records:
        return False
    return all(field in row for field in PRED_FIELDS) and (
        str(row.get("question")) == str(records[idx]["question"])
    )


def load_completed(
    preds_path: Path, records: Dict[int, Dict[str, Any]]
) -> Dict[int, Dict[str, Any]]:
    """Load previously written predictions, keeping the first row per ``idx``.

    Rows whose ``idx`` is outside the requested record set, or whose question
    does not match (e.g. a different split was evaluated before), are ignored
    so ``--resume`` can never mix incompatible runs.
    """
    if not preds_path.exists():
        return {}
    completed: Dict[int, Dict[str, Any]] = {}
    duplicates = invalid = 0
    for row in read_jsonl(str(preds_path)):
        if not _valid_row(row, records):
            invalid += 1
            continue
        if row["idx"] in completed:
            duplicates += 1
            continue
        completed[int(row["idx"])] = row
    if duplicates or invalid:
        print(
            f"[resume] Ignored {duplicates} duplicate and {invalid} out-of-range/mismatched "
            f"rows in {preds_path}"
        )
    print(f"[resume] Loaded {len(completed)} predictions from {preds_path}")
    return completed


def sorted_rows(completed: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicated predictions ordered by ``idx``."""
    return [completed[idx] for idx in sorted(completed)]


def build_metrics(
    args: argparse.Namespace,
    all_preds: List[Dict[str, Any]],
    *,
    total_gen_tokens: int,
    total_eval_sec: float,
    weight_bytes: int,
    load_vram: Dict[str, float],
    vram: Dict[str, float],
    env_info: Dict[str, Any],
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
    trim_enabled: bool,
) -> Dict[str, Any]:
    from src.common import bytes_to_gib

    n_done = len(all_preds)
    n_correct = sum(1 for p in all_preds if p["correct"])
    parse_counts = Counter(str(p.get("parse_mode", "unknown")) for p in all_preds)
    # "hash_tag" (#### n) and "phrase_or_box" (\boxed{n} / "the answer is n")
    # are the two explicitly formatted answer modes from data_utils.
    fmt_compliant = sum(
        1 for p in all_preds if p.get("parse_mode") in ("hash_tag", "phrase_or_box")
    )
    max_new = args.max_new_tokens
    hit_limit = sum(1 for p in all_preds if _hit_length_limit(p, max_new))
    weight_gib = bytes_to_gib(weight_bytes)

    def peak(key: str) -> float:
        return round(vram.get(f"{key}_gib", vram.get(f"{key}_gb", 0.0)), 4)

    return {
        "exp_name": args.exp_name,
        "model_id": args.model_id,
        "precision": args.precision,
        "adapter_path": args.adapter_path,
        "merge_adapter": args.merge_adapter,
        "few_shot": args.few_shot,
        "split": args.split,
        "num_samples": n_done,
        "batch_size": args.batch_size,
        "max_new_tokens": max_new,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        "question_marker_trimmed": trim_enabled,
        "num_hit_length_limit": hit_limit,
        "gen_tokens_definition": (
            "non-pad tokens of the continuation; the terminal EOS is not counted when "
            "pad_token_id == eos_token_id, so a generation that used the whole budget has "
            "gen_tokens == max_new_tokens"
        ),
        "exact_match_acc": round(n_correct / max(n_done, 1), 6),
        "strict_hash_acc": round(
            sum(1 for p in all_preds if "####" in str(p.get("raw_output", "")) and p["correct"])
            / max(n_done, 1),
            6,
        ),
        "format_compliance_rate": round(fmt_compliant / max(n_done, 1), 6),
        "parse_mode_counts": dict(parse_counts),
        "avg_gen_tokens": round(total_gen_tokens / max(n_done, 1), 2),
        "total_gen_tokens": total_gen_tokens,
        "total_eval_sec": round(total_eval_sec, 3),
        "samples_per_sec": round(n_done / max(total_eval_sec, 1e-9), 3),
        "tokens_per_sec": round(total_gen_tokens / max(total_eval_sec, 1e-9), 3),
        "weight_memory_bytes": int(weight_bytes),
        "weight_memory_gib": round(weight_gib, 4),
        "weight_memory_gb": round(weight_gib, 4),  # legacy alias: value is GiB
        "model_load_vram": load_vram,
        "peak_vram_allocated_gib": peak("max_allocated"),
        "peak_vram_reserved_gib": peak("max_reserved"),
        "peak_vram_allocated_gb": peak("max_allocated"),  # legacy alias: value is GiB
        "peak_vram_reserved_gb": peak("max_reserved"),  # legacy alias: value is GiB
        "env_info": env_info,
    }


def _hit_length_limit(pred: Dict[str, Any], max_new_tokens: int) -> bool:
    if "hit_length_limit" in pred:
        return bool(pred["hit_length_limit"])
    gen_tokens = pred.get("gen_tokens")
    return isinstance(gen_tokens, (int, float)) and gen_tokens >= max_new_tokens


def run_generation(
    model,
    tokenizer,
    records: List[Dict[str, Any]],
    completed: Dict[int, Dict[str, Any]],
    preds_path: Path,
    *,
    args: argparse.Namespace,
    trim_enabled: bool,
) -> int:
    """Generate the missing predictions; returns the total generated-token count."""
    import torch

    pending = [r for r in records if r["idx"] not in completed]
    total_gen_tokens = sum(int(p.get("gen_tokens") or 0) for p in completed.values())
    if not pending:
        print("[resume] All samples already evaluated.")
        return total_gen_tokens

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        prompts = [build_prompt(r["question"], args.few_shot) for r in batch]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048
        ).to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                **encoded,
                do_sample=False,
                temperature=None,
                top_p=None,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
                use_cache=True,
            )

        gen = outputs[:, encoded["input_ids"].shape[1]:]
        gen_token_counts = count_generated_tokens(gen, pad_id)
        flags = finish_flags(gen, eos_id, pad_id)
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)

        for row, raw_text, n_tokens, by_eos, hit_limit in zip(
            batch,
            texts,
            gen_token_counts,
            flags["finished_by_eos"],
            flags["hit_length_limit"],
        ):
            cleaned = trim_question_marker(raw_text, trim_enabled)
            pred_answer, parse_mode = extract_gsm8k_answer(cleaned)
            completed[int(row["idx"])] = {
                "idx": int(row["idx"]),
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "raw_output": cleaned,
                "pred_answer": pred_answer,
                "parse_mode": parse_mode,
                "correct": bool(answers_match(pred_answer, row["gold_answer"])),
                "gen_tokens": int(n_tokens),
                "finished_by_eos": bool(by_eos),
                "hit_length_limit": bool(hit_limit),
            }
            total_gen_tokens += int(n_tokens)

        # Crash-safe checkpoint: rewrite the complete deduplicated, idx-sorted set
        # atomically. No append is used, so a crash can never duplicate a row.
        write_jsonl(sorted_rows(completed), str(preds_path))
    return total_gen_tokens


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    import torch

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / f"{args.exp_name}_preds.jsonl"
    metrics_path = out_dir / f"{args.exp_name}_metrics.json"

    set_seed(42)
    reset_vram_stats()

    env_info = collect_env_info()
    model, tokenizer = load_model(args)
    weight_bytes = _weights_memory_bytes(model)
    load_vram = get_vram_stats() if torch.cuda.is_available() else {}

    # ---------------- Data ----------------
    splits = prepare_gsm8k_splits(args.data_dir)
    split_key = "test" if args.split == "test" else "validation"
    split = splits.get(split_key, splits.get(args.split))
    if split is None:
        raise ValueError(f"Split '{args.split}' not found; available: {list(splits.keys())}")

    records: Dict[int, Dict[str, Any]] = {}
    for idx, row in enumerate(split):
        gold, _ = extract_gsm8k_answer(row.get("answer", ""))
        records[idx] = {
            "idx": idx,
            "question": row.get("question", ""),
            "gold_answer": gold,
            "raw_answer": row.get("answer", ""),
        }
    if args.max_samples > 0:
        records = {k: v for k, v in records.items() if k < args.max_samples}

    trim_enabled = {
        "auto": bool(args.few_shot),
        "always": True,
        "never": False,
    }[args.trim_question_marker]

    # ---------------- Resume support ----------------
    if not args.resume and preds_path.exists():
        # Fresh run: start from a clean prediction file.
        preds_path.unlink()
    completed: Dict[int, Dict[str, Any]] = {}
    if args.resume and preds_path.exists():
        try:
            completed = load_completed(preds_path, records)
        except Exception as exc:
            print(f"[resume] Could not read {preds_path}: {exc}")

    # ---------------- Generation ----------------
    t0 = time.perf_counter()
    total_gen_tokens = run_generation(
        model, tokenizer, list(records.values()), completed, preds_path,
        args=args, trim_enabled=trim_enabled,
    )
    total_eval_sec = time.perf_counter() - t0

    all_preds = sorted_rows(completed)
    vram = get_vram_stats() if torch.cuda.is_available() else {}
    metrics = build_metrics(
        args, all_preds, total_gen_tokens=total_gen_tokens, total_eval_sec=total_eval_sec,
        weight_bytes=weight_bytes, load_vram=load_vram, vram=vram, env_info=env_info,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        trim_enabled=trim_enabled,
    )

    # Always rewrite the final file: deduplicated, sorted by idx, atomic.
    write_jsonl(all_preds, str(preds_path))
    save_json(metrics, str(metrics_path))
    print(json.dumps(metrics, indent=2, ensure_ascii=False)[:4000])

    del model, tokenizer, all_preds, completed
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())

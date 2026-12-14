#!/usr/bin/env python3
"""Sliding-window perplexity evaluation on WikiText-2 (test split).

Usage
-----
    python -m src.eval_ppl --model_id Qwen/Qwen2.5-3B --precision bf16
    python -m src.eval_ppl --model_id Qwen/Qwen2.5-3B --precision int4_nf4_dq \
        --adapter_path outputs/qlora_nf4_dq_r16 --output_json results/ppl_qlora.json

The standard non-overlapping-target recipe is used: the token stream is chunked
into windows of ``max_length`` with ``stride`` tokens between window starts, and
only the newly uncovered suffix of each window contributes to the NLL.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.common import (  # noqa: E402
        SUPPORTED_PRECISIONS,
        bytes_to_gib,
        collect_env_info,
        count_parameters,
        get_vram_stats,
        load_model_and_tokenizer,
        reset_vram_stats,
        save_json,
        set_seed,
    )
else:  # executed as a module (python -m src.eval_ppl)
    from .common import (  # noqa: E402
        SUPPORTED_PRECISIONS,
        bytes_to_gib,
        collect_env_info,
        count_parameters,
        get_vram_stats,
        load_model_and_tokenizer,
        reset_vram_stats,
        save_json,
        set_seed,
    )

LOGGER = logging.getLogger("eval_ppl")

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B"
WIKITEXT_ID = "Salesforce/wikitext"
WIKITEXT_CONFIG = "wikitext-2-raw-v1"
WIKITEXT_SPLIT = "test"


def _model_device(model) -> Any:
    import torch

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_wikitext_text() -> tuple[str, int]:
    """Return the concatenated WikiText-2 test text and document count."""
    from datasets import load_dataset

    dataset = load_dataset(WIKITEXT_ID, WIKITEXT_CONFIG, split=WIKITEXT_SPLIT)
    documents = [str(text) for text in dataset["text"]]
    text = "\n\n".join(documents)
    return text, len(documents)


def evaluate_perplexity(
    model,
    tokenizer,
    text: str,
    max_length: int = 1024,
    stride: int = 512,
    max_tokens: int | None = None,
    device: Any = None,
) -> dict[str, Any]:
    """Compute sliding-window NLL/PPL for ``text``.

    Only target tokens that were not scored by a previous window contribute to
    the loss; the shared context is masked with ``-100``. The exact number of
    scored labels is taken from the shifted label tensor, so no token is double
    counted and the first token (which has no context) is excluded.
    """
    import torch

    if max_length < 2:
        raise ValueError("max_length must be >= 2")
    if stride < 1 or stride > max_length:
        raise ValueError("stride must satisfy 1 <= stride <= max_length")
    if device is None:
        device = _model_device(model)

    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    )["input_ids"]
    if max_tokens is not None:
        if max_tokens < 2:
            raise ValueError("max_tokens must be >= 2")
        encoded = encoded[:, :max_tokens]

    total_tokens = int(encoded.size(1))
    if total_tokens < 2:
        raise ValueError(f"Not enough tokens to evaluate perplexity: {total_tokens}")

    nll_sum = 0.0
    scored_tokens = 0
    windows = 0
    window_nll: list[float] = []
    prev_end = 0

    model.eval()
    with torch.inference_mode():
        for begin in range(0, total_tokens, stride):
            end = min(begin + max_length, total_tokens)
            if end <= prev_end:
                continue
            target_len = end - prev_end

            input_ids = encoded[:, begin:end].to(device)
            target_ids = input_ids.clone()
            target_ids[:, :-target_len] = -100

            outputs = model(input_ids=input_ids, labels=target_ids)
            valid_labels = int((target_ids[:, 1:] != -100).sum().item())
            if valid_labels <= 0:
                prev_end = end
                continue

            window_loss = float(outputs.loss.detach().float().item())
            nll = window_loss * valid_labels
            nll_sum += nll
            scored_tokens += valid_labels
            windows += 1
            window_nll.append(round(nll, 6))
            prev_end = end

            if end >= total_tokens:
                break

    if scored_tokens == 0:
        raise RuntimeError("No tokens were scored; check max_length/stride.")

    mean_nll = nll_sum / scored_tokens
    ppl = math.exp(mean_nll) if mean_nll < 709 else float("inf")

    return {
        "ppl": ppl if math.isfinite(ppl) else None,
        "nll": nll_sum,
        "nll_per_token": mean_nll,
        "total_tokens": total_tokens,
        "scored_tokens": scored_tokens,
        "windows": windows,
        "window_nll": window_nll,
        "ppl_overflow": not math.isfinite(ppl),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sliding-window WikiText-2 perplexity for (quantized) causal LMs."
    )
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--precision", choices=SUPPORTED_PRECISIONS, default="bf16")
    parser.add_argument("--adapter_path", default=None, help="Optional PEFT adapter dir.")
    parser.add_argument(
        "--merge_adapter",
        action="store_true",
        help="Merge the adapter (bf16/fp16 only; rejected for 4/8-bit models).",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Evaluate only the first N tokens (default: full WikiText-2 test).",
    )
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument(
        "--output_json",
        default=None,
        help="Result path (default: results/wikitext2_ppl_<precision>[_adapter].json).",
    )
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--padding_side", default="right", choices=["left", "right"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser


def _default_output_path(args: argparse.Namespace) -> Path:
    suffix = args.precision
    if args.adapter_path:
        adapter_name = Path(args.adapter_path).resolve().parent.name or "adapter"
        suffix += f"_{adapter_name}"
    if args.merge_adapter:
        suffix += "_merged"
    return Path("results") / f"wikitext2_ppl_{suffix}.json"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    set_seed(args.seed)

    output_path = Path(args.output_json) if args.output_json else _default_output_path(args)

    LOGGER.info("Loading WikiText-2 test split ...")
    text, num_documents = load_wikitext_text()
    LOGGER.info("WikiText-2: %d documents, %d characters", num_documents, len(text))

    LOGGER.info("Loading %s (%s) ...", args.model_id, args.precision)
    model, tokenizer = load_model_and_tokenizer(
        model_id=args.model_id,
        precision_mode=args.precision,
        adapter_path=args.adapter_path,
        merge_adapter=args.merge_adapter,
        device_map=args.device_map,
        padding_side=args.padding_side,
    )

    # Inference only. Freezing every parameter makes `trainable_parameters` an
    # honest 0: bitsandbytes Params4bit tensors are created with requires_grad
    # enabled, which previously inflated this field for quantized models.
    model.requires_grad_(False)
    model.eval()
    param_stats = count_parameters(model)
    weight_gib = bytes_to_gib(param_stats["weight_memory_bytes"])
    LOGGER.info(
        "Weights: %.3f GB (%.3f GiB) | total params: %d | trainable: %d (%.4f%%)",
        param_stats["weight_memory_gb"],
        weight_gib,
        param_stats["total"],
        param_stats["trainable"],
        param_stats["trainable_pct"],
    )

    reset_vram_stats()
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = evaluate_perplexity(
        model,
        tokenizer,
        text,
        max_length=args.max_length,
        stride=args.stride,
        max_tokens=args.max_tokens,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_time_s = time.perf_counter() - start
    vram = get_vram_stats()

    metrics = {
        "ppl": result["ppl"],
        "nll": result["nll"],
        "nll_per_token": result["nll_per_token"],
        "total_tokens": result["total_tokens"],
        "scored_tokens": result["scored_tokens"],
        "windows": result["windows"],
        "eval_time_s": round(eval_time_s, 4),
        "tokens_per_s": round(result["scored_tokens"] / eval_time_s, 2)
        if eval_time_s > 0
        else None,
        "weight_memory_bytes": param_stats["weight_memory_bytes"],
        "weight_memory_gb": param_stats["weight_memory_gb"],
        "weight_memory_gib": round(weight_gib, 6),
        "peak_vram_gib": vram["max_allocated_gib"],
        "peak_vram_gb": vram["max_allocated_gib"],  # legacy alias: value is GiB
        "peak_vram_reserved_gib": vram["max_reserved_gib"],
        "ppl_overflow": result["ppl_overflow"],
    }

    payload = {
        "script": "src/eval_ppl.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "env": collect_env_info(),
        "model": {
            "model_id": args.model_id,
            "precision": args.precision,
            "adapter_path": args.adapter_path,
            "merge_adapter": args.merge_adapter,
            "total_parameters": param_stats["total"],
            "trainable_parameters": param_stats["trainable"],
            "trainable_pct": param_stats["trainable_pct"],
            "weight_memory_bytes": param_stats["weight_memory_bytes"],
            "weight_memory_gb": param_stats["weight_memory_gb"],
            "weight_memory_gib": round(weight_gib, 6),
            "quant_state_memory_bytes": param_stats["quant_state_memory_bytes"],
            "tokenizer_vocab_size": len(tokenizer),
        },
        "dataset": {
            "id": WIKITEXT_ID,
            "config": WIKITEXT_CONFIG,
            "split": WIKITEXT_SPLIT,
            "documents": num_documents,
            "characters": len(text),
        },
        "config": {
            "max_length": args.max_length,
            "stride": args.stride,
            "max_tokens": args.max_tokens,
            "padding_side": args.padding_side,
        },
        "metrics": metrics,
        "vram": vram,
        "window_nll": result["window_nll"],
    }

    save_json(payload, output_path)

    print(json.dumps({
        "output_json": str(output_path),
        "precision": args.precision,
        "ppl": metrics["ppl"],
        "nll": round(metrics["nll"], 4),
        "total_tokens": metrics["total_tokens"],
        "scored_tokens": metrics["scored_tokens"],
        "eval_time_s": metrics["eval_time_s"],
        "weight_memory_gb": metrics["weight_memory_gb"],
        "peak_vram_gb": metrics["peak_vram_gb"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

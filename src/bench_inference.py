#!/usr/bin/env python3
"""Decode/prefill latency, throughput and roofline benchmark for causal LMs.

Measures, for a given model + precision configuration:
    (a) static weight memory and total VRAM after load
    (b) prefill TTFT (mean/std/p50/p95) and prefill throughput per prompt length
    (c) decode TPOT, decode throughput, per-phase peak VRAM, and the effective
        memory bandwidth (decimal GB/s) implied by a KV-cache-aware roofline
        model (weights + dequantization metadata + GQA KV cache per step).

Uses ``torch.cuda.Event`` + ``torch.cuda.synchronize()`` throughout for
accurate GPU-only timing (host launch overhead is excluded). Peak-memory
counters are reset right before each timed region (after warm-up, without
flushing the allocator cache) so the reported peaks are per-phase.

Example::

    python3 src/bench_inference.py --model_id Qwen/Qwen2.5-3B \
        --precision bf16 --prefill_lens 128,512,1024 \
        --decode_batches 1,4,8,16 --output_json results/bench/bf16.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    from src.common import (
        SUPPORTED_PRECISIONS,
        collect_env_info,
        get_vram_stats,
        load_model_and_tokenizer,
        quant_state_bytes,
        reset_vram_stats,
        save_json,
        set_seed,
    )
    from src.roofline import (
        BYTES_PER_GB,
        BYTES_PER_GIB,
        L4_PEAK_BW_GBS,
        decode_bytes_moved,
        effective_bandwidth_gbs,
        kv_cache_bytes_for_config,
        pct_of_peak,
    )
except ImportError as exc:  # pragma: no cover
    raise SystemExit("src/common.py and src/roofline.py are required but could not be imported.") from exc

import torch  # noqa: E402


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B")
    p.add_argument("--precision", choices=list(SUPPORTED_PRECISIONS), default="bf16")
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--merge_adapter", action="store_true")
    p.add_argument("--prefill_lens", default="128,512,1024")
    p.add_argument("--decode_batches", default="1,4,8,16")
    p.add_argument("--decode_prompt_len", type=int, default=256)
    p.add_argument("--decode_new_tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument(
        "--peak_bw_gbs", type=float, default=L4_PEAK_BW_GBS,
        help="Nominal memory bandwidth of the GPU in decimal GB/s (NVIDIA L4: 300).",
    )
    p.add_argument(
        "--no_quant_metadata", action="store_true",
        help="Exclude bitsandbytes quant_state (absmax/code/offset) bytes from bytes moved per step.",
    )
    p.add_argument("--output_json", default="results/bench.json")
    p.add_argument("--exp_name", default="bench")
    return p.parse_args(argv)


def _parse_int_csv(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_kv_dtype(precision: str, torch_module: Any = None):
    """KV-cache dtype for a precision mode: FP16 for fp16/int8_*, BF16 otherwise.

    8-bit kernels run with FP16 activations; 4-bit kernels and the dense
    dtypes run with BF16 activations, and ``DynamicCache`` stores K/V in the
    activation dtype. Packed/quantized dtypes such as ``uint8`` are rejected:
    inferring the dtype from the first parameter would silently halve the
    KV estimate for 4-bit models.
    """
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}")
    torch_module = torch_module or torch
    dtype = torch_module.float16 if precision in ("fp16", "int8_t6", "int8_t0") else torch_module.bfloat16
    assert_kv_dtype(dtype, torch_module)
    return dtype


def assert_kv_dtype(dtype, torch_module: Any = None) -> None:
    """Raise unless ``dtype`` is a 16-bit float (never a packed uint8 dtype)."""
    torch_module = torch_module or torch
    name = str(dtype).replace("torch.", "")
    if dtype == torch_module.uint8 or torch_module.empty((), dtype=dtype).element_size() != 2:
        raise ValueError(
            f"invalid KV cache dtype {name}: expected a 16-bit float dtype, got element size "
            f"{torch_module.empty((), dtype=dtype).element_size()} byte(s). Quantized/packed "
            "dtypes such as uint8 must not be used for the KV-cache estimate."
        )


def load_model(args: argparse.Namespace):
    model, tokenizer = load_model_and_tokenizer(
        args.model_id,
        precision_mode=args.precision,
        adapter_path=args.adapter_path,
        merge_adapter=args.merge_adapter,
        device_map={"": 0},
        padding_side="left",
        attn_implementation="sdpa",
    )
    model.eval()
    model.requires_grad_(False)
    if hasattr(model, "config"):
        model.config.use_cache = True
    return model, tokenizer


def _weights_memory_bytes(model: torch.nn.Module) -> int:
    """Sum actual CUDA parameter storage bytes (quantized params are packed)."""
    return sum(
        p.data.element_size() * p.data.numel()
        for p in model.parameters()
        if p.data.is_cuda
    )


def _time_event_fn(fn) -> float:
    """Time a GPU function using CUDA events; returns milliseconds."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def _stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def _percentile(p: float) -> float:
        if n == 1:
            return ordered[0]
        k = (n - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return ordered[int(k)]
        return ordered[f] * (c - k) + ordered[c] * (k - f)

    return {
        "mean": round(statistics.mean(values), 4),
        "std": round(statistics.pstdev(values) if n > 1 else 0.0, 4),
        "p50": round(_percentile(0.50), 4),
        "p95": round(_percentile(0.95), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


def _oom_clear() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _peak_vram_gib() -> Dict[str, float]:
    stats = get_vram_stats()
    return {
        "peak_vram_allocated_gib": round(stats.get("max_allocated_gib", 0.0), 4),
        "peak_vram_reserved_gib": round(stats.get("max_reserved_gib", 0.0), 4),
    }


def bench_prefill(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_len: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """Time a single forward pass over a batch of ``prompt_len`` tokens."""
    result: Dict[str, Any] = {"prompt_len": prompt_len, "batch_size": 1, "oom": False}
    try:
        # Prepare a fixed (batch=1) long-enough prompt; trim to exact token count.
        base_text = "The quick brown fox jumps over the lazy dog. " * (prompt_len + 16)
        ids = tokenizer(base_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :prompt_len]
        if ids.shape[1] < prompt_len:
            pad = torch.full((1, prompt_len - ids.shape[1]), tokenizer.eos_token_id or 0, dtype=torch.long)
            ids = torch.cat([ids, pad], dim=1)
        ids = ids.to("cuda")

        # Warmup (not timed).
        for _ in range(max(warmup, 0)):
            with torch.inference_mode():
                model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True)
        torch.cuda.synchronize()
        # Per-phase peak: reset counters only, keep the allocator cache warm.
        reset_vram_stats(flush_cache=False)

        def _run_prefill(inp=ids) -> None:
            model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=True)

        times_ms: List[float] = []
        for _ in range(max(iters, 1)):
            times_ms.append(_time_event_fn(_run_prefill))

        stats = _stats(times_ms)
        peak = _peak_vram_gib()
        result.update(
            {
                "ttft_ms": stats,
                "prefill_throughput_tok_s": round(prompt_len / (stats["mean"] / 1000.0), 2),
                "times_ms": times_ms,
                **peak,
                # Legacy aliases kept for older readers; the values are GiB.
                "peak_vram_allocated_gb": peak["peak_vram_allocated_gib"],
                "peak_vram_reserved_gb": peak["peak_vram_reserved_gib"],
            }
        )
        del ids
    except torch.cuda.OutOfMemoryError:
        result["oom"] = True
        result["error"] = "CUDA OOM during prefill"
        _oom_clear()
    except Exception as exc:  # noqa: BLE001 - report and continue
        result["error"] = f"{type(exc).__name__}: {exc}"
        _oom_clear()
    return result


def bench_decode(
    model: torch.nn.Module,
    tokenizer: Any,
    batch: int,
    prompt_len: int,
    new_tokens: int,
    warmup: int,
    iters: int,
    weight_bytes: int,
    kv_elem_bytes: int,
    quant_meta_bytes: int = 0,
    peak_bw_gbs: float = L4_PEAK_BW_GBS,
) -> Dict[str, Any]:
    """Time autoregressive decode with KV cache and derive roofline metrics."""
    result: Dict[str, Any] = {
        "batch_size": batch, "prompt_len": prompt_len, "new_tokens": new_tokens, "oom": False,
    }
    try:
        # Fixed prompt: EOS-filled tokens are fine for pure timing.
        tok_id = tokenizer.eos_token_id or 0
        ids = torch.full((batch, prompt_len), tok_id, dtype=torch.long, device="cuda")
        attn = torch.ones_like(ids)

        def _one_decode_run(inp=ids, mask=attn) -> None:
            with torch.inference_mode():
                past = None
                # Prefill (not timed here; TTFT is measured separately).
                out = model(input_ids=inp, attention_mask=mask, use_cache=True)
                past = out.past_key_values
                next_id = torch.full((batch, 1), tok_id, dtype=torch.long, device=inp.device)
                for _ in range(new_tokens):
                    out = model(input_ids=next_id, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    next_id = out.logits[:, -1:, :].argmax(dim=-1)
            del past

        # Warmup runs (not timed).
        for _ in range(max(warmup, 0)):
            _one_decode_run()
        torch.cuda.synchronize()
        # Per-phase peak: reset counters only, keep the allocator cache warm.
        reset_vram_stats(flush_cache=False)

        times_ms: List[float] = []
        for _ in range(max(iters, 1)):
            times_ms.append(_time_event_fn(_one_decode_run))

        stats = _stats(times_ms)
        tpot_ms = stats["mean"] / max(new_tokens, 1)
        total_tokens = batch * new_tokens
        decode_tps = total_tokens / (stats["mean"] / 1000.0)
        per_req_tps = new_tokens / (stats["mean"] / 1000.0)

        # Roofline: weights (+ dequantization metadata) + GQA KV cache read once per
        # decode step. All quantities are bytes; bandwidth is decimal GB/s.
        kv_bytes = kv_cache_bytes_for_config(
            getattr(model, "config", None), batch, prompt_len + new_tokens, kv_elem_bytes
        )
        moved_bytes = decode_bytes_moved(weight_bytes, kv_bytes, quant_meta_bytes)
        bandwidth_gbs = effective_bandwidth_gbs(moved_bytes, tpot_ms)
        peak = _peak_vram_gib()

        result.update(
            {
                "tpot_ms": round(tpot_ms, 4),
                "tpot_std_ms": round(stats["std"] / max(new_tokens, 1), 4),
                "decode_latency_ms": stats,
                "decode_throughput_tok_s": round(decode_tps, 2),
                "per_request_tok_s": round(per_req_tps, 2),
                "num_layers": int(getattr(getattr(model, "config", None), "num_hidden_layers", 0) or 0),
                "kv_cache_elem_bytes": kv_elem_bytes,
                "kv_cache_bytes": kv_bytes,
                "kv_cache_bytes_approx": kv_bytes,  # legacy name, now GQA-aware
                "weight_bytes": weight_bytes,
                "quant_state_bytes": quant_meta_bytes,
                "bytes_moved_per_step": moved_bytes,
                "estimated_effective_bandwidth_gbs": round(bandwidth_gbs, 2),
                "pct_of_l4_peak_bw": round(pct_of_peak(bandwidth_gbs, peak_bw_gbs), 2),
                **peak,
                # Legacy aliases kept for older readers; the values are GiB.
                "peak_vram_allocated_gb": peak["peak_vram_allocated_gib"],
                "peak_vram_reserved_gb": peak["peak_vram_reserved_gib"],
                "times_ms": times_ms,
            }
        )
        del ids, attn
    except torch.cuda.OutOfMemoryError:
        result["oom"] = True
        result["error"] = "CUDA OOM during decode"
        _oom_clear()
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        _oom_clear()
    return result


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for this benchmark.")

    set_seed(42)
    reset_vram_stats()

    env_info = collect_env_info()
    model, tokenizer = load_model(args)
    weight_bytes = _weights_memory_bytes(model)
    quant_meta_bytes = 0 if args.no_quant_metadata else quant_state_bytes(model)
    load_stats = get_vram_stats()

    # Explicit KV cache dtype (FP16 for fp16/int8_*, BF16 for bf16/int4_*).
    kv_dtype = resolve_kv_dtype(args.precision)
    kv_elem_bytes = torch.empty((), dtype=kv_dtype).element_size()

    weight_gib = weight_bytes / BYTES_PER_GIB
    result: Dict[str, Any] = {
        "exp_name": args.exp_name,
        "model_id": args.model_id,
        "precision": args.precision,
        "adapter_path": args.adapter_path,
        "merge_adapter": args.merge_adapter,
        "env_info": env_info,
        "config": {
            "prefill_lens": _parse_int_csv(args.prefill_lens),
            "decode_batches": _parse_int_csv(args.decode_batches),
            "decode_prompt_len": args.decode_prompt_len,
            "decode_new_tokens": args.decode_new_tokens,
            "warmup": args.warmup,
            "iters": args.iters,
            "kv_cache_dtype": str(kv_dtype).replace("torch.", ""),
            "include_quant_metadata": not args.no_quant_metadata,
        },
        "memory": {
            "weight_bytes": weight_bytes,
            "quant_state_bytes": quant_meta_bytes,
            "weight_memory_gib": round(weight_gib, 4),
            "weight_memory_gb": round(weight_bytes / BYTES_PER_GB, 4),
            "total_vram_after_load_gib": round(load_stats.get("allocated_gib", 0.0), 4),
            "reserved_vram_after_load_gib": round(load_stats.get("reserved_gib", 0.0), 4),
            # Legacy aliases kept for older readers; the values are GiB.
            "weight_memory_gb_legacy_gib": round(weight_gib, 4),
            "total_vram_after_load_gb": round(load_stats.get("allocated_gib", 0.0), 4),
            "reserved_vram_after_load_gb": round(load_stats.get("reserved_gib", 0.0), 4),
        },
        "units": {
            "bandwidth": "decimal GB/s",
            "vram": "GiB",
            "weight_memory_gb": "decimal GB (10^9 bytes); use *_gib for binary GiB",
        },
        "theoretical_peak_bw_gbs": args.peak_bw_gbs,
        "prefill": [],
        "decode": [],
    }

    print("[bench] Prefill sweep ...")
    for plen in _parse_int_csv(args.prefill_lens):
        entry = bench_prefill(model, tokenizer, plen, args.warmup, args.iters)
        result["prefill"].append(entry)
        print(
            f"  prefill len={plen:5d}  TTFT mean={entry.get('ttft_ms', {}).get('mean', 'OOM')} ms  "
            f"tok/s={entry.get('prefill_throughput_tok_s', 'OOM')}"
        )

    print("[bench] Decode sweep ...")
    for batch in _parse_int_csv(args.decode_batches):
        entry = bench_decode(
            model, tokenizer, batch, args.decode_prompt_len, args.decode_new_tokens,
            args.warmup, args.iters, weight_bytes, kv_elem_bytes, quant_meta_bytes, args.peak_bw_gbs,
        )
        result["decode"].append(entry)
        print(
            f"  decode batch={batch:3d}  TPOT={entry.get('tpot_ms', 'OOM')} ms  "
            f"tok/s={entry.get('decode_throughput_tok_s', 'OOM')}  "
            f"BW={entry.get('estimated_effective_bandwidth_gbs', 'OOM')} GB/s"
        )

    out_path = Path(args.output_json)
    save_json(result, str(out_path))
    print(f"[bench] Results written to {out_path}")
    print(json.dumps(result["memory"], indent=2))

    del model, tokenizer
    _oom_clear()
    return 0


if __name__ == "__main__":
    sys.exit(main())

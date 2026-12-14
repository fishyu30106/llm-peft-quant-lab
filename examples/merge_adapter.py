#!/usr/bin/env python3
"""Merge a LoRA adapter into its base model and export a standalone checkpoint.

The base model is loaded in BF16 on CPU (no GPU needed), the adapter is folded
into the weights with ``merge_and_unload()`` and the result is saved as a plain
``Qwen2ForCausalLM`` in safetensors format. The exported directory has no PEFT
or quantization leftovers, so it can be served directly:

    vllm serve <output_dir> --dtype bfloat16
    python -m sglang.launch_server --model-path <output_dir> --dtype bfloat16

Usage::

    python examples/merge_adapter.py \
        --adapter_path results/train/lora_r16_bf16/adapter \
        --output_dir merged_models/lora_r16_bf16

Merging is exact and deterministic for BF16 LoRA: W' = W + (alpha / r) * B @ A.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Optional, Sequence

REQUIRED_FILES = ("config.json", "tokenizer_config.json")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model_id", default="Qwen/Qwen2.5-3B", help="Base model id or local path.")
    p.add_argument("--adapter_path", required=True, help="Directory saved by model.save_pretrained() for the adapter.")
    p.add_argument("--output_dir", required=True, help="Destination for the merged BF16 checkpoint.")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an output directory that already holds a checkpoint.",
    )
    return p.parse_args(argv)


def load_bf16_on_cpu(model_id: str):
    """Load the model in BF16 on CPU (``dtype=`` on transformers >= 5, else ``torch_dtype=``)."""
    import torch
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cpu")
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cpu")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    from peft import PeftModel
    from transformers import AutoTokenizer

    adapter_path = Path(args.adapter_path)
    output_dir = Path(args.output_dir)
    if not (adapter_path / "adapter_config.json").exists():
        print(f"error: {adapter_path} is not a PEFT adapter directory (adapter_config.json missing).", file=sys.stderr)
        return 1
    if (output_dir / "config.json").exists() and not args.overwrite:
        print(f"error: {output_dir} already holds a checkpoint; pass --overwrite to replace it.", file=sys.stderr)
        return 1

    print(f"[merge] Loading {args.model_id} in BF16 on CPU ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = load_bf16_on_cpu(args.model_id)

    print(f"[merge] Attaching adapter {adapter_path} ...")
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)

    print("[merge] merge_and_unload() ...")
    merged = model.merge_and_unload()
    del model
    gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[merge] Saving standalone checkpoint to {output_dir} ...")
    merged.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))
    del merged
    gc.collect()

    missing = [name for name in REQUIRED_FILES if not (output_dir / name).exists()]
    shards = sorted(output_dir.glob("*.safetensors"))
    if missing or not shards:
        print(f"error: incomplete export (missing {missing}, weight shards: {len(shards)}).", file=sys.stderr)
        return 1
    total_gib = sum(shard.stat().st_size for shard in shards) / 1024**3
    print(f"[merge] Done: {len(shards)} weight shard(s), {total_gib:.2f} GiB")
    print(f"[merge] Serve with: vllm serve {output_dir} --dtype bfloat16")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

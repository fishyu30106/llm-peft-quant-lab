#!/usr/bin/env python3
"""Answer GSM8K-style word problems with Qwen2.5-3B and a LoRA adapter.

The base model is loaded in BF16 and the adapter is attached with PEFT. It is
either kept as separate LoRA layers (default) or merged into the base weights
with ``--merge``, which removes the adapter overhead at inference time.
Prompts use the canonical template from ``src.data_utils.format_prompt`` and
decoding is greedy, exactly as in ``src/eval_gsm8k.py``. The final numeric
answer is extracted by ``src.data_utils.extract_gsm8k_answer`` (``#### <number>``
first, then ``\\boxed{}`` / "answer is" phrases, then the last number).

Usage::

    # Adapter kept as separate LoRA layers
    python examples/infer_lora.py \
        --adapter_path results/train/lora_r16_bf16/adapter \
        --question "A bakery bakes 12 trays of 9 muffins and sells 60. How many are left?"

    # Merge the adapter into the BF16 weights first
    python examples/infer_lora.py --adapter_path results/train/lora_r16_bf16/adapter --merge

Omit ``--adapter_path`` to run the unmodified base model as a reference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # allows `python examples/infer_lora.py`
    sys.path.insert(0, str(_REPO_ROOT))

from src.common import load_model_and_tokenizer  # noqa: E402
from src.data_utils import extract_gsm8k_answer, format_prompt  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B"
DEFAULT_QUESTIONS = (
    "A bakery bakes 12 trays of muffins. Each tray holds 9 muffins. "
    "They sell 5 dozen muffins in the morning. How many muffins are left?",
    "Liam saves $7 every weekday and $12 on Saturday. He does not save on Sunday. "
    "How much money does he save in 3 weeks?",
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID, help="Base model id or local path.")
    p.add_argument(
        "--adapter_path",
        default=None,
        help="Directory of a LoRA adapter (e.g. results/train/lora_r16_bf16/adapter).",
    )
    p.add_argument("--merge", action="store_true", help="Merge the adapter into the BF16 base weights.")
    p.add_argument(
        "--question",
        action="append",
        help="Question to answer (repeatable). Defaults to two built-in examples.",
    )
    p.add_argument("--few_shot", action="store_true", help="Prepend the 4-shot exemplars to the prompt.")
    p.add_argument("--max_new_tokens", type=int, default=384)
    p.add_argument("--device_map", default="auto", help="Passed to from_pretrained (default: 'auto').")
    p.add_argument("--verbose", action="store_true", help="Also print the full model output.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    import torch

    questions = args.question or list(DEFAULT_QUESTIONS)

    model, tokenizer = load_model_and_tokenizer(
        args.model_id,
        precision_mode="bf16",
        adapter_path=args.adapter_path,
        merge_adapter=args.merge,
        device_map=args.device_map,
        padding_side="left",  # required for batched decoder-only generation
        attn_implementation="sdpa",
    )
    model.eval()
    if not args.adapter_path:
        print("[infer] No --adapter_path given; running the base model without an adapter.")

    prompts = [format_prompt(question, few_shot=args.few_shot) for question in questions]
    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        outputs = model.generate(
            **encoded,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    texts = tokenizer.batch_decode(outputs[:, encoded["input_ids"].shape[1]:], skip_special_tokens=True)

    for question, text in zip(questions, texts):
        answer, parse_mode = extract_gsm8k_answer(text)
        if args.verbose:
            print(f"Question: {question.strip()}\n{text.rstrip()}\n")
        print(f"Question: {question.strip()}")
        print(f"Answer:   {answer if answer is not None else '<no number found>'} (parsed via {parse_mode})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

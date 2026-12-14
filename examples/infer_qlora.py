#!/usr/bin/env python3
"""Answer GSM8K-style word problems with a 4-bit NF4 base and a QLoRA adapter.

The base model is quantized on the fly by bitsandbytes (NF4 with double
quantization, BF16 compute dtype - the same ``BitsAndBytesConfig`` that
``src.common.build_quantization_config("int4_nf4_dq")`` returns) and the QLoRA
adapter is attached unmerged, because merging into 4-bit weights is not
defined. Prompts use ``src.data_utils.format_prompt`` and decoding is greedy.
Requires a CUDA GPU; bitsandbytes has no CPU kernel for 4-bit inference.

Usage::

    python examples/infer_qlora.py \
        --adapter_path results/train/qlora_r16_nf4dq/adapter \
        --question "A train travels 84 km in 1.5 hours. At the same speed, how far in 4 hours?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # allows `python examples/infer_qlora.py`
    sys.path.insert(0, str(_REPO_ROOT))

from src.data_utils import extract_gsm8k_answer, format_prompt  # noqa: E402

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B"
DEFAULT_QUESTIONS = (
    "A train travels 84 km in 1.5 hours. At the same average speed, how far does it travel in 4 hours?",
    "A crate contains 8 boxes. Each box contains 6 packs, and each pack contains 15 pencils. "
    "If 37 pencils are damaged, how many pencils are in good condition?",
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model_id", default=DEFAULT_MODEL_ID, help="Base model id or local path.")
    p.add_argument(
        "--adapter_path",
        required=True,
        help="Directory of a QLoRA adapter (e.g. results/train/qlora_r16_nf4dq/adapter).",
    )
    p.add_argument("--question", action="append", help="Question to answer (repeatable).")
    p.add_argument("--few_shot", action="store_true", help="Prepend the 4-shot exemplars to the prompt.")
    p.add_argument("--max_new_tokens", type=int, default=384)
    p.add_argument("--verbose", action="store_true", help="Also print the full model output.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        print("error: 4-bit NF4 inference needs a CUDA GPU with bitsandbytes.", file=sys.stderr)
        return 1

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    questions = args.question or list(DEFAULT_QUESTIONS)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=False)
    model.eval()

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

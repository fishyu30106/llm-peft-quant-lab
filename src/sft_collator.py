"""Completion-only SFT dataset and padding collator.

Importing this module needs neither ``transformers`` nor a GPU; torch is only
required to turn a padded batch into tensors (:class:`MaskedCollator`), and the
pure-Python helpers (:func:`build_example`, :func:`pad_batch`) can be unit
tested without torch.

Label layout for one example::

    input_ids = prompt_ids + completion_ids + [eos_id]
    labels    = [-100] * len(prompt_ids) + completion_ids + [eos_id]

so the cross-entropy loss is computed over the assistant answer and the
terminating EOS token only.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

DEFAULT_MIN_PROMPT_TOKENS = 8
LABEL_PAD_TOKEN_ID = -100
OVERLONG_POLICIES = ("drop", "truncate")


def resolve_eos_id(tokenizer: Any) -> int:
    """Return the id used as the supervised stop token (EOS).

    Falls back to ``pad_token_id`` and finally to ``0``; both fallbacks emit a
    ``RuntimeWarning`` because they silently change what the model is trained
    to emit at the end of an answer.
    """
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        return int(eos_id)
    pad_id = tokenizer.pad_token_id
    if pad_id is not None:
        warnings.warn(
            "tokenizer.eos_token_id is None; using pad_token_id=%d as the "
            "supervised stop token. Set tokenizer.eos_token for correct stopping "
            "behaviour." % pad_id,
            RuntimeWarning,
            stacklevel=3,
        )
        return int(pad_id)
    warnings.warn(
        "tokenizer has neither eos_token_id nor pad_token_id; falling back to "
        "token id 0 as the supervised stop token. This is almost certainly not a "
        "real EOS token - set tokenizer.eos_token before training.",
        RuntimeWarning,
        stacklevel=3,
    )
    return 0


def build_example(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    eos_id: int,
    max_length: int,
    min_prompt_tokens: int = DEFAULT_MIN_PROMPT_TOKENS,
    on_overlong: str = "drop",
) -> Optional[Dict[str, List[int]]]:
    """Tokenize one (prompt, completion) pair into ``input_ids``/``labels``.

    Truncation policy:

    * If the *prompt* is too long it is truncated from the left (the tail with
      the ``Answer:`` cue is kept) so the full completion always fits. This is
      the only truncation that occurs for ordinary GSM8K examples.
    * If the *completion* is so long that keeping it would leave fewer than
      ``min_prompt_tokens`` prompt tokens, a ``RuntimeWarning`` is emitted and
      the example is either dropped (``on_overlong="drop"``, default) or kept
      with the completion right-truncated to leave ``min_prompt_tokens`` prompt
      tokens (``on_overlong="truncate"``). An empty prompt is never produced.

    Returns ``None`` when the example is dropped.
    """
    if on_overlong not in OVERLONG_POLICIES:
        raise ValueError(f"on_overlong must be one of {OVERLONG_POLICIES}, got {on_overlong!r}")
    if min_prompt_tokens < 1:
        raise ValueError("min_prompt_tokens must be >= 1")
    if max_length < min_prompt_tokens + 2:
        raise ValueError("max_length must leave room for the prompt, a completion and EOS")

    prompt_ids = list(prompt_ids)
    completion_ids = list(completion_ids)
    budget = max_length - 1  # one slot reserved for EOS
    max_completion = budget - min_prompt_tokens

    if len(completion_ids) > max_completion:
        warnings.warn(
            "completion has %d tokens, which leaves fewer than %d prompt tokens "
            "at max_length=%d; %s the example." % (
                len(completion_ids), min_prompt_tokens, max_length,
                "dropping" if on_overlong == "drop" else "right-truncating the completion of",
            ),
            RuntimeWarning,
            stacklevel=3,
        )
        if on_overlong == "drop":
            return None
        completion_ids = completion_ids[:max_completion]

    room = budget - len(completion_ids)
    if len(prompt_ids) > room:
        prompt_ids = prompt_ids[-room:]

    input_ids = prompt_ids + completion_ids + [int(eos_id)]
    labels = [LABEL_PAD_TOKEN_ID] * len(prompt_ids) + completion_ids + [int(eos_id)]
    return {"input_ids": input_ids, "labels": labels, "num_prompt_tokens": len(prompt_ids),
            "num_completion_tokens": len(completion_ids)}


def pad_batch(
    features: Sequence[Dict[str, Sequence[int]]],
    *,
    pad_token_id: int,
    label_pad_token_id: int = LABEL_PAD_TOKEN_ID,
    pad_to_multiple_of: int = 8,
) -> Dict[str, List[List[int]]]:
    """Right-pad ``input_ids``/``labels`` to a common length (multiple of ``pad_to_multiple_of``)."""
    if not features:
        raise ValueError("cannot pad an empty batch")
    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of > 1:
        max_len = int(math.ceil(max_len / pad_to_multiple_of) * pad_to_multiple_of)
    input_ids: List[List[int]] = []
    attention_mask: List[List[int]] = []
    labels: List[List[int]] = []
    for f in features:
        ids, labs = list(f["input_ids"]), list(f["labels"])
        if len(ids) != len(labs):
            raise ValueError("input_ids and labels must have the same length")
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
        labels.append(labs + [label_pad_token_id] * pad)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class CompletionSFTDataset:
    """Pre-tokenized ``input_ids``/``labels`` pairs for completion-only loss.

    ``tokenizer`` only needs to be callable as ``tokenizer(text,
    add_special_tokens=False)["input_ids"]`` and expose ``eos_token_id`` /
    ``pad_token_id``.
    """

    def __init__(
        self,
        examples: Sequence[Dict[str, str]],
        tokenizer: Any,
        max_length: int,
        min_prompt_tokens: int = DEFAULT_MIN_PROMPT_TOKENS,
        on_overlong: str = "drop",
    ) -> None:
        if on_overlong not in OVERLONG_POLICIES:
            raise ValueError(f"on_overlong must be one of {OVERLONG_POLICIES}, got {on_overlong!r}")
        self.features: List[Dict[str, List[int]]] = []
        self.max_length = int(max_length)
        eos_id = resolve_eos_id(tokenizer)
        n_truncated = n_dropped = n_completion_truncated = 0

        for ex in examples:
            prompt_ids = tokenizer(ex["prompt"], add_special_tokens=False)["input_ids"]
            completion_ids = tokenizer(ex["completion"], add_special_tokens=False)["input_ids"]
            budget = self.max_length - 1
            overlong = len(completion_ids) > budget - min_prompt_tokens
            feat = build_example(
                prompt_ids, completion_ids, eos_id=eos_id, max_length=self.max_length,
                min_prompt_tokens=min_prompt_tokens, on_overlong=on_overlong,
            )
            if feat is None:
                n_dropped += 1
                continue
            if overlong:
                n_completion_truncated += 1
            elif len(prompt_ids) > feat["num_prompt_tokens"]:
                n_truncated += 1
            self.features.append(feat)

        self.num_examples_in = len(examples)
        self.num_prompt_truncated = n_truncated
        self.num_completion_truncated = n_completion_truncated
        self.num_dropped_overlong = n_dropped
        total = len(examples)
        if n_truncated:
            print(
                f"[data] Left-truncated the prompt for {n_truncated}/{total} examples "
                f"to fit max_length={self.max_length}."
            )
        if n_dropped:
            print(f"[data] Dropped {n_dropped}/{total} overlong completions (prompt would be empty).")
        if n_completion_truncated:
            print(f"[data] Right-truncated {n_completion_truncated}/{total} overlong completions.")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.features[idx]

    def __iter__(self) -> Iterable[Dict[str, List[int]]]:
        return iter(self.features)

    def count_tokens(self) -> int:
        return sum(len(f["input_ids"]) for f in self.features)


@dataclass
class MaskedCollator:
    """Pad a batch and return ``input_ids``/``attention_mask``/``labels`` tensors."""

    pad_token_id: int
    label_pad_token_id: int = LABEL_PAD_TOKEN_ID
    pad_to_multiple_of: int = 8

    def __call__(self, features: Sequence[Dict[str, Sequence[int]]]) -> Dict[str, Any]:
        import torch  # local import keeps the pure-Python helpers torch-free

        batch = pad_batch(
            features, pad_token_id=self.pad_token_id,
            label_pad_token_id=self.label_pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}

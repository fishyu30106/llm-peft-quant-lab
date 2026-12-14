"""Tests for completion-only loss masking in ``src/sft_collator.py`` and its
wiring in ``src/train_peft.py``.

Label layout under test::

    input_ids = prompt_ids + completion_ids + [eos_id]
    labels    = [-100] * len(prompt_ids) + completion_ids + [eos_id]

so the cross-entropy loss is computed over the answer and the terminating EOS
token only; padding positions are masked as well.
"""

from __future__ import annotations

import importlib
import sys

import pytest

from src.data_utils import format_prompt, format_sft_example
from src.sft_collator import (
    DEFAULT_MIN_PROMPT_TOKENS,
    LABEL_PAD_TOKEN_ID,
    OVERLONG_POLICIES,
    CompletionSFTDataset,
    MaskedCollator,
    build_example,
    pad_batch,
    resolve_eos_id,
)

MASKED = LABEL_PAD_TOKEN_ID


class CharTokenizer:
    """Stand-in tokenizer: one token id per Unicode code point (ids >= 2)."""

    def __init__(self, eos_token_id=1, pad_token_id=0):
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [ord(ch) for ch in text]}

    @staticmethod
    def decode(ids):
        return "".join(chr(i) for i in ids if i >= 2)  # control ids such as EOS are dropped


def _feature(ids, labels):
    return {"input_ids": list(ids), "labels": list(labels)}


ROWS = [
    {"question": "Tom has 3 apples and buys 2 more. How many apples does he have?", "answer": "3 + 2 = 5.\n#### 5"},
    {"question": "A box holds 4 pens. How many pens are in 3 boxes?", "answer": "4 x 3 = 12.\n#### 12"},
    {"question": "Ann reads 7 pages a day. How many pages in a week?", "answer": "7 x 7 = 49.\n#### 49"},
]


def _examples(rows):
    return [
        {"prompt": formatted["prompt"], "completion": formatted["completion"]}
        for formatted in (format_sft_example(row) for row in rows)
    ]


# ---------------------------------------------------------------------------
# build_example
# ---------------------------------------------------------------------------
def test_prompt_is_masked_and_completion_plus_eos_are_supervised():
    feature = build_example([1, 2, 3], [4, 5], eos_id=9, max_length=16)

    assert feature == {
        "input_ids": [1, 2, 3, 4, 5, 9],
        "labels": [-100, -100, -100, 4, 5, 9],
        "num_prompt_tokens": 3,
        "num_completion_tokens": 2,
    }


@pytest.mark.parametrize("prompt_len, completion_len", [(1, 1), (3, 7), (8, 0), (12, 2)])
def test_layout_holds_and_length_never_exceeds_max_length(prompt_len, completion_len):
    prompt = list(range(100, 100 + prompt_len))
    completion = list(range(200, 200 + completion_len))

    feature = build_example(prompt, completion, eos_id=9, max_length=16)

    n_prompt = feature["num_prompt_tokens"]
    assert len(feature["input_ids"]) == len(feature["labels"]) <= 16
    assert feature["labels"] == [MASKED] * n_prompt + completion + [9]
    assert feature["input_ids"][-1] == 9
    # every supervised position carries the same token as the input
    assert all(label == token for label, token in zip(feature["labels"], feature["input_ids"]) if label != MASKED)


def test_long_prompt_is_truncated_from_the_left_keeping_the_answer_cue():
    prompt = list(range(100, 120))
    completion = [7, 8]

    feature = build_example(prompt, completion, eos_id=9, max_length=16)

    assert feature["num_prompt_tokens"] == 16 - 1 - 2  # max_length minus EOS minus completion
    assert feature["input_ids"] == prompt[-13:] + completion + [9]
    assert feature["labels"] == [MASKED] * 13 + completion + [9]


def test_completion_at_the_limit_is_kept_without_warning(recwarn):
    feature = build_example(list(range(50)), list(range(7)), eos_id=9, max_length=16)

    assert feature is not None
    assert feature["num_completion_tokens"] == 7  # max_length - 1 (EOS) - min_prompt_tokens (8)
    assert len(recwarn) == 0


def test_overlong_completion_is_dropped_by_default():
    with pytest.warns(RuntimeWarning, match="fewer than 8 prompt tokens"):
        assert build_example(list(range(50)), list(range(8)), eos_id=9, max_length=16) is None


def test_overlong_completion_can_be_right_truncated_and_never_empties_the_prompt():
    with pytest.warns(RuntimeWarning, match="right-truncating"):
        feature = build_example(
            list(range(50)), list(range(20)), eos_id=9, max_length=16, on_overlong="truncate"
        )

    assert feature["num_prompt_tokens"] == DEFAULT_MIN_PROMPT_TOKENS == 8
    assert feature["num_completion_tokens"] == 7
    assert feature["input_ids"] == list(range(42, 50)) + list(range(7)) + [9]
    assert feature["labels"] == [MASKED] * 8 + list(range(7)) + [9]
    assert len(feature["input_ids"]) == 16


def test_empty_completion_still_supervises_eos():
    feature = build_example([1, 2, 3], [], eos_id=9, max_length=16)

    assert feature["input_ids"] == [1, 2, 3, 9]
    assert feature["labels"] == [MASKED, MASKED, MASKED, 9]


@pytest.mark.parametrize(
    "call",
    [
        lambda: build_example([1], [2], eos_id=9, max_length=16, on_overlong="keep"),
        lambda: build_example([1], [2], eos_id=9, max_length=16, min_prompt_tokens=0),
        lambda: build_example([1], [2], eos_id=9, max_length=9),  # no room for 8 prompt + completion + EOS
    ],
)
def test_invalid_arguments_are_rejected(call):
    with pytest.raises(ValueError):
        call()


# ---------------------------------------------------------------------------
# pad_batch / MaskedCollator
# ---------------------------------------------------------------------------
def test_pad_batch_pads_to_a_multiple_of_eight():
    batch = pad_batch(
        [_feature([1, 2, 3], [MASKED, 4, 5]), _feature(range(9), [MASKED] * 7 + [6, 7])],
        pad_token_id=0,
    )

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert [len(row) for row in batch["input_ids"]] == [16, 16]
    assert batch["input_ids"][0] == [1, 2, 3] + [0] * 13
    assert batch["attention_mask"][0] == [1, 1, 1] + [0] * 13
    assert batch["labels"][0] == [MASKED, 4, 5] + [MASKED] * 13
    assert batch["attention_mask"][1] == [1] * 9 + [0] * 7
    assert all(len(row) == 16 for rows in batch.values() for row in rows)


def test_pad_batch_multiple_and_label_pad_are_configurable():
    batch = pad_batch(
        [_feature([1, 2], [3, 4]), _feature(range(5), range(5))],
        pad_token_id=7,
        label_pad_token_id=-1,
        pad_to_multiple_of=1,
    )

    assert [len(row) for row in batch["input_ids"]] == [5, 5]
    assert batch["input_ids"][0] == [1, 2, 7, 7, 7]
    assert batch["labels"][0] == [3, 4, -1, -1, -1]


def test_pad_batch_does_not_mutate_its_inputs():
    feature = _feature([1, 2, 3], [MASKED, 4, 5])

    pad_batch([feature, _feature(range(9), range(9))], pad_token_id=0)

    assert feature == {"input_ids": [1, 2, 3], "labels": [MASKED, 4, 5]}


def test_pad_batch_rejects_empty_batches_and_mismatched_lengths():
    with pytest.raises(ValueError, match="empty batch"):
        pad_batch([], pad_token_id=0)
    with pytest.raises(ValueError, match="same length"):
        pad_batch([_feature([1, 2], [MASKED])], pad_token_id=0)


class TestMaskedCollator:
    torch = pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")

    def test_defaults(self):
        collator = MaskedCollator(pad_token_id=0)

        assert (collator.pad_token_id, collator.label_pad_token_id, collator.pad_to_multiple_of) == (0, -100, 8)

    def test_returns_long_tensors(self):
        batch = MaskedCollator(pad_token_id=0)(
            [_feature([1, 2, 3], [MASKED, 4, 5]), _feature(range(9), [MASKED] * 8 + [6])]
        )

        assert set(batch) == {"input_ids", "attention_mask", "labels"}
        for value in batch.values():
            assert value.dtype == self.torch.long
            assert tuple(value.shape) == (2, 16)
        assert batch["labels"].tolist()[0] == [MASKED, 4, 5] + [MASKED] * 13
        assert batch["input_ids"].tolist()[0] == [1, 2, 3] + [0] * 13
        assert batch["attention_mask"].tolist()[0] == [1, 1, 1] + [0] * 13

    def test_loss_gets_no_gradient_from_prompt_or_padding_tokens(self):
        torch = self.torch
        completions = ([4, 5], [6], [7, 8, 9])
        features = [build_example([1, 2, 3], c, eos_id=9, max_length=16) for c in completions]
        batch = MaskedCollator(pad_token_id=0)(features)

        torch.manual_seed(0)
        logits = torch.randn(*batch["input_ids"].shape, 32, requires_grad=True)
        targets = batch["labels"][:, 1:]  # causal shift: logits[:, j] predicts labels[:, j + 1]
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 32), targets.reshape(-1), ignore_index=LABEL_PAD_TOKEN_ID, reduction="sum"
        )
        loss.backward()

        supervised = targets != LABEL_PAD_TOKEN_ID
        gradient = logits.grad[:, :-1]
        assert supervised.sum().item() == sum(len(c) + 1 for c in completions)  # answer tokens + one EOS each
        assert torch.all(gradient[~supervised] == 0)
        assert torch.all(gradient[supervised].abs().sum(dim=-1) > 0)

    def test_loss_equals_the_loss_on_answer_tokens_only(self):
        torch = self.torch
        features = [build_example([1, 2, 3], [4, 5], eos_id=9, max_length=16)]
        batch = MaskedCollator(pad_token_id=0)(features)

        torch.manual_seed(1)
        logits = torch.randn(*batch["input_ids"].shape, 32)
        targets = batch["labels"][:, 1:]
        masked = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 32), targets.reshape(-1), ignore_index=LABEL_PAD_TOKEN_ID, reduction="sum"
        )
        keep = targets != LABEL_PAD_TOKEN_ID
        answer_only = torch.nn.functional.cross_entropy(logits[:, :-1][keep], targets[keep], reduction="sum")

        assert torch.allclose(masked, answer_only)
        assert keep.sum().item() == 3  # two completion tokens + EOS


# ---------------------------------------------------------------------------
# resolve_eos_id / CompletionSFTDataset
# ---------------------------------------------------------------------------
def test_resolve_eos_id_prefers_the_real_eos_token():
    assert resolve_eos_id(CharTokenizer(eos_token_id=3, pad_token_id=0)) == 3


def test_resolve_eos_id_falls_back_to_pad_token_with_a_warning():
    with pytest.warns(RuntimeWarning, match="pad_token_id=5"):
        assert resolve_eos_id(CharTokenizer(eos_token_id=None, pad_token_id=5)) == 5


def test_resolve_eos_id_last_resort_is_token_zero_with_a_warning():
    with pytest.warns(RuntimeWarning, match="token id 0"):
        assert resolve_eos_id(CharTokenizer(eos_token_id=None, pad_token_id=None)) == 0


class TestCompletionSFTDataset:
    def test_prompt_is_masked_and_answer_plus_eos_are_supervised(self):
        tokenizer = CharTokenizer()
        dataset = CompletionSFTDataset(_examples(ROWS), tokenizer, max_length=256)

        assert len(dataset) == len(ROWS) == dataset.num_examples_in
        for feature, row in zip(dataset, ROWS):
            n_prompt = feature["num_prompt_tokens"]
            answer = row["answer"].strip()
            assert CharTokenizer.decode(feature["input_ids"][:n_prompt]) == format_prompt(row["question"])
            assert feature["labels"][:n_prompt] == [MASKED] * n_prompt
            assert CharTokenizer.decode(feature["labels"][n_prompt:]) == answer
            assert feature["num_completion_tokens"] == len(answer)
            assert feature["input_ids"][-1] == feature["labels"][-1] == tokenizer.eos_token_id
        assert (dataset.num_prompt_truncated, dataset.num_completion_truncated, dataset.num_dropped_overlong) == (0, 0, 0)

    def test_indexing_iteration_and_token_count(self):
        dataset = CompletionSFTDataset(_examples(ROWS), CharTokenizer(), max_length=256)

        assert dataset[0] is dataset.features[0]
        assert dataset[-1] is dataset.features[-1]
        assert list(dataset) == dataset.features
        assert dataset.count_tokens() == sum(len(f["input_ids"]) for f in dataset.features)
        with pytest.raises(IndexError):
            dataset[len(dataset)]

    def test_overlong_answers_are_dropped_by_default(self):
        examples = _examples(ROWS)
        with pytest.warns(RuntimeWarning):
            dataset = CompletionSFTDataset(examples, CharTokenizer(), max_length=12)

        assert len(dataset) == 0
        assert dataset.num_dropped_overlong == dataset.num_examples_in == len(examples)

    def test_overlong_answers_can_be_right_truncated(self):
        with pytest.warns(RuntimeWarning):
            dataset = CompletionSFTDataset(_examples(ROWS), CharTokenizer(), max_length=12, on_overlong="truncate")

        assert len(dataset) == len(ROWS)
        assert dataset.num_completion_truncated == len(ROWS)
        assert dataset.num_dropped_overlong == 0
        for feature in dataset:
            assert len(feature["input_ids"]) == 12
            assert feature["num_prompt_tokens"] == DEFAULT_MIN_PROMPT_TOKENS
            assert feature["num_completion_tokens"] == 12 - 1 - DEFAULT_MIN_PROMPT_TOKENS
            assert feature["labels"][:DEFAULT_MIN_PROMPT_TOKENS] == [MASKED] * DEFAULT_MIN_PROMPT_TOKENS

    def test_long_prompts_are_left_truncated_but_keep_the_answer_cue(self):
        row = {"question": "x " * 200 + "How many?", "answer": "#### 5"}
        dataset = CompletionSFTDataset(_examples([row]), CharTokenizer(), max_length=32)

        feature = dataset[0]
        assert dataset.num_prompt_truncated == 1 and len(dataset) == 1
        assert feature["num_prompt_tokens"] == 32 - 1 - len("#### 5")
        assert CharTokenizer.decode(feature["input_ids"][: feature["num_prompt_tokens"]]).endswith("Answer:\n")
        assert CharTokenizer.decode(feature["labels"][feature["num_prompt_tokens"] :]) == "#### 5"

    def test_invalid_policy_is_rejected(self):
        with pytest.raises(ValueError, match="on_overlong"):
            CompletionSFTDataset([], CharTokenizer(), max_length=16, on_overlong="keep")

    def test_through_the_collator_only_answer_tokens_are_supervised(self):
        torch = pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")
        dataset = CompletionSFTDataset(_examples(ROWS), CharTokenizer(), max_length=64)

        batch = MaskedCollator(pad_token_id=0)(list(dataset))

        supervised = batch["labels"] != LABEL_PAD_TOKEN_ID
        padding = batch["attention_mask"] == 0
        assert not torch.any(supervised[padding])
        assert torch.equal(padding, batch["input_ids"] == 0)
        assert supervised.sum().item() == sum(f["num_completion_tokens"] + 1 for f in dataset.features)


# ---------------------------------------------------------------------------
# Wiring in src/train_peft.py
# ---------------------------------------------------------------------------
def _train_peft():
    pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")
    pytest.importorskip("transformers", reason="transformers is optional for the CPU tests")
    return importlib.import_module("src.train_peft")


class TestTrainPeftWiring:
    def test_build_dataset_from_raw_rows_supervises_only_the_answer(self):
        train_peft = _train_peft()
        tokenizer = CharTokenizer()

        dataset = train_peft._build_dataset(ROWS, tokenizer, 256, 0)

        assert isinstance(dataset, CompletionSFTDataset)
        assert len(dataset) == len(ROWS)
        for feature, row in zip(dataset, ROWS):
            n_prompt = feature["num_prompt_tokens"]
            assert CharTokenizer.decode(feature["input_ids"][:n_prompt]) == format_prompt(row["question"])
            assert feature["labels"][:n_prompt] == [MASKED] * n_prompt
            assert CharTokenizer.decode(feature["labels"][n_prompt:]) == row["answer"].strip()
            assert feature["labels"][-1] == tokenizer.eos_token_id

    def test_build_dataset_respects_max_samples(self):
        train_peft = _train_peft()
        tokenizer = CharTokenizer()

        assert len(train_peft._build_dataset(ROWS, tokenizer, 256, 0)) == len(ROWS)  # 0 = all
        sliced = train_peft._build_dataset(ROWS, tokenizer, 256, 2)
        assert len(sliced) == sliced.num_examples_in == 2

    def test_cli_defaults_match_the_collator(self, monkeypatch):
        train_peft = _train_peft()
        monkeypatch.setattr(sys, "argv", ["train_peft.py"])

        args = train_peft.parse_args()

        assert train_peft.MaskedCollator is MaskedCollator
        assert train_peft.CompletionSFTDataset is CompletionSFTDataset
        assert train_peft.OVERLONG_POLICIES == OVERLONG_POLICIES
        assert train_peft.DEFAULT_MIN_PROMPT_TOKENS == DEFAULT_MIN_PROMPT_TOKENS == 8
        assert args.on_overlong == "drop"
        assert (args.max_length, args.batch_size, args.grad_accum, args.seed) == (512, 4, 4, 42)

        # The recorded L4 run overrides the batch-size defaults on the command line.
        recorded = [
            "train_peft.py", "--on_overlong", "truncate", "--min_prompt_tokens", "16",
            "--batch_size", "8", "--grad_accum", "2",
        ]
        monkeypatch.setattr(sys, "argv", recorded)
        args = train_peft.parse_args()
        assert (args.on_overlong, args.min_prompt_tokens, args.batch_size, args.grad_accum) == ("truncate", 16, 8, 2)

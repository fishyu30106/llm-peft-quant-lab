"""Tests for ``src/data_utils.py``: answer extraction, prompt formatting,
question normalization and SHA256 digests against ``data/split_manifest.json``."""

from __future__ import annotations

import hashlib
import json
import shutil
import unicodedata
from pathlib import Path
from typing import Iterable

import pytest

from src import data_utils
from src.common import read_jsonl, write_jsonl
from src.data_utils import (
    DEFAULT_VAL_SIZE,
    FEW_SHOT_EXAMPLES,
    PROMPT_TEMPLATE,
    SOURCE_TEST_SIZE,
    SOURCE_TRAIN_SIZE,
    answers_match,
    extract_gsm8k_answer,
    format_prompt,
    format_sft_example,
    normalize_question,
    prepare_gsm8k_splits,
    verify_data,
    verify_few_shot_overlap,
    verify_split_file,
)

EXPECTED_EXPERIMENTS = (
    "base_bf16_0shot",
    "base_bf16_4shot",
    "lora_r16_bf16_merged",
    "lora_r16_bf16_unmerged",
    "lora_r16_fp16_merged",
    "lora_r16_int4_fp4",
    "lora_r16_int4_nf4",
    "lora_r16_int4_nf4_dq",
    "lora_r16_int8_t0",
    "lora_r16_int8_t6",
    "lora_r8_bf16_merged",
    "qlora_r16_nf4dq",
)
TEST_DIGEST = "d95d74ef031ea6ac88a8828e0857c1b83e69c05dd628c3ddce378a67dcc4a487"


def reference_question_digest(questions: Iterable[str]) -> str:
    """Order-independent SHA256 over normalized-question hashes (no ``src`` code)."""
    per_question = sorted(
        hashlib.sha256(" ".join(unicodedata.normalize("NFKC", q).strip().lower().split()).encode("utf-8")).hexdigest()
        for q in questions
    )
    return hashlib.sha256("\n".join(per_question).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------
class TestExtractAnswer:
    @pytest.mark.parametrize(
        "text, expected_answer, expected_mode",
        [
            ("Each tray holds 9 muffins.\n#### 48", "48", "hash_tag"),
            ("So the total is 1,234.\n#### 1,234", "1234", "hash_tag"),
            ("#### final answer: 12.50", "12.5", "hash_tag"),
            ("#### -5", "-5", "hash_tag"),
            (r"Therefore \boxed{72} is the answer.", "72", "phrase_or_box"),
            ("Therefore the final answer is $1,000.", "1000", "phrase_or_box"),
            ("He has 3 apples and 2 oranges, so 5 fruits in all.", "5", "last_number"),
            ("I could not solve this one.", None, "none"),
        ],
    )
    def test_documented_priorities(self, text, expected_answer, expected_mode):
        assert extract_gsm8k_answer(text) == (expected_answer, expected_mode)

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("#### -5", "-5"),
            ("#### 3.50", "3.5"),
            ("#### $1,234.00", "1234"),
            ("#### +7", "7"),
            ("#### .5", "0.5"),
            ("#### 0.00", "0"),
            ("#### 100.0", "100"),
            ("#### 2,000,000", "2000000"),
        ],
    )
    def test_negative_decimal_and_comma_numbers_are_normalized(self, text, expected):
        assert extract_gsm8k_answer(text) == (expected, "hash_tag")

    def test_none_input(self):
        assert extract_gsm8k_answer(None) == (None, "none")

    def test_last_hash_tag_wins(self):
        text = "First I get #### 10.\nWait, recounting gives #### 20."
        assert extract_gsm8k_answer(text) == ("20", "hash_tag")

    def test_hash_tag_beats_boxed_and_phrase(self):
        text = "The answer is 3 and \\boxed{4}.\n#### 5"
        assert extract_gsm8k_answer(text) == ("5", "hash_tag")

    def test_boxed_beats_phrase(self):
        assert extract_gsm8k_answer("The answer is 1, but \\boxed{2}") == ("2", "phrase_or_box")

    def test_hash_tag_without_number_falls_through(self):
        assert extract_gsm8k_answer("#### ? no digits here") == (None, "none")

    def test_last_number_falls_back_to_the_final_number(self):
        assert extract_gsm8k_answer("12 trays, 9 each, 60 sold, 48 left.") == ("48", "last_number")

    def test_gold_answer_with_calculator_annotations(self):
        gold = (
            "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
            "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n"
            "#### 72"
        )
        assert extract_gsm8k_answer(gold) == ("72", "hash_tag")

    @pytest.mark.parametrize(
        "pred, gold, expected",
        [
            ("18.00", "18", True),
            ("$1,234", "1234", True),
            (".5", "0.50", True),
            ("\u22123", "-3", True),
            ("5", "6", False),
            (None, "5", False),
            ("abc", "5", False),
            ("", "0", False),
            ("5", None, False),
        ],
    )
    def test_answers_match(self, pred, gold, expected):
        assert answers_match(pred, gold) is expected


# ---------------------------------------------------------------------------
# Prompt / SFT formatting
# ---------------------------------------------------------------------------
class TestFormatPrompt:
    def test_zero_shot_template(self):
        assert format_prompt("How many apples?") == "Question: How many apples?\nLet's solve this step by step.\nAnswer:\n"

    def test_question_is_stripped(self):
        assert format_prompt("  How many apples?  ") == format_prompt("How many apples?")

    @pytest.mark.parametrize("question", ["", "   ", None, 42])
    def test_rejects_empty_or_non_string_questions(self, question):
        with pytest.raises(ValueError):
            format_prompt(question)

    def test_few_shot_prepends_every_exemplar(self):
        expected = "".join(
            PROMPT_TEMPLATE.format(question=example["question"].strip()) + example["answer"].strip() + "\n\n"
            for example in FEW_SHOT_EXAMPLES
        )
        prompt = format_prompt("How many apples?", few_shot=True)
        assert len(FEW_SHOT_EXAMPLES) == 4
        assert prompt.startswith(expected)
        assert prompt.endswith(format_prompt("How many apples?"))
        assert prompt.count("####") == 4

    def test_few_shot_exemplars_are_well_formed(self):
        for example in FEW_SHOT_EXAMPLES:
            answer, mode = extract_gsm8k_answer(example["answer"])
            assert mode == "hash_tag"
            assert example["answer"].rstrip().endswith("#### " + answer)

    def test_format_sft_example(self):
        row = {"question": "  How many apples?  ", "answer": "  There are 3 apples.\n#### 3  "}
        formatted = format_sft_example(row)
        assert set(formatted) == {"prompt", "completion", "text"}
        assert formatted["prompt"] == format_prompt("How many apples?")
        assert formatted["completion"] == "There are 3 apples.\n#### 3"
        assert formatted["text"] == formatted["prompt"] + formatted["completion"]

    @pytest.mark.parametrize("row", [{"question": "q"}, {"answer": "a"}, {}])
    def test_format_sft_example_requires_both_fields(self, row):
        with pytest.raises(KeyError):
            format_sft_example(row)


# ---------------------------------------------------------------------------
# Question normalization
# ---------------------------------------------------------------------------
class TestNormalizeQuestion:
    @pytest.mark.parametrize(
        "question, expected",
        [
            ("  Hello   WORLD\t\n", "hello world"),
            ("Ｑｕｅｓｔｉｏｎ: ５", "question: 5"),
            ("a\u00a0b", "a b"),
            ("\ufb01ne", "fine"),
            (123, "123"),
        ],
    )
    def test_nfkc_lowercase_and_collapse(self, question, expected):
        assert normalize_question(question) == expected

    def test_formatting_differences_do_not_hide_an_overlap(self):
        disguised = "  " + FEW_SHOT_EXAMPLES[0]["question"].upper() + "  "
        report = verify_few_shot_overlap([disguised])
        assert report["verified"] is False
        assert report["overlap_count"] == 1
        assert report["overlapping_questions"] == [FEW_SHOT_EXAMPLES[0]["question"]]

    def test_unrelated_question_has_no_overlap(self):
        report = verify_few_shot_overlap(["What is the capital of France?"])
        assert report == {
            "num_examples": 4,
            "overlap_count": 0,
            "overlapping_questions": [],
            "verified": True,
        }


# ---------------------------------------------------------------------------
# Manifest verification helpers (synthetic files)
# ---------------------------------------------------------------------------
ROWS = [
    {"question": "Q one?", "answer": "#### 1"},
    {"question": "Q two?", "answer": "#### 2"},
]


def _manifest_entry(path: Path, rows) -> dict:
    return {
        "name": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
        "count": len(rows),
    }


class TestVerifySplitFile:
    def test_valid_file_passes_every_check(self, tmp_path):
        path = tmp_path / "test.jsonl"
        write_jsonl(ROWS, path)
        digest = reference_question_digest(row["question"] for row in ROWS)

        info = verify_split_file(path, _manifest_entry(path, ROWS), digest)

        assert info["status"] == "ok"
        assert info["rows"] == 2
        assert all(info["checks"].values())

    def test_question_digest_is_order_independent(self, tmp_path):
        path = tmp_path / "test.jsonl"
        write_jsonl(ROWS, path)
        entry = _manifest_entry(path, ROWS)
        digest = reference_question_digest(row["question"] for row in ROWS)
        write_jsonl(list(reversed(ROWS)), path)

        info = verify_split_file(path, entry, digest)

        assert info["checks"]["question_sha256"] is True  # same questions, different order
        assert info["checks"]["sha256"] is False  # ... but a different file
        assert info["status"] == "FAILED"

    def test_tampered_question_is_detected(self, tmp_path):
        path = tmp_path / "test.jsonl"
        write_jsonl(ROWS, path)
        entry = _manifest_entry(path, ROWS)
        digest = reference_question_digest(row["question"] for row in ROWS)
        tampered = [dict(ROWS[0]), {**ROWS[1], "question": "Q three?"}]
        write_jsonl(tampered, path)

        info = verify_split_file(path, entry, digest)

        assert info["checks"]["question_sha256"] is False
        assert info["status"] == "FAILED"

    def test_row_count_mismatch(self, tmp_path):
        path = tmp_path / "test.jsonl"
        write_jsonl(ROWS, path)
        entry = _manifest_entry(path, ROWS)
        entry["count"] = 3

        info = verify_split_file(path, entry, reference_question_digest(r["question"] for r in ROWS))

        assert info["checks"]["count"] is False
        assert info["status"] == "FAILED"

    def test_missing_file(self, tmp_path):
        missing = tmp_path / "absent.jsonl"
        assert verify_split_file(missing, {}, "unused") == {"status": "missing", "path": str(missing)}


# ---------------------------------------------------------------------------
# Recorded artifacts
# ---------------------------------------------------------------------------
class TestRecordedManifest:
    def test_manifest_pinned_values(self, repo_root):
        manifest = json.loads((repo_root / "data" / "split_manifest.json").read_text(encoding="utf-8"))

        assert manifest["dataset"]["id"] == data_utils.DATASET_ID
        assert manifest["dataset"]["config"] == data_utils.DATASET_CONFIG
        assert (manifest["seed"], manifest["val_size"]) == (42, DEFAULT_VAL_SIZE)
        assert manifest["counts"] == {
            "train": SOURCE_TRAIN_SIZE - DEFAULT_VAL_SIZE,
            "val": DEFAULT_VAL_SIZE,
            "test": SOURCE_TEST_SIZE,
        }
        assert manifest["zero_overlap_asserted"] is True
        assert set(manifest["overlap"].values()) == {0}
        assert manifest["few_shot"]["verified"] is True
        assert manifest["few_shot"]["overlap_count"] == 0
        assert set(manifest["question_sha256"]) == set(data_utils.SPLITS)
        assert manifest["question_sha256"]["test"] == TEST_DIGEST

    @pytest.mark.parametrize("exp_name", EXPECTED_EXPERIMENTS)
    def test_prediction_questions_reproduce_test_digest(self, eval_gsm8k_dir, exp_name):
        rows = read_jsonl(eval_gsm8k_dir / f"{exp_name}_preds.jsonl")

        assert len(rows) == SOURCE_TEST_SIZE == 1319
        assert reference_question_digest(row["question"] for row in rows) == TEST_DIGEST

    def test_verify_data_accepts_recorded_predictions(self, repo_root):
        report = verify_data(repo_root / "data", repo_root / "results")

        assert report["ok"] is True
        assert set(report["preds"]) == {f"{name}_preds" for name in EXPECTED_EXPERIMENTS}
        assert {info["status"] for info in report["preds"].values()} == {"ok"}
        assert {info["rows"] for info in report["preds"].values()} == {SOURCE_TEST_SIZE}

    def test_verify_data_flags_foreign_questions(self, tmp_path, repo_root):
        data_dir = tmp_path / "data"
        preds_dir = tmp_path / "results" / "eval_gsm8k"
        data_dir.mkdir()
        preds_dir.mkdir(parents=True)
        shutil.copy(repo_root / "data" / "split_manifest.json", data_dir / "split_manifest.json")
        write_jsonl(
            [{"idx": i, "question": f"Made-up question number {i}?"} for i in range(SOURCE_TEST_SIZE)],
            preds_dir / "fake_preds.jsonl",
        )

        report = verify_data(data_dir, tmp_path / "results")

        assert report["ok"] is False
        assert report["preds"]["fake_preds"]["status"] == "FAILED"

    def test_few_shot_examples_do_not_overlap_recorded_test_set(self, eval_gsm8k_dir):
        rows = read_jsonl(eval_gsm8k_dir / "base_bf16_0shot_preds.jsonl")

        report = verify_few_shot_overlap(row["question"] for row in rows)

        assert report["overlap_count"] == 0
        assert report["verified"] is True


@pytest.mark.parametrize("val_size", [0, -5, SOURCE_TRAIN_SIZE, SOURCE_TRAIN_SIZE + 1])
def test_prepare_splits_rejects_invalid_val_size_before_downloading(tmp_path, val_size):
    with pytest.raises(ValueError):
        prepare_gsm8k_splits(tmp_path, val_size=val_size)
    assert list(tmp_path.iterdir()) == []

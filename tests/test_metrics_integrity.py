"""Independent recomputation of every recorded GSM8K metric.

The numbers in ``results/eval_gsm8k/*_metrics.json`` are recomputed from the
per-example prediction files with a self-contained reference implementation (it
imports no scoring code from ``src/``) and must agree exactly. The questions in
every prediction file must also reproduce the test-split digest recorded in
``data/split_manifest.json``, which proves that every model was evaluated on
exactly the recorded 1,319 test questions.
"""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pytest

from src.common import read_jsonl
from src.data_utils import answers_match, extract_gsm8k_answer

TEST_QUESTIONS = 1319
TEST_DIGEST = "d95d74ef031ea6ac88a8828e0857c1b83e69c05dd628c3ddce378a67dcc4a487"
FORMATTED_MODES = ("hash_tag", "phrase_or_box")
PARSE_MODES = ("hash_tag", "phrase_or_box", "last_number", "none")

# Number of correct answers per experiment, as published in the summary tables.
EXPECTED_CORRECT = {
    "base_bf16_0shot": 921,
    "base_bf16_4shot": 1042,
    "lora_r16_bf16_merged": 920,
    "lora_r16_bf16_unmerged": 930,
    "lora_r16_fp16_merged": 922,
    "lora_r16_int4_fp4": 735,
    "lora_r16_int4_nf4": 827,
    "lora_r16_int4_nf4_dq": 833,
    "lora_r16_int8_t0": 893,
    "lora_r16_int8_t6": 921,
    "lora_r8_bf16_merged": 924,
    "qlora_r16_nf4dq": 897,
}

# ---------------------------------------------------------------------------
# Reference implementation (independent of src/)
# ---------------------------------------------------------------------------
_NUMBER = r"[-+]?\$?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_HASH_TAG = re.compile(r"####\s*(?:final\s+answer\s*[:=]?\s*)?(" + _NUMBER + r")")
_BOXED = re.compile(r"\\boxed\{\s*(" + _NUMBER + r")\s*\}")
_PHRASE = re.compile(r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:=]?\s*(" + _NUMBER + r")", re.IGNORECASE)
_ANY_NUMBER = re.compile(_NUMBER)


def _normalize_number(raw) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    for old, new in ((",", ""), ("$", ""), ("\u2212", "-"), ("\u00a0", " "), (" ", "")):
        text = text.replace(old, new)
    if not text:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == 0:
        return "0"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _parse(text) -> tuple[str | None, str]:
    """``#### n`` (last match), then ``\\boxed{n}`` / "answer is n", then the last number."""
    for candidates in (_HASH_TAG, _BOXED, _PHRASE):
        for raw in reversed(candidates.findall(text)):
            number = _normalize_number(raw)
            if number is not None:
                return number, "hash_tag" if candidates is _HASH_TAG else "phrase_or_box"
    for match in reversed(list(_ANY_NUMBER.finditer(text))):
        number = _normalize_number(match.group(0))
        if number is not None:
            return number, "last_number"
    return None, "none"


def _is_correct(row: dict) -> bool:
    predicted = _parse(row["raw_output"])[0]
    gold = _normalize_number(row["gold_answer"])
    if predicted is None or gold is None:
        return False
    return Decimal(predicted) == Decimal(gold)


def _recompute(rows: list[dict]) -> dict:
    modes: Counter = Counter()
    correct = strict = formatted = gen_tokens = 0
    for row in rows:
        _, mode = _parse(row["raw_output"])
        modes[mode] += 1
        is_correct = _is_correct(row)
        correct += is_correct
        strict += is_correct and "####" in str(row["raw_output"])
        formatted += mode in FORMATTED_MODES
        gen_tokens += int(row["gen_tokens"])
    return {
        "num_samples": len(rows),
        "num_correct": correct,
        "strict_hash_correct": strict,
        "format_compliant": formatted,
        "parse_mode_counts": dict(modes),
        "total_gen_tokens": gen_tokens,
    }


def _rate(count: int, total: int) -> float:
    return round(count / max(total, 1), 6)


def _question_digest(questions) -> str:
    """Order-independent SHA256 over normalized-question hashes."""
    import hashlib

    hashes = sorted(
        hashlib.sha256(" ".join(unicodedata.normalize("NFKC", q).strip().lower().split()).encode("utf-8")).hexdigest()
        for q in questions
    )
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=None)
def load_experiment(eval_dir: str, exp_name: str) -> dict:
    directory = Path(eval_dir)
    rows = read_jsonl(directory / f"{exp_name}_preds.jsonl")
    metrics = json.loads((directory / f"{exp_name}_metrics.json").read_text(encoding="utf-8"))
    return {"rows": rows, "metrics": metrics, "recomputed": _recompute(rows)}


def _load_config(repo_root: Path) -> dict:
    return json.loads((repo_root / "configs" / "experiments.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Artifact inventory
# ---------------------------------------------------------------------------
def test_all_twelve_experiments_have_prediction_and_metric_files(eval_gsm8k_dir):
    assert sorted(path.name for path in eval_gsm8k_dir.glob("*_preds.jsonl")) == sorted(
        f"{name}_preds.jsonl" for name in EXPECTED_CORRECT
    )
    assert sorted(path.name for path in eval_gsm8k_dir.glob("*_metrics.json")) == sorted(
        f"{name}_metrics.json" for name in EXPECTED_CORRECT
    )


def test_questions_and_gold_answers_are_identical_in_every_experiment(eval_gsm8k_dir):
    def identity(rows):
        return [(row["idx"], row["question"], row["gold_answer"]) for row in rows]

    reference = identity(load_experiment(str(eval_gsm8k_dir), "lora_r16_bf16_merged")["rows"])
    for exp_name in EXPECTED_CORRECT:
        assert identity(load_experiment(str(eval_gsm8k_dir), exp_name)["rows"]) == reference, exp_name


# ---------------------------------------------------------------------------
# Per-experiment checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("exp_name", sorted(EXPECTED_CORRECT))
class TestRecordedExperiment:
    def test_questions_reproduce_the_manifest_test_digest(self, repo_root, eval_gsm8k_dir, exp_name):
        manifest = json.loads((repo_root / "data" / "split_manifest.json").read_text(encoding="utf-8"))
        rows = load_experiment(str(eval_gsm8k_dir), exp_name)["rows"]

        assert manifest["counts"]["test"] == TEST_QUESTIONS
        assert manifest["question_sha256"]["test"] == TEST_DIGEST
        assert len(rows) == TEST_QUESTIONS
        assert _question_digest(row["question"] for row in rows) == TEST_DIGEST
        assert len({row["question"] for row in rows}) == TEST_QUESTIONS  # no duplicates

    def test_rows_are_complete_sorted_and_named(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)

        assert [row["idx"] for row in experiment["rows"]] == list(range(TEST_QUESTIONS))
        assert experiment["metrics"]["exp_name"] == exp_name
        assert experiment["metrics"]["num_samples"] == TEST_QUESTIONS
        assert experiment["metrics"]["split"] == "test"

    def test_exact_match_is_reproduced(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)
        recomputed = experiment["recomputed"]
        stored = experiment["metrics"]["exact_match_acc"]

        assert recomputed["num_correct"] == EXPECTED_CORRECT[exp_name]
        assert stored == _rate(recomputed["num_correct"], recomputed["num_samples"])
        assert round(stored * recomputed["num_samples"]) == recomputed["num_correct"]

    def test_strict_hash_match_is_reproduced(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)
        recomputed = experiment["recomputed"]

        assert experiment["metrics"]["strict_hash_acc"] == _rate(recomputed["strict_hash_correct"], recomputed["num_samples"])
        assert recomputed["num_correct"] >= recomputed["strict_hash_correct"] >= 0

    def test_format_compliance_is_reproduced(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)
        recomputed = experiment["recomputed"]

        assert experiment["metrics"]["format_compliance_rate"] == _rate(recomputed["format_compliant"], recomputed["num_samples"])

    def test_parse_mode_counts_are_reproduced(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)
        recomputed = experiment["recomputed"]

        assert experiment["metrics"]["parse_mode_counts"] == recomputed["parse_mode_counts"]
        assert sum(recomputed["parse_mode_counts"].values()) == recomputed["num_samples"]
        assert set(recomputed["parse_mode_counts"]) <= set(PARSE_MODES)

    def test_generated_token_totals_are_reproduced(self, eval_gsm8k_dir, exp_name):
        experiment = load_experiment(str(eval_gsm8k_dir), exp_name)
        recomputed = experiment["recomputed"]

        assert experiment["metrics"]["total_gen_tokens"] == recomputed["total_gen_tokens"]
        assert experiment["metrics"]["avg_gen_tokens"] == round(recomputed["total_gen_tokens"] / recomputed["num_samples"], 2)

    def test_library_parser_reproduces_every_stored_prediction(self, eval_gsm8k_dir, exp_name):
        rows = load_experiment(str(eval_gsm8k_dir), exp_name)["rows"]

        for row in rows:
            assert extract_gsm8k_answer(row["raw_output"]) == (row["pred_answer"], row["parse_mode"])
            assert answers_match(row["pred_answer"], row["gold_answer"]) is row["correct"]


@pytest.mark.parametrize("exp_name", sorted(EXPECTED_CORRECT))
def test_every_row_is_self_consistent(eval_gsm8k_dir, exp_name):
    rows = load_experiment(str(eval_gsm8k_dir), exp_name)["rows"]

    for row in rows:
        assert set(row) >= {"idx", "question", "gold_answer", "raw_output", "pred_answer", "parse_mode", "correct", "gen_tokens"}
        assert isinstance(row["question"], str) and row["question"].strip()
        assert isinstance(row["correct"], bool)
        assert isinstance(row["gen_tokens"], int) and row["gen_tokens"] >= 0
        assert isinstance(row["raw_output"], str)
        assert row["parse_mode"] in PARSE_MODES
        assert (row["pred_answer"] is None) == (row["parse_mode"] == "none")
        if row["correct"]:
            assert row["pred_answer"] is not None and row["gold_answer"] is not None
            assert Decimal(str(row["pred_answer"])) == Decimal(str(row["gold_answer"]))


# ---------------------------------------------------------------------------
# Experiment config against the recorded runs
# ---------------------------------------------------------------------------
def test_experiment_config_runtime_matches_recorded_environment(repo_root, eval_gsm8k_dir):
    config = _load_config(repo_root)
    runtime = config["runtime"]

    assert not [key for key in config if key.startswith("_")]  # no private bookkeeping keys
    assert runtime["vram_mib"] == 22563.1
    for exp_name in EXPECTED_CORRECT:
        env = load_experiment(str(eval_gsm8k_dir), exp_name)["metrics"]["env_info"]
        for key in (
            "gpu_name", "compute_capability", "bf16_supported",
            "python", "torch", "cuda", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets",
        ):
            assert env[key] == runtime[key], f"{exp_name}: {key}"


def test_experiment_config_matrix_matches_recorded_evaluations(repo_root, eval_gsm8k_dir):
    matrix = _load_config(repo_root)["quantization_eval_matrix"]

    assert len(matrix) == 9
    assert len({cell["exp_name"] for cell in matrix}) == 9
    for cell in matrix:
        metrics = load_experiment(str(eval_gsm8k_dir), cell["exp_name"])["metrics"]
        assert metrics["precision"] == cell["precision_mode"], cell["exp_name"]
        assert metrics["merge_adapter"] == cell["merge_adapter"], cell["exp_name"]
        assert (metrics["adapter_path"] is None) == (cell["adapter_path"] is None), cell["exp_name"]
        assert metrics["few_shot"] is False and metrics["split"] == "test"


def test_experiment_config_paths_exist(repo_root):
    config = _load_config(repo_root)

    for name, relative in config["outputs"].items():
        assert (repo_root / relative).is_dir(), relative
    for split, relative in config["data"]["files"].items():
        if split == "manifest":
            assert (repo_root / relative).is_file()
    for variant in config["training"]["variants"]:
        summary = repo_root / variant["output_dir"] / "train_summary.json"
        recorded = json.loads(summary.read_text(encoding="utf-8"))
        assert recorded["exp_name"] == variant["name"]
        assert (recorded["trainable_params"], recorded["trainable_pct"]) == (
            variant["trainable_parameters"],
            variant["trainable_pct"],
        )
        for key, arg in (
            ("lora_r", "r"), ("lora_alpha", "lora_alpha"), ("lora_dropout", "lora_dropout"),
            ("batch_size", "per_device_train_batch_size"), ("grad_accum", "gradient_accumulation_steps"),
            ("max_length", "max_seq_length"), ("eval_steps", "eval_steps"), ("save_steps", "save_steps"),
            ("logging_steps", "logging_steps"),
        ):
            recorded_value = recorded["hyperparams"][key]
            expected = variant["lora"][arg] if arg in variant["lora"] else config["training"][arg]
            assert recorded_value == expected, (variant["name"], key)
        assert recorded["hyperparams"]["lr"] == config["training"]["learning_rate"]
        assert recorded["hyperparams"]["optim"] == variant["optim"]

"""GSM8K data preparation, prompt formatting and answer parsing.

The module is deliberately dependency-light at import time: ``datasets`` is
only imported inside :func:`prepare_gsm8k_splits`, so the prompt/parsing
helpers can be unit-tested without network access or GPU libraries.
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

try:  # package import: from src.data_utils import ...
    from .common import load_json, read_jsonl, save_json, write_jsonl
except ImportError:  # src/ on sys.path (e.g. `from data_utils import ...`)
    from common import load_json, read_jsonl, save_json, write_jsonl

LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0.0"
DATASET_ID = "openai/gsm8k"
DATASET_CONFIG = "main"
SOURCE_TRAIN_SIZE = 7473
SOURCE_TEST_SIZE = 1319
DEFAULT_VAL_SIZE = 500
SPLITS = ("train", "val", "test")

PROMPT_TEMPLATE = "Question: {question}\nLet's solve this step by step.\nAnswer:\n"

# Four original, hand-written GSM8K-style exemplars. They are intentionally
# NOT sampled from GSM8K (and definitely not from its test split); their
# normalized questions are checked against the official test split below.
FEW_SHOT_EXAMPLES: tuple[dict[str, str], ...] = (
    {
        "question": (
            "A bakery bakes 12 trays of muffins. Each tray holds 9 muffins. "
            "They sell 5 dozen muffins in the morning. How many muffins are left?"
        ),
        "answer": (
            "Each tray holds 9 muffins, so 12 trays hold 12 x 9 = 108 muffins.\n"
            "5 dozen muffins is 5 x 12 = 60 muffins.\n"
            "108 - 60 = 48 muffins are left.\n"
            "#### 48"
        ),
    },
    {
        "question": (
            "Liam saves $7 every weekday and $12 on Saturday. He does not save "
            "on Sunday. How much money does he save in 3 weeks?"
        ),
        "answer": (
            "Each week Liam saves 5 x $7 = $35 on weekdays.\n"
            "Adding Saturday gives $35 + $12 = $47 per week.\n"
            "Over 3 weeks he saves 3 x $47 = $141.\n"
            "#### 141"
        ),
    },
    {
        "question": (
            "A train travels 84 km in 1.5 hours. At the same average speed, how "
            "far does it travel in 4 hours?"
        ),
        "answer": (
            "The speed is 84 / 1.5 = 56 km per hour.\n"
            "In 4 hours the train travels 56 x 4 = 224 km.\n"
            "#### 224"
        ),
    },
    {
        "question": (
            "A crate contains 8 boxes. Each box contains 6 packs, and each pack "
            "contains 15 pencils. If 37 pencils are damaged, how many pencils "
            "are in good condition?"
        ),
        "answer": (
            "There are 8 x 6 = 48 packs in the crate.\n"
            "Those packs hold 48 x 15 = 720 pencils.\n"
            "After removing 37 damaged pencils, 720 - 37 = 683 are good.\n"
            "#### 683"
        ),
    },
)


# ---------------------------------------------------------------------------
# Normalization / hashing helpers
# ---------------------------------------------------------------------------
def normalize_question(question: str) -> str:
    """NFKC-normalize, lowercase and collapse whitespace for overlap checks."""
    text = unicodedata.normalize("NFKC", str(question)).strip().lower()
    return " ".join(text.split())


def _question_hash(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()


def _question_digest(rows: Iterable[dict]) -> str:
    """Order-independent SHA256 over per-question hashes."""
    hashes = sorted(_question_hash(row["question"]) for row in rows)
    return hashlib.sha256("\n".join(hashes).encode("utf-8")).hexdigest()


def _question_set(rows: Iterable[dict]) -> set[str]:
    return {_question_hash(row["question"]) for row in rows}


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_few_shot_overlap(test_questions: Iterable[str]) -> dict[str, Any]:
    """Check that no few-shot exemplar duplicates an official test question."""
    test_hashes = {_question_hash(q) for q in test_questions}
    overlaps = [
        example["question"]
        for example in FEW_SHOT_EXAMPLES
        if _question_hash(example["question"]) in test_hashes
    ]
    return {
        "num_examples": len(FEW_SHOT_EXAMPLES),
        "overlap_count": len(overlaps),
        "overlapping_questions": overlaps,
        "verified": len(overlaps) == 0,
    }


# ---------------------------------------------------------------------------
# Prompt / SFT formatting
# ---------------------------------------------------------------------------
def _format_answer_block(answer: str) -> str:
    return answer.strip()


def format_prompt(question: str, few_shot: bool = False) -> str:
    """Build the canonical GSM8K prompt.

    Zero-shot::

        Question: {question}
        Let's solve this step by step.
        Answer:

    With ``few_shot=True`` four original exemplars (same template and
    ``#### <number>`` answer format) are prepended.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    prefix = ""
    if few_shot:
        for example in FEW_SHOT_EXAMPLES:
            prefix += PROMPT_TEMPLATE.format(question=example["question"].strip())
            prefix += _format_answer_block(example["answer"]) + "\n\n"
    return prefix + PROMPT_TEMPLATE.format(question=question.strip())


def format_sft_example(example: dict) -> dict:
    """Convert a GSM8K row to TRL prompt-completion format (plus text fallback).

    The prompt ends exactly at ``Answer:\\n`` so that completion-only loss masks
    every prompt token; ``text`` is the concatenation for plain-LM fallbacks.
    """
    if "question" not in example or "answer" not in example:
        raise KeyError("example must contain 'question' and 'answer' keys")
    question = str(example["question"]).strip()
    completion = _format_answer_block(str(example["answer"]))
    prompt = format_prompt(question)
    return {
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
    }


# ---------------------------------------------------------------------------
# GSM8K answer extraction
# ---------------------------------------------------------------------------
_NUM_PATTERN = r"[-+]?\$?\s*(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_HASH_TAG_RE = re.compile(r"####\s*(?:final\s+answer\s*[:=]?\s*)?(" + _NUM_PATTERN + r")")
_BOXED_RE = re.compile(r"\\boxed\{\s*(" + _NUM_PATTERN + r")\s*\}")
_PHRASE_RE = re.compile(
    r"(?:the\s+)?(?:final\s+)?answer\s+is\s*[:=]?\s*(" + _NUM_PATTERN + r")",
    re.IGNORECASE,
)
_ANY_NUM_RE = re.compile(_NUM_PATTERN)


def _normalize_number(raw: str | int | float | Decimal | None) -> str | None:
    """Normalize ``$1,234.00`` -> ``1234``; return None when not numeric."""
    if raw is None:
        return None
    text = str(raw).strip()
    text = (
        text.replace(",", "")
        .replace("$", "")
        .replace("\u2212", "-")  # unicode minus
        .replace("\u00a0", " ")
        .replace(" ", "")
    )
    if not text:
        return None
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite():
        return None
    if value == 0:
        return "0"
    normalized = format(value, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def extract_gsm8k_answer(text: str) -> tuple[str | None, str]:
    """Extract the final numeric answer and report which pattern matched.

    Priority
    --------
    1. ``#### <number>`` (last valid match) -> ``"hash_tag"``
    2. ``\\boxed{<number>}`` or ``"the answer is <number>"`` -> ``"phrase_or_box"``
    3. last number anywhere in the text -> ``"last_number"``
    4. nothing numeric -> ``(None, "none")``

    The returned number is normalized (commas/``$``/trailing ``.0`` removed)
    so it can be compared with :func:`answers_match`.
    """
    if text is None:
        return None, "none"
    text = str(text)

    for match in reversed(list(_HASH_TAG_RE.finditer(text))):
        normalized = _normalize_number(match.group(1))
        if normalized is not None:
            return normalized, "hash_tag"

    for pattern in (_BOXED_RE, _PHRASE_RE):
        for match in reversed(list(pattern.finditer(text))):
            normalized = _normalize_number(match.group(1))
            if normalized is not None:
                return normalized, "phrase_or_box"

    for match in reversed(list(_ANY_NUM_RE.finditer(text))):
        normalized = _normalize_number(match.group(0))
        if normalized is not None:
            return normalized, "last_number"

    return None, "none"


def answers_match(pred: str | None, gold: str | None) -> bool:
    """Exact Decimal comparison after normalization (``18.00 == 18``)."""
    pred_norm = _normalize_number(pred)
    gold_norm = _normalize_number(gold)
    if pred_norm is None or gold_norm is None:
        return False
    try:
        return Decimal(pred_norm) == Decimal(gold_norm)
    except InvalidOperation:
        return False


# ---------------------------------------------------------------------------
# Dataset splitting
# ---------------------------------------------------------------------------
def _rows_from_split(split) -> list[dict[str, str]]:
    rows = []
    for item in split:
        rows.append(
            {
                "question": str(item["question"]).strip(),
                "answer": str(item["answer"]).strip(),
            }
        )
    return rows


def _build_manifest(
    data_dir: Path,
    rows_by_split: dict[str, list[dict]],
    source_sizes: dict[str, int],
    seed: int,
    val_size: int,
    few_shot_report: dict[str, Any],
) -> dict[str, Any]:
    files = {}
    for split in SPLITS:
        path = data_dir / f"{split}.jsonl"
        files[split] = {
            "name": path.name,
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
            "count": len(rows_by_split[split]),
        }

    qsets = {split: _question_set(rows_by_split[split]) for split in SPLITS}
    overlap = {
        f"{a}_{b}": len(qsets[a] & qsets[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }
    if any(overlap.values()):
        raise AssertionError(f"Normalized-question overlap detected: {overlap}")
    if not few_shot_report["verified"]:
        raise AssertionError(
            "Few-shot exemplars overlap the official GSM8K test split: "
            f"{few_shot_report['overlapping_questions']}"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": DATASET_ID,
            "config": DATASET_CONFIG,
            "source_sizes": source_sizes,
        },
        "seed": seed,
        "val_size": val_size,
        "counts": {split: len(rows_by_split[split]) for split in SPLITS},
        "files": files,
        "question_sha256": {
            split: _question_digest(rows_by_split[split]) for split in SPLITS
        },
        "unique_question_counts": {split: len(qsets[split]) for split in SPLITS},
        "overlap": overlap,
        "zero_overlap_asserted": True,
        "normalization": "NFKC + lowercase + collapse whitespace",
        "few_shot": few_shot_report,
        "split_strategy": (
            "random.Random(seed).shuffle(train_indices); first val_size indices "
            "-> val, remainder -> train; official test copied unchanged."
        ),
    }


def _reload_if_valid(
    data_dir: Path, manifest_path: Path, seed: int, val_size: int
) -> dict[str, Any] | None:
    if not manifest_path.exists():
        return None
    try:
        manifest = load_json(manifest_path)
    except Exception as exc:
        LOGGER.warning("Ignoring unreadable split manifest (%s); rebuilding.", exc)
        return None

    if manifest.get("schema_version") != SCHEMA_VERSION:
        return None
    if manifest.get("seed") != seed or manifest.get("val_size") != val_size:
        return None
    expected_counts = {
        "train": SOURCE_TRAIN_SIZE - val_size,
        "val": val_size,
        "test": SOURCE_TEST_SIZE,
    }
    if manifest.get("counts") != expected_counts:
        return None
    if not manifest.get("zero_overlap_asserted"):
        return None

    rows_by_split: dict[str, list[dict]] = {}
    try:
        for split in SPLITS:
            entry = manifest["files"][split]
            path = data_dir / entry["name"]
            if not path.exists():
                return None
            if path.stat().st_size != entry["bytes"]:
                return None
            if _sha256_file(path) != entry["sha256"]:
                return None
            rows = read_jsonl(path)
            if len(rows) != entry["count"]:
                return None
            if _question_digest(rows) != manifest["question_sha256"][split]:
                return None
            rows_by_split[split] = rows
    except Exception as exc:  # malformed manifest / unreadable or tampered files
        LOGGER.warning("Split files failed validation (%s); rebuilding.", exc)
        return None

    # Re-assert overlap and few-shot safety against the actual test rows.
    qsets = {split: _question_set(rows_by_split[split]) for split in SPLITS}
    if any(
        qsets[a] & qsets[b]
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    ):
        LOGGER.warning("Split overlap detected during reload; rebuilding.")
        return None
    report = verify_few_shot_overlap(row["question"] for row in rows_by_split["test"])
    if not report["verified"]:
        LOGGER.warning("Few-shot/test overlap detected during reload; rebuilding.")
        return None

    return {
        "train": rows_by_split["train"],
        "val": rows_by_split["val"],
        "test": rows_by_split["test"],
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "reloaded": True,
    }


def prepare_gsm8k_splits(
    data_dir: str | Path,
    seed: int = 42,
    val_size: int = DEFAULT_VAL_SIZE,
) -> dict[str, Any]:
    """Materialize reproducible GSM8K train/val/test JSONL splits.

    The official train split (7473 rows) is deterministically shuffled with
    ``random.Random(seed)``; the first ``val_size`` indices form the validation
    split and the rest form the training split. The official test split (1319
    rows) is copied untouched.

    Writes ``train.jsonl``, ``val.jsonl``, ``test.jsonl`` and
    ``split_manifest.json`` (SHA256 file/question hashes + zero-overlap
    assertion). If a valid manifest already matches, files are reloaded
    instead of re-downloaded (idempotent).

    Returns
    -------
    dict with keys ``train``, ``val``, ``test`` (lists of dicts), ``manifest``,
    ``manifest_path`` and ``reloaded``.
    """
    if val_size <= 0 or val_size >= SOURCE_TRAIN_SIZE:
        raise ValueError(f"val_size must be in (0, {SOURCE_TRAIN_SIZE}), got {val_size}")

    data_dir = Path(data_dir)
    manifest_path = data_dir / "split_manifest.json"

    cached = _reload_if_valid(data_dir, manifest_path, seed, val_size)
    if cached is not None:
        LOGGER.info("Reloaded existing GSM8K splits from %s", data_dir)
        return cached

    # Imported lazily: keeps prompt/parser unit tests offline-friendly.
    from datasets import load_dataset

    LOGGER.info("Downloading/loading %s (%s) ...", DATASET_ID, DATASET_CONFIG)
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG)
    if "train" not in dataset or "test" not in dataset:
        raise ValueError(f"{DATASET_ID} is missing train/test splits: {list(dataset)}")

    source_train = _rows_from_split(dataset["train"])
    source_test = _rows_from_split(dataset["test"])
    if len(source_train) != SOURCE_TRAIN_SIZE:
        raise ValueError(
            f"Expected {SOURCE_TRAIN_SIZE} official train rows, found {len(source_train)}"
        )
    if len(source_test) != SOURCE_TEST_SIZE:
        raise ValueError(
            f"Expected {SOURCE_TEST_SIZE} official test rows, found {len(source_test)}"
        )

    indices = list(range(SOURCE_TRAIN_SIZE))
    random.Random(seed).shuffle(indices)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    rows_by_split = {
        "train": [source_train[i] for i in train_indices],
        "val": [source_train[i] for i in val_indices],
        "test": source_test,
    }

    # Zero-overlap guard before touching disk.
    qsets = {split: _question_set(rows_by_split[split]) for split in SPLITS}
    overlap = {
        f"{a}_{b}": len(qsets[a] & qsets[b])
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    }
    if any(overlap.values()):
        raise AssertionError(f"Normalized-question overlap detected: {overlap}")

    few_shot_report = verify_few_shot_overlap(
        row["question"] for row in rows_by_split["test"]
    )
    if not few_shot_report["verified"]:
        raise AssertionError(
            "Few-shot exemplars overlap the official GSM8K test split: "
            f"{few_shot_report['overlapping_questions']}"
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        write_jsonl(rows_by_split[split], data_dir / f"{split}.jsonl")

    manifest = _build_manifest(
        data_dir=data_dir,
        rows_by_split=rows_by_split,
        source_sizes={"train": SOURCE_TRAIN_SIZE, "test": SOURCE_TEST_SIZE},
        seed=seed,
        val_size=val_size,
        few_shot_report=few_shot_report,
    )
    save_json(manifest, manifest_path)
    LOGGER.info(
        "Wrote GSM8K splits: train=%d val=%d test=%d (seed=%d)",
        len(rows_by_split["train"]),
        len(rows_by_split["val"]),
        len(rows_by_split["test"]),
        seed,
    )

    return {
        "train": rows_by_split["train"],
        "val": rows_by_split["val"],
        "test": rows_by_split["test"],
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "reloaded": False,
    }


# ---------------------------------------------------------------------------
# Offline verification (``make verify-data``)
# ---------------------------------------------------------------------------
def verify_split_file(path: Path, entry: dict, question_digest: str) -> dict[str, Any]:
    """Check one split file against its manifest entry (SHA256, size, count, digest)."""
    if not path.exists():
        return {"status": "missing", "path": str(path)}
    rows = read_jsonl(path)
    checks = {
        "sha256": _sha256_file(path) == entry["sha256"],
        "bytes": path.stat().st_size == entry["bytes"],
        "count": len(rows) == entry["count"],
        "question_sha256": _question_digest(rows) == question_digest,
    }
    return {
        "status": "ok" if all(checks.values()) else "FAILED",
        "path": str(path),
        "rows": len(rows),
        "checks": checks,
    }


def verify_data(data_dir: str | Path, results_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify ``split_manifest.json`` against split files and prediction artifacts.

    * For every split file that exists, its SHA256, byte size, row count and
      question digest are compared with the manifest (missing files are
      reported as such, not as failures).
    * When all three splits are present, pairwise question overlap and
      few-shot/test overlap are re-asserted.
    * When ``results_dir`` contains ``eval_gsm8k/*_preds.jsonl`` files, the
      questions inside every prediction file must reproduce the manifest's
      test-split digest, i.e. every model was evaluated on exactly the
      recorded test set.
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir / "split_manifest.json"
    manifest = load_json(manifest_path)
    report: dict[str, Any] = {
        "manifest": str(manifest_path),
        "schema_version": manifest.get("schema_version"),
        "seed": manifest.get("seed"),
        "val_size": manifest.get("val_size"),
        "splits": {},
        "preds": {},
        "ok": True,
    }
    rows_by_split: dict[str, list[dict]] = {}
    for split in SPLITS:
        entry = manifest["files"][split]
        info = verify_split_file(
            data_dir / entry["name"], entry, manifest["question_sha256"][split]
        )
        report["splits"][split] = info
        if info["status"] == "FAILED":
            report["ok"] = False
        if info["status"] in ("ok", "FAILED"):
            rows_by_split[split] = read_jsonl(data_dir / entry["name"])

    if len(rows_by_split) == len(SPLITS):
        qsets = {s: _question_set(rows) for s, rows in rows_by_split.items()}
        overlap = {
            f"{a}_{b}": len(qsets[a] & qsets[b])
            for i, a in enumerate(SPLITS)
            for b in SPLITS[i + 1 :]
        }
        few_shot = verify_few_shot_overlap(r["question"] for r in rows_by_split["test"])
        report["overlap"] = overlap
        report["few_shot_overlap"] = few_shot["overlap_count"]
        if any(overlap.values()) or not few_shot["verified"]:
            report["ok"] = False

    if results_dir is not None:
        preds_dir = Path(results_dir) / "eval_gsm8k"
        expected = manifest["question_sha256"]["test"]
        for path in sorted(preds_dir.glob("*_preds.jsonl")):
            rows = read_jsonl(path)
            digest = _question_digest(rows)
            ok = digest == expected and len(rows) == manifest["counts"]["test"]
            report["preds"][path.stem] = {
                "rows": len(rows), "question_sha256": digest, "status": "ok" if ok else "FAILED"
            }
            report["ok"] = report["ok"] and ok
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Verify GSM8K split manifest and prediction files.")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results", help="Set to '' to skip prediction checks.")
    args = p.parse_args(argv)
    report = verify_data(args.data_dir, args.results_dir or None)
    print(f"Manifest: {report['manifest']} (schema {report['schema_version']}, seed {report['seed']})")
    for split, info in report["splits"].items():
        if info["status"] == "missing":
            print(f"  {split:5s}: MISSING  {info['path']} (rebuild with prepare_gsm8k_splits)")
        else:
            print(f"  {split:5s}: {info['status']:6s}  rows={info['rows']}  checks={info['checks']}")
    if "overlap" in report:
        print(f"  overlap: {report['overlap']}  few-shot/test overlap: {report['few_shot_overlap']}")
    n_ok = sum(1 for v in report["preds"].values() if v["status"] == "ok")
    print(f"  prediction files matching the manifest test digest: {n_ok}/{len(report['preds'])}")
    for name, info in report["preds"].items():
        if info["status"] != "ok":
            print(f"    {name}: {info['status']} rows={info['rows']} digest={info['question_sha256']}")
    print("VERIFY_DATA_OK" if report["ok"] else "VERIFY_DATA_FAILED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Aggregate experiment results into summary tables, statistics and error analysis.

Reads the artifacts written by ``run_suite.py`` under ``results/``:

* ``train/<exp>/train_summary.json``                       (train_peft.py)
* ``eval_gsm8k/<exp>_metrics.json`` + ``<exp>_preds.jsonl`` (eval_gsm8k.py)
* ``eval_ppl/<exp>_ppl.json``                               (eval_ppl.py)
* ``bench/<exp>_bench.json``                               (bench_inference.py)

All inputs are optional: missing artifacts are reported as ``N/A`` in the
markdown tables and ``null`` in JSON. Paired statistics are only computed when
both models have predictions for the exact same sample indices. Nothing in
this module modifies anything under ``results/``.

Statistics (implementations in ``src/stats.py``)
------------------------------------------------
* Exact two-sided McNemar test on discordant pairs for every model against the
  reference and for a set of direct pairs.
* Percentile-bootstrap 95% CIs (10,000 resamples of the evaluation examples,
  seed 42) for every model's EM / strict EM / format compliance and for every
  pairwise delta. One shared resample index matrix is used for all of them.
* TOST equivalence tests (+/-2.0 pp and +/-2.5 pp) for near-tie pairs, using
  Tango's score interval for paired proportions.

Usage::

    python3 src/analyze_and_plot.py --results_dir results \
        --figures_dir figures --output_dir reports/generated
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.common import BYTES_PER_GB, BYTES_PER_GIB  # noqa: E402
from src.roofline import (  # noqa: E402
    L4_PEAK_BW_GBS,
    effective_bandwidth_gbs,
    geometry_from_mapping,
    kv_cache_bytes,
    pct_of_peak,
)
from src.stats import (  # noqa: E402
    BootstrapResampler,
    mcnemar_chi2,
    mcnemar_exact,
    paired_counts,
    paired_diff_ci_score,
    paired_diff_ci_wald,
    tost,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_A = "N/A"
# Generation budget used for every published GSM8K run (results/logs/*.log CMD lines).
EVAL_MAX_NEW_TOKENS = 384
BOOTSTRAP_N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
CI_ALPHA = 0.05
TOST_MARGINS_PP = (2.0, 2.5)

TRAIN_EXPS = ["lora_r16_bf16", "qlora_r16_nf4dq", "lora_r8_bf16"]
EVAL_EXPS = [
    "base_bf16_0shot",
    "base_bf16_4shot",
    "lora_r16_bf16_merged",
    "lora_r16_bf16_unmerged",
    "lora_r16_fp16_merged",
    "lora_r8_bf16_merged",
    "qlora_r16_nf4dq",
    "lora_r16_int8_t6",
    "lora_r16_int8_t0",
    "lora_r16_int4_nf4_dq",
    "lora_r16_int4_nf4",
    "lora_r16_int4_fp4",
]
REFERENCE_EXP = "lora_r16_bf16_merged"

# (model A, model B, what the "B minus A" contrast isolates)
DIRECT_PAIRS: List[Tuple[str, str, str]] = [
    (
        "lora_r16_int4_nf4_dq",
        "qlora_r16_nf4dq",
        "QLoRA adapter on an NF4-DQ base vs. post-training NF4-DQ of the merged LoRA model",
    ),
    (
        "lora_r16_int4_fp4",
        "lora_r16_int4_nf4",
        "NF4 vs. FP4 quantization grid (both without double quantization)",
    ),
    (
        "lora_r16_int4_nf4",
        "lora_r16_int4_nf4_dq",
        "Double quantization on vs. off (NF4)",
    ),
    (
        "lora_r16_int8_t0",
        "lora_r16_int8_t6",
        "LLM.int8() outlier decomposition on (t=6.0) vs. off (t=0.0)",
    ),
]
# Near-tie pairs probed with TOST. int8_t0 is included as a contrast that is
# expected to be inconclusive rather than equivalent.
TOST_PAIRS: List[Tuple[str, str]] = [
    (REFERENCE_EXP, "lora_r16_fp16_merged"),
    (REFERENCE_EXP, "lora_r16_int8_t6"),
    (REFERENCE_EXP, "lora_r8_bf16_merged"),
    (REFERENCE_EXP, "lora_r16_bf16_unmerged"),
    (REFERENCE_EXP, "lora_r16_int8_t0"),
]

ERROR_CATEGORIES = [
    "hard_truncation",
    "repetition_loop",
    "format_failure",
    "reasoning_or_arithmetic_error",
]
SUBCATEGORIES = [
    "near_miss_arithmetic",
    "sign_or_magnitude_error",
    "other_reasoning_error",
]
TAXONOMY_DEFINITIONS = {
    "hard_truncation": (
        "The generation used the whole max_new_tokens budget without emitting EOS "
        "(gen_tokens == 384)."
    ),
    "repetition_loop": (
        "Degenerate repetition (a character run, or a line/phrase repeated in a loop) "
        "in an output that still terminated within the budget."
    ),
    "format_failure": (
        "No explicit answer marker (#### / boxed / 'answer is'); the answer was taken "
        "from the last number or could not be parsed."
    ),
    "reasoning_or_arithmetic_error": "A well-formed but incorrect final answer.",
}
SUBCATEGORY_DEFINITIONS = {
    "near_miss_arithmetic": "Wrong formatted answer within 5% (or <= 1 absolute) of the gold value.",
    "sign_or_magnitude_error": "Wrong sign, or off by an integer power of ten (>= 10x).",
    "other_reasoning_error": "Any other wrong formatted answer.",
}

SHORT_LABELS = {
    "base_bf16_0shot": "Base 0-shot",
    "base_bf16_4shot": "Base 4-shot",
    "lora_r16_bf16_merged": "BF16 merged",
    "lora_r16_bf16_unmerged": "BF16 unmerged",
    "lora_r16_fp16_merged": "FP16 merged",
    "lora_r8_bf16_merged": "LoRA r8",
    "lora_r8_bf16": "LoRA r8",
    "lora_r16_bf16": "LoRA r16",
    "qlora_r16_nf4dq": "QLoRA r16",
    "lora_r16_int8_t6": "INT8 t6",
    "lora_r16_int8_t0": "INT8 t0",
    "lora_r16_int4_nf4_dq": "NF4-DQ",
    "lora_r16_int4_nf4": "NF4",
    "lora_r16_int4_fp4": "FP4",
}
TRAIN_TO_EVAL_ALIAS = {
    "lora_r16_bf16": "lora_r16_bf16_merged",
    "lora_r8_bf16": "lora_r8_bf16_merged",
    "qlora_r16_nf4dq": "qlora_r16_nf4dq",
}
PPL_ALIAS = {"base_bf16_0shot": "base_bf16", "base_bf16_4shot": "base_bf16"}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        pass
    return rows


def _get(obj: Any, *path: Any, default: Any = None) -> Any:
    """Safe nested lookup through dict keys and integer list indices."""
    cur = obj
    for key in path:
        if isinstance(key, int) and isinstance(cur, (list, tuple)):
            if key < 0 or key >= len(cur):
                return default
            cur = cur[key]
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return default if cur is None else cur


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _int(value: Any) -> Optional[int]:
    x = _num(value)
    return None if x is None else int(round(x))


def _gib(obj: Any, gib_path: Sequence[Any], legacy_path: Sequence[Any]) -> Optional[float]:
    """Read a GiB value: prefer the explicit ``*_gib`` key, else a legacy ``*_gb`` name."""
    value = _num(_get(obj, *gib_path))
    if value is not None:
        return value
    return _num(_get(obj, *legacy_path))


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    x = _num(value)
    if x is None:
        return N_A
    if abs(x) >= 1000 and digits == 2:
        return f"{x:,.0f}{suffix}"
    return f"{x:,.{digits}f}{suffix}"


def _fmt_signed(value: Any, digits: int = 2, suffix: str = "") -> str:
    x = _num(value)
    return N_A if x is None else f"{x:+.{digits}f}{suffix}"


def _fmt_p(value: Any) -> str:
    x = _num(value)
    if x is None:
        return N_A
    return f"{x:.2e}" if x < 1e-4 else f"{x:.4f}"


def _fmt_ci(bounds: Any, digits: int = 2) -> str:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return N_A
    lo, hi = _num(bounds[0]), _num(bounds[1])
    if lo is None or hi is None:
        return N_A
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return "\n".join(out)


def _label(name: str) -> str:
    return SHORT_LABELS.get(name, name)


def pair_key(a: str, b: str) -> str:
    """Key naming the ``B vs A`` contrast."""
    return f"{b}_vs_{a}"


def _round4(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


# ---------------------------------------------------------------------------
# Result loading
# ---------------------------------------------------------------------------
class Results:
    """Lazy, tolerant accessor for all experiment artifacts."""

    def __init__(self, results_dir: Path, config_path: Optional[Path] = None) -> None:
        self.root = Path(results_dir)
        self.train_dir = self.root / "train"
        self.eval_dir = self.root / "eval_gsm8k"
        self.ppl_dir = self.root / "eval_ppl"
        self.bench_dir = self.root / "bench"
        config = _read_json(Path(config_path)) if config_path else None
        self.geometry = geometry_from_mapping(config)
        self._cache: Dict[str, Any] = {}

    def _cached(self, key: str, path: Path, loader: Callable) -> Any:
        if key not in self._cache:
            self._cache[key] = loader(path) if path.exists() else None
        return self._cache[key]

    def train(self, exp: str) -> Optional[Dict[str, Any]]:
        return self._cached(f"train:{exp}", self.train_dir / exp / "train_summary.json", _read_json)

    def metrics(self, exp: str) -> Optional[Dict[str, Any]]:
        return self._cached(f"metrics:{exp}", self.eval_dir / f"{exp}_metrics.json", _read_json)

    def preds(self, exp: str) -> List[Dict[str, Any]]:
        rows = self._cached(f"preds:{exp}", self.eval_dir / f"{exp}_preds.jsonl", _read_jsonl)
        return rows or []

    def ppl(self, exp: str) -> Optional[Dict[str, Any]]:
        key = PPL_ALIAS.get(exp, exp)
        return self._cached(f"ppl:{key}", self.ppl_dir / f"{key}_ppl.json", _read_json)

    def bench(self, exp: str) -> Optional[Dict[str, Any]]:
        return self._cached(f"bench:{exp}", self.bench_dir / f"{exp}_bench.json", _read_json)

    def ppl_value(self, exp: str) -> Optional[float]:
        return _num(_get(self.ppl(exp), "metrics", "ppl"))

    def weight_bytes(self, exp: str) -> Optional[float]:
        """Weight storage in bytes, resolved from the most primitive field available.

        The legacy ``weight_memory_gb`` name is unit-ambiguous in older
        artifacts: ``eval_gsm8k`` and ``bench`` stored GiB under it while
        ``eval_ppl`` and ``train_summary`` stored decimal GB. Exact byte fields
        are therefore preferred whenever they exist.
        """
        value = _num(_get(self.bench(exp), "memory", "weight_bytes"))
        if value is not None:
            return value
        metrics = self.metrics(exp) or {}
        value = _num(metrics.get("weight_memory_bytes"))
        if value is not None:
            return value
        value = _num(metrics.get("weight_memory_gib"))
        if value is not None:
            return value * BYTES_PER_GIB
        value = _num(metrics.get("weight_memory_gb"))
        if value is not None:
            return value * BYTES_PER_GIB  # legacy eval_gsm8k key held GiB
        ppl = self.ppl(exp) or {}
        for obj in (ppl.get("model") or {}, ppl.get("metrics") or {}):
            value = _num(obj.get("weight_memory_bytes"))
            if value is not None:
                return value
            value = _num(obj.get("weight_memory_gib"))
            if value is not None:
                return value * BYTES_PER_GIB
            value = _num(obj.get("weight_memory_gb"))
            if value is not None:
                return value * BYTES_PER_GB  # count_parameters reports decimal GB
        return None

    def load_vram(self, exp: str) -> Optional[float]:
        """Static GPU memory allocated right after model load, in GiB."""
        value = _gib(self.metrics(exp), ("model_load_vram", "allocated_gib"), ("model_load_vram", "allocated_gb"))
        if value is None:
            value = _gib(
                self.bench(exp),
                ("memory", "total_vram_after_load_gib"),
                ("memory", "total_vram_after_load_gb"),
            )
        return value

    def inference_vram(self, exp: str) -> Optional[float]:
        """Peak allocated GPU memory during GSM8K evaluation, in GiB."""
        return _gib(self.metrics(exp), ("peak_vram_allocated_gib",), ("peak_vram_allocated_gb",))

    def prefill_stats(self, exp: str, length: int = 512) -> Optional[Dict[str, Any]]:
        entry = next(
            (
                p
                for p in (self.bench(exp) or {}).get("prefill") or []
                if isinstance(p, dict) and _int(p.get("prompt_len")) == length
            ),
            None,
        )
        return entry if entry and _num(_get(entry, "ttft_ms", "mean")) is not None else None

    def decode_stats(self, exp: str, batch: int = 1) -> Optional[Dict[str, Any]]:
        entry = next(
            (
                d
                for d in (self.bench(exp) or {}).get("decode") or []
                if isinstance(d, dict) and _int(d.get("batch_size")) == batch
            ),
            None,
        )
        return entry if entry and _num(entry.get("tpot_ms")) is not None else None

    def ttft(self, exp: str, length: int = 512) -> Optional[float]:
        return _num(_get(self.prefill_stats(exp, length), "ttft_ms", "mean"))

    def ttft_std(self, exp: str, length: int = 512) -> Optional[float]:
        return _num(_get(self.prefill_stats(exp, length), "ttft_ms", "std"))

    def tpot(self, exp: str, batch: int = 1) -> Optional[float]:
        return _num((self.decode_stats(exp, batch) or {}).get("tpot_ms"))

    def tpot_std(self, exp: str, batch: int = 1) -> Optional[float]:
        entry = self.decode_stats(exp, batch) or {}
        value = _num(entry.get("tpot_std_ms"))
        if value is not None:
            return value
        std = _num(_get(entry, "decode_latency_ms", "std"))
        new_tokens = _int(entry.get("new_tokens")) or 0
        return (std / new_tokens) if std is not None and new_tokens > 0 else None

    def throughput(self, exp: str, batch: int) -> Optional[float]:
        return _num((self.decode_stats(exp, batch) or {}).get("decode_throughput_tok_s"))

    def bandwidth(self, exp: str, batch: int = 1) -> Optional[float]:
        """Effective decode bandwidth in decimal GB/s, recomputed from recorded primitives.

        Uses the raw ``weight_bytes`` and ``tpot_ms`` of the bench artifact plus
        the GQA KV-cache footprint (Qwen2.5-3B: 36 layers x 2 KV heads x 128
        head dim, 2 bytes per element). The ``estimated_effective_bandwidth_gbs``
        field stored in the bench files predates the GQA fix and is not used.
        """
        entry = self.decode_stats(exp, batch)
        if not entry:
            return None
        w_bytes = _num(entry.get("weight_bytes"))
        tpot_ms = _num(entry.get("tpot_ms"))
        prompt_len = _int(entry.get("prompt_len"))
        new_tokens = _int(entry.get("new_tokens"))
        if w_bytes is None or tpot_ms is None or tpot_ms <= 0 or not prompt_len or not new_tokens:
            return None
        kv_bytes = kv_cache_bytes(batch, prompt_len + new_tokens, **self.geometry)
        return effective_bandwidth_gbs(w_bytes + kv_bytes, tpot_ms)

    def bw_pct(self, exp: str, batch: int = 1) -> Optional[float]:
        bw = self.bandwidth(exp, batch)
        return pct_of_peak(bw) if bw is not None else None


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def pred_map(rows: Iterable[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        idx = _int(row.get("idx"))
        if idx is not None:
            out[idx] = row
    return out


def is_correct(row: Optional[Dict[str, Any]]) -> Optional[bool]:
    if row is None or "correct" not in row:
        return None
    value = row.get("correct")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return None


def is_strict_correct(row: Dict[str, Any]) -> bool:
    return "####" in str(row.get("raw_output", "")) and bool(is_correct(row))


def is_format_compliant(row: Dict[str, Any]) -> bool:
    return str(row.get("parse_mode", "unknown")) in ("hash_tag", "phrase_or_box")


def shared_indices(res: Results, exps: Sequence[str] = EVAL_EXPS) -> List[int]:
    maps = [pred_map(res.preds(e)) for e in exps if res.preds(e)]
    if not maps:
        return []
    shared = set(maps[0])
    for m in maps[1:]:
        shared &= set(m)
    return sorted(shared)


def correctness_vector(
    preds: Dict[int, Dict[str, Any]], indices: Sequence[int], predicate: Callable = is_correct
) -> List[float]:
    """0/1 vector of ``predicate`` evaluated on ``indices``."""
    return [1.0 if predicate(preds[i]) else 0.0 for i in indices]


# ---------------------------------------------------------------------------
# Error taxonomy (mutually exclusive; evaluated in priority order)
# ---------------------------------------------------------------------------
_CHAR_RUN_RE = re.compile(r"(.)\1{11,}")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_FORMATTED_MODES = ("hash_tag", "phrase_or_box")
_MIN_LOOP_LINE_CHARS = 12


def hit_length_limit(row: Dict[str, Any], max_new_tokens: int = EVAL_MAX_NEW_TOKENS) -> bool:
    """True when the generation used the whole token budget (no EOS was produced)."""
    if "hit_length_limit" in row:
        return bool(row["hit_length_limit"])
    gen_tokens = _num(row.get("gen_tokens"))
    return gen_tokens is not None and gen_tokens >= max_new_tokens


def detect_repetition_loop(text: str) -> bool:
    """Detect degenerate repetition in a generated output.

    Three signals, any of which counts as a loop: a single character repeated
    12 or more times, a line of at least 12 characters repeated three or more
    times in a row, or a line that ends with a block of three or more words
    repeated three or more times.
    """
    lines = [ln.strip() for ln in str(text).split("\n")]
    lines = [ln for ln in lines if ln]
    if _CHAR_RUN_RE.search(str(text)):
        return True
    run = 1
    for prev, ln in zip(lines, lines[1:]):
        if ln == prev and len(ln) >= _MIN_LOOP_LINE_CHARS:
            run += 1
            if run >= 3:
                return True
        else:
            run = 1
    for ln in lines:
        toks = ln.split()
        for n in range(3, min(40, len(toks) // 3) + 1):
            block = toks[-n:]
            if toks[-3 * n :] == block * 3:
                return True
    return False


def _numbers(text: str) -> List[float]:
    out: List[float] = []
    for match in _NUM_RE.finditer(str(text)):
        try:
            out.append(float(match.group(0).replace(",", "")))
        except ValueError:
            continue
    return out


def error_subcategory(row: Dict[str, Any]) -> str:
    """Finer label for a wrong answer that was emitted in the expected format."""
    pred_nums = _numbers(str(row.get("pred_answer", "")))
    gold_nums = _numbers(str(row.get("gold_answer", "")))
    if not pred_nums or not gold_nums:
        return "other_reasoning_error"
    pred, gold = pred_nums[-1], gold_nums[-1]
    if pred != 0 and gold != 0:
        log_ratio = math.log10(abs(pred / gold))
        if pred == -gold or (abs(log_ratio - round(log_ratio)) < 1e-6 and abs(round(log_ratio)) >= 1):
            return "sign_or_magnitude_error"
    if abs(pred - gold) <= 1.0 or abs(pred - gold) / max(abs(gold), 1.0) <= 0.05:
        return "near_miss_arithmetic"
    return "other_reasoning_error"


def classify_error(row: Dict[str, Any], max_new_tokens: int = EVAL_MAX_NEW_TOKENS) -> str:
    """Assign exactly one error category to an incorrect prediction.

    Priority: hard truncation (the token budget was exhausted) > repetition loop
    (degenerate text that still terminated) > format failure (no explicit answer
    marker) > reasoning or arithmetic error (a well-formed but wrong answer).
    """
    if hit_length_limit(row, max_new_tokens):
        return "hard_truncation"
    if detect_repetition_loop(row.get("raw_output", "")):
        return "repetition_loop"
    if str(row.get("parse_mode", "unknown") or "unknown") not in _FORMATTED_MODES:
        return "format_failure"
    return "reasoning_or_arithmetic_error"


def average_gen_tokens(rows: Sequence[Dict[str, Any]]) -> float:
    values = [v for v in (_num(r.get("gen_tokens")) for r in rows) if v is not None]
    return (sum(values) / len(values)) if values else 0.0


def _snippet(text: str, limit: int = 420) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _case_row(exp: str, row: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """Describe one incorrect prediction using the model's real recorded statistics."""
    raw = str(row.get("raw_output", "") or "")
    return {
        "model": exp,
        "idx": _int(row.get("idx")),
        "question": _snippet(row.get("question", ""), 300),
        "gold_answer": str(row.get("gold_answer", "")),
        "pred_answer": str(row.get("pred_answer", "")),
        "parse_mode": str(row.get("parse_mode", "unknown")),
        "gen_tokens": _int(row.get("gen_tokens")),
        "hit_length_limit": hit_length_limit(row),
        "repetition_loop": detect_repetition_loop(raw),
        "error_category": classify_error(row),
        "error_subcategory": error_subcategory(row),
        "reason": reason,
        "raw_output": _snippet(raw),
    }


def collect_bad_cases(
    res: Results, exp: str, ref_preds: Dict[int, Dict[str, Any]], max_cases: int = 5
) -> List[Dict[str, Any]]:
    """Pick representative wrong cases, prioritizing reference-correct -> other-wrong flips."""
    other = pred_map(res.preds(exp))
    regressions: List[Dict[str, Any]] = []
    both_wrong: List[Dict[str, Any]] = []
    for idx in sorted(set(ref_preds) & set(other)):
        row = other[idx]
        if is_correct(row):
            continue
        reason = (
            f"{_label(REFERENCE_EXP)} correct, {_label(exp)} wrong"
            if is_correct(ref_preds[idx])
            else "both models wrong"
        )
        case = _case_row(exp, row, reason)
        case["reference"] = {
            "correct": is_correct(ref_preds[idx]),
            "pred_answer": str(ref_preds[idx].get("pred_answer", "")),
            "parse_mode": str(ref_preds[idx].get("parse_mode", "unknown")),
            "raw_output": _snippet(ref_preds[idx].get("raw_output", "")),
        }
        (regressions if is_correct(ref_preds[idx]) else both_wrong).append(case)

    def choose(cases: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """Take up to ``limit`` cases: distinct error categories first, then by index."""
        if limit <= 0:
            return []
        picked: List[Dict[str, Any]] = []
        picked_ids: set = set()
        for category_first in (True, False):
            for case in cases:
                if len(picked) >= limit:
                    return picked
                if id(case) in picked_ids:
                    continue
                if category_first and any(c["error_category"] == case["error_category"] for c in picked):
                    continue
                picked_ids.add(id(case))
                picked.append(case)
        return picked

    n_reg = min(len(regressions), max_cases)
    return choose(regressions, n_reg) + choose(both_wrong, max_cases - n_reg)


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------
def pair_statistics(
    res: Results, a: str, b: str, indices: Sequence[int], boot: Optional[BootstrapResampler] = None
) -> Optional[Dict[str, Any]]:
    """McNemar test, paired CIs and bootstrap CI for ``EM(B) - EM(A)`` in pp."""
    pa, pb = pred_map(res.preds(a)), pred_map(res.preds(b))
    if not pa or not pb or not indices:
        return None
    va = correctness_vector(pa, indices)
    vb = correctness_vector(pb, indices)
    counts = paired_counts([bool(x) for x in va], [bool(x) for x in vb])
    n = sum(counts.values())
    a_only, b_only = counts["a_only_correct"], counts["b_only_correct"]
    ci_score = paired_diff_ci_score(
        counts["both_correct"], a_only, b_only, counts["both_wrong"], CI_ALPHA
    )
    ci_wald = paired_diff_ci_wald(
        counts["both_correct"], a_only, b_only, counts["both_wrong"], CI_ALPHA
    )
    out: Dict[str, Any] = {
        "a": a,
        "b": b,
        "n": n,
        "delta_pp": _round4(100.0 * (b_only - a_only) / n),
        "delta_strict_pp": _round4(
            100.0
            * (
                sum(correctness_vector(pb, indices, is_strict_correct))
                - sum(correctness_vector(pa, indices, is_strict_correct))
            )
            / n
        ),
        "both_correct": counts["both_correct"],
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": counts["both_wrong"],
        "mcnemar_exact_p_two_sided": mcnemar_exact(b_only, a_only),
        "mcnemar_chi2_p_two_sided": mcnemar_chi2(b_only, a_only),
        "delta_ci95_pp": {
            "method": "tango_score",
            "lower": _round4(100.0 * ci_score["lower"]),
            "upper": _round4(100.0 * ci_score["upper"]),
        },
        "delta_ci95_wald_pp": {
            "method": "paired_normal",
            "lower": _round4(100.0 * ci_wald["lower"]),
            "upper": _round4(100.0 * ci_wald["upper"]),
        },
    }
    if boot is not None:
        ci_boot = boot.delta_ci(va, vb, CI_ALPHA)
        out["delta_bootstrap_ci95_pp"] = [
            _round4(100.0 * ci_boot["lower"]),
            _round4(100.0 * ci_boot["upper"]),
        ]
    return out


def equivalence_results(pair: Dict[str, Any], margins: Sequence[float] = TOST_MARGINS_PP) -> Dict[str, Any]:
    """TOST at each margin plus a three-way verdict per margin.

    ``equivalent``    the 90% CI lies inside +/-margin (difference bounded by the margin)
    ``different``     equivalence not shown and the two-sided exact McNemar test is significant
    ``inconclusive``  neither equivalence nor a difference was established
    """
    a, b, c, d = pair["both_correct"], pair["a_only_correct"], pair["b_only_correct"], pair["both_wrong"]
    p_two = pair["mcnemar_exact_p_two_sided"]
    out: Dict[str, Any] = {}
    for margin in margins:
        t_score = tost(a, b, c, d, margin / 100.0, CI_ALPHA, method="score")
        t_wald = tost(a, b, c, d, margin / 100.0, CI_ALPHA, method="wald")
        ci90 = paired_diff_ci_score(a, b, c, d, alpha=2 * CI_ALPHA)
        if t_score["equivalent"]:
            verdict = "equivalent"
        elif p_two is not None and p_two < CI_ALPHA:
            verdict = "different"
        else:
            verdict = "inconclusive"
        out[f"{margin:g}pp"] = {
            "margin_pp": margin,
            "delta_pp": pair["delta_pp"],
            "ci90_pp": [_round4(100.0 * ci90["lower"]), _round4(100.0 * ci90["upper"])],
            "p_tost_score": t_score["p_tost"],
            "equivalent_score": t_score["equivalent"],
            "p_tost_normal": t_wald["p_tost"],
            "equivalent_normal": t_wald["equivalent"],
            "mcnemar_exact_p_two_sided": p_two,
            "verdict": verdict,
        }
    return out


# ---------------------------------------------------------------------------
# Summary tables / metrics
# ---------------------------------------------------------------------------
def _train_vram(data: Dict[str, Any], key: str) -> Optional[float]:
    return _gib(data, (f"{key}_gib",), (f"{key}_gb",))


def build_summary(
    res: Results,
    boot: Optional[BootstrapResampler] = None,
    indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    indices = list(indices) if indices is not None else shared_indices(res)
    n_eval = len(indices)

    def ci_pp(exp: str, predicate: Callable) -> Optional[List[float]]:
        if boot is None or not indices or not res.preds(exp):
            return None
        vec = correctness_vector(pred_map(res.preds(exp)), indices, predicate)
        ci = boot.mean_ci(vec, CI_ALPHA)
        return [_round4(100.0 * ci["lower"]), _round4(100.0 * ci["upper"])]

    # ---- Table 1: PEFT training ----
    train_metrics: Dict[str, Any] = {}
    for exp in TRAIN_EXPS:
        data = res.train(exp) or {}
        hp = data.get("hyperparams") or {}
        weight_bytes = _num(data.get("weight_memory_bytes"))
        weight_dec_gb = _num(data.get("weight_memory_gb"))
        weight_gib = _num(data.get("weight_memory_gib"))
        if weight_gib is None and weight_bytes is not None:
            weight_gib = weight_bytes / BYTES_PER_GIB
        if weight_gib is None and weight_dec_gb is not None:
            weight_gib = weight_dec_gb * BYTES_PER_GB / BYTES_PER_GIB
        eval_history = data.get("eval_history") or []
        eval_losses = [v for v in (_num(e.get("eval_loss")) for e in eval_history) if v is not None]
        wall = _num(data.get("train_wall_time_sec"))
        eval_exp = TRAIN_TO_EVAL_ALIAS.get(exp, exp)
        em = _num(_get(res.metrics(eval_exp), "exact_match_acc"))
        strict = _num(_get(res.metrics(eval_exp), "strict_hash_acc"))
        fmt = _num(_get(res.metrics(eval_exp), "format_compliance_rate"))
        train_metrics[exp] = {
            "eval_alias": eval_exp,
            "total_params": _int(data.get("total_params")),
            "trainable_params": _int(data.get("trainable_params")),
            "trainable_pct": _num(data.get("trainable_pct")),
            "weight_bytes": weight_bytes,
            "weight_gib": weight_gib,
            "weight_decimal_gb": weight_dec_gb,
            "pre_train_vram_gib": _train_vram(data, "model_memory_before_train"),
            "peak_train_vram_gib": _train_vram(data, "peak_vram_allocated"),
            "wall_time_s": wall,
            "wall_time_min": (wall / 60.0) if wall is not None else None,
            "tokens_per_sec": _num(data.get("tokens_per_sec")),
            "train_tokens": _int(data.get("train_tokens")),
            "global_steps": _int(data.get("global_steps")),
            "final_train_loss": _num(data.get("final_train_loss")),
            "final_eval_loss": _num(data.get("final_eval_loss")),
            "best_eval_loss": min(eval_losses) if eval_losses else None,
            "last_eval_is_best": (abs(eval_losses[-1] - min(eval_losses)) < 1e-12) if eval_losses else None,
            "gsm8k_test_em_pct": _round4(em * 100.0) if em is not None else None,
            "gsm8k_test_em_ci95_pp": ci_pp(eval_exp, is_correct),
            "strict_hash_em_pct": _round4(strict * 100.0) if strict is not None else None,
            "strict_hash_em_ci95_pp": ci_pp(eval_exp, is_strict_correct),
            "format_compliance_pct": _round4(fmt * 100.0) if fmt is not None else None,
            "wikitext2_ppl": res.ppl_value(eval_exp),
            "method": hp.get("method") or data.get("method"),
            "lora_r": hp.get("lora_r"),
            "available": bool(data),
        }

    # ---- Pairwise statistics ----
    pairwise: Dict[str, Any] = {}
    if n_eval:
        for exp in EVAL_EXPS:
            if exp == REFERENCE_EXP:
                continue
            stats = pair_statistics(res, REFERENCE_EXP, exp, indices, boot)
            if stats:
                stats["question"] = f"{_label(exp)} vs. {_label(REFERENCE_EXP)} (reference)"
                pairwise[pair_key(REFERENCE_EXP, exp)] = stats
        for a, b, question in DIRECT_PAIRS:
            stats = pair_statistics(res, a, b, indices, boot)
            if stats:
                stats["question"] = question
                pairwise[pair_key(a, b)] = stats

    # ---- Table 2: quantization & deployment trade-off ----
    eval_metrics: Dict[str, Any] = {}
    ref_ppl = res.ppl_value(REFERENCE_EXP)
    for exp in EVAL_EXPS:
        metrics = res.metrics(exp) or {}
        em = _num(metrics.get("exact_match_acc"))
        strict = _num(metrics.get("strict_hash_acc"))
        fmt = _num(metrics.get("format_compliance_rate"))
        ppl = res.ppl_value(exp)
        wb = res.weight_bytes(exp)
        pstats = pairwise.get(pair_key(REFERENCE_EXP, exp))
        rows = res.preds(exp)
        eval_metrics[exp] = {
            "gsm8k_em_pct": _round4(em * 100.0) if em is not None else None,
            "gsm8k_em_ci95_pp": ci_pp(exp, is_correct),
            "delta_vs_bf16_merged_pp": pstats["delta_pp"] if pstats else None,
            "delta_vs_bf16_merged_ci95_pp": pstats["delta_ci95_pp"] if pstats else None,
            "delta_vs_bf16_merged_bootstrap_ci95_pp": (pstats or {}).get("delta_bootstrap_ci95_pp"),
            "mcnemar_exact_p_two_sided": (pstats or {}).get("mcnemar_exact_p_two_sided"),
            "strict_hash_em_pct": _round4(strict * 100.0) if strict is not None else None,
            "strict_hash_em_ci95_pp": ci_pp(exp, is_strict_correct),
            "format_compliance_pct": _round4(fmt * 100.0) if fmt is not None else None,
            "format_compliance_ci95_pp": ci_pp(exp, is_format_compliant),
            "wikitext2_ppl": ppl,
            "delta_ppl": _round4(ppl - ref_ppl) if (ppl is not None and ref_ppl is not None) else None,
            "weight_bytes": wb,
            "weight_gib": _round4(wb / BYTES_PER_GIB) if wb is not None else None,
            "weight_decimal_gb": _round4(wb / BYTES_PER_GB) if wb is not None else None,
            "load_vram_gib": res.load_vram(exp),
            "peak_eval_vram_gib": res.inference_vram(exp),
            "ttft_512_ms": res.ttft(exp, 512),
            "ttft_512_std_ms": res.ttft_std(exp, 512),
            "decode_tpot_bs1_ms_per_tok": res.tpot(exp, 1),
            "decode_tpot_bs1_std_ms": res.tpot_std(exp, 1),
            "decode_throughput_bs1_tok_s": res.throughput(exp, 1),
            "decode_throughput_bs16_tok_s": res.throughput(exp, 16),
            "effective_bw_bs1_gbs": _round4(res.bandwidth(exp, 1)),
            "effective_bw_pct_of_l4": _round4(res.bw_pct(exp, 1)),
            "num_hard_truncations": (sum(1 for r in rows if hit_length_limit(r)) if rows else None),
            "avg_gen_tokens": _num(metrics.get("avg_gen_tokens")),
            "num_eval_samples": _int(metrics.get("num_samples")),
            "available": bool(metrics),
        }

    equivalence: Dict[str, Any] = {}
    for a, b in TOST_PAIRS:
        stats = pairwise.get(pair_key(a, b))
        if stats:
            equivalence[pair_key(a, b)] = equivalence_results(stats)

    summary_metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(res.root),
        "reference_model": REFERENCE_EXP,
        "l4_peak_bw_gbs": L4_PEAK_BW_GBS,
        "n_eval_samples": n_eval,
        "statistics": {
            "mcnemar": "two-sided exact binomial test on discordant pairs",
            "paired_ci": "Tango (1998) score interval for paired proportions; Wald interval also reported",
            "bootstrap": {
                "method": "percentile",
                "n_resamples": boot.n_resamples if boot else BOOTSTRAP_N_RESAMPLES,
                "seed": boot.seed if boot else BOOTSTRAP_SEED,
                "alpha": CI_ALPHA,
                "note": "one shared resample index matrix for every statistic",
            },
            "tost": {
                "margins_pp": list(TOST_MARGINS_PP),
                "alpha": CI_ALPHA,
                "verdicts": {
                    "equivalent": "90% CI lies inside the margin",
                    "different": "equivalence not shown and two-sided McNemar p < 0.05",
                    "inconclusive": "neither equivalence nor a difference was established",
                },
            },
        },
        "units": {
            "memory": "GiB (1024^3 bytes) unless a key says _gb (10^9 bytes)",
            "bandwidth": "decimal GB/s; L4 nominal peak 300 GB/s",
            "accuracy": "percent; deltas in percentage points (pp)",
            "bandwidth_note": (
                "recomputed from weight_bytes + GQA KV-cache bytes and tpot_ms; dequantization "
                "metadata is not included because it was not recorded for the bench runs"
            ),
        },
        "coverage": {
            "training": f"{sum(1 for e in TRAIN_EXPS if res.train(e))}/{len(TRAIN_EXPS)}",
            "gsm8k": f"{sum(1 for e in EVAL_EXPS if res.metrics(e))}/{len(EVAL_EXPS)}",
            "wikitext2_ppl": f"{sum(1 for e in EVAL_EXPS if res.ppl(e))}/{len(EVAL_EXPS)}",
            "inference_bench": f"{sum(1 for e in EVAL_EXPS if res.bench(e))}/{len(EVAL_EXPS)}",
        },
        "table1_peft_training": train_metrics,
        "table2_quantization_deployment": eval_metrics,
        "pairwise": pairwise,
        "equivalence": equivalence,
    }
    return {"summary_metrics": summary_metrics}


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------
def build_error_analysis(res: Results, pairwise: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    ref_preds = pred_map(res.preds(REFERENCE_EXP))
    per_model: Dict[str, Any] = {}
    taxonomy_rows: List[List[str]] = []
    for exp in EVAL_EXPS:
        rows = res.preds(exp)
        if not rows:
            continue
        incorrect = [r for r in rows if is_correct(r) is False]
        categories = Counter(classify_error(r) for r in incorrect)
        subcats = Counter(
            error_subcategory(r)
            for r in incorrect
            if classify_error(r) == "reasoning_or_arithmetic_error"
        )
        truncated = [r for r in rows if hit_length_limit(r)]
        per_model[exp] = {
            "num_samples": len(rows),
            "num_correct": sum(1 for r in rows if is_correct(r) is True),
            "num_incorrect": len(incorrect),
            "num_hard_truncations": len(truncated),
            "num_truncated_correct": sum(1 for r in truncated if is_correct(r) is True),
            "num_repetition_loops": sum(1 for r in rows if detect_repetition_loop(r.get("raw_output", ""))),
            "taxonomy_counts": {cat: categories.get(cat, 0) for cat in ERROR_CATEGORIES},
            "taxonomy_pct_of_incorrect": {
                cat: _round4(100.0 * categories.get(cat, 0) / len(incorrect)) if incorrect else 0.0
                for cat in ERROR_CATEGORIES
            },
            "subcategory_counts": {sub: subcats.get(sub, 0) for sub in SUBCATEGORIES},
            "avg_gen_tokens": average_gen_tokens(rows),
        }
        taxonomy_rows.append(
            [exp] + [str(categories.get(cat, 0)) for cat in ERROR_CATEGORIES] + [str(len(incorrect))]
        )

    bad_cases: Dict[str, Any] = {}
    flip_rows: List[List[str]] = []
    for key, stats in pairwise.items():
        exp = stats["b"]
        if stats["a"] != REFERENCE_EXP or exp not in per_model:
            continue
        bad_cases[exp] = collect_bad_cases(res, exp, ref_preds)
        flip_rows.append(
            [
                exp,
                str(stats["n"]),
                str(stats["both_correct"]),
                str(stats["a_only_correct"]),
                str(stats["b_only_correct"]),
                str(stats["both_wrong"]),
                _fmt_p(stats["mcnemar_exact_p_two_sided"]),
                _fmt_p(stats["mcnemar_chi2_p_two_sided"]),
            ]
        )

    lines = [
        "# Incorrect predictions by category",
        "",
        f"Reference model: `{REFERENCE_EXP}`. Categories are mutually exclusive and assigned in "
        f"priority order; a generation counts as truncated when it used all {EVAL_MAX_NEW_TOKENS} "
        "new tokens.",
        "",
        _md_table(
            ["Model"] + [c.replace("_", " ") for c in ERROR_CATEGORIES] + ["Total incorrect"],
            taxonomy_rows or [[N_A] * (len(ERROR_CATEGORIES) + 2)],
        ),
        "",
        "## Paired flips vs the BF16 merged reference",
        "",
        "McNemar tests are two-sided exact binomial tests over discordant pairs.",
        "",
        _md_table(
            [
                "Model", "Shared idx", "Both correct", "Reference only", "Other only",
                "Both wrong", "McNemar exact p", "Chi2 p",
            ],
            flip_rows or [[N_A] * 8],
        ),
        "",
        "## Representative cases (up to 5 per model)",
        "",
    ]
    for exp, cases in bad_cases.items():
        lines += [f"### {exp}", ""]
        if not cases:
            lines += ["_No incorrect predictions on shared indices._", ""]
            continue
        for n, case in enumerate(cases, 1):
            ref = case["reference"]
            lines += [
                f"**Case {n} - idx {case['idx']} - {case['reason']} - `{case['error_category']}`**",
                "",
                f"- Question: {case['question']}",
                f"- Gold: `{case['gold_answer']}`; predicted: `{case['pred_answer']}` "
                f"(parse `{case['parse_mode']}`, gen_tokens={case['gen_tokens']})",
                f"- {_label(exp)} output: {_snippet(case['raw_output'], 300)}",
                f"- {_label(REFERENCE_EXP)} ({'correct' if ref['correct'] else 'wrong'}, predicted "
                f"`{ref['pred_answer']}`): {_snippet(ref['raw_output'], 220)}",
                "",
            ]

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_model": REFERENCE_EXP,
        "max_new_tokens": EVAL_MAX_NEW_TOKENS,
        "taxonomy_definitions": TAXONOMY_DEFINITIONS,
        "subcategory_definitions": SUBCATEGORY_DEFINITIONS,
        "assignment_rule": (
            "Mutually exclusive; categories are checked in the order "
            + ", ".join(ERROR_CATEGORIES) + "."
        ),
        "per_model": per_model,
        "pairwise_flips": pairwise,
        "representative_bad_cases": bad_cases,
    }
    return payload, "\n".join(lines)


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def render_summary_markdown(summary: Dict[str, Any]) -> str:
    sm = summary["summary_metrics"]
    tm, em2, pairwise, equiv = (
        sm["table1_peft_training"],
        sm["table2_quantization_deployment"],
        sm["pairwise"],
        sm["equivalence"],
    )
    cov = sm["coverage"]

    train_rows = [
        [
            exp,
            _fmt(m["total_params"], 0),
            _fmt(m["trainable_params"], 0),
            _fmt(m["trainable_pct"], 4),
            _fmt(m["weight_gib"], 3),
            _fmt(m["pre_train_vram_gib"], 2),
            _fmt(m["peak_train_vram_gib"], 2),
            _fmt(m["wall_time_min"], 2),
            _fmt(m["tokens_per_sec"], 1),
            _fmt(m["final_train_loss"], 4),
            _fmt(m["best_eval_loss"], 4),
            _fmt(m["gsm8k_test_em_pct"], 2),
            _fmt(m["wikitext2_ppl"], 2),
        ]
        for exp, m in tm.items()
    ]
    eval_rows = [
        [
            exp,
            _fmt(m["gsm8k_em_pct"], 2),
            _fmt_ci(m["gsm8k_em_ci95_pp"]),
            _fmt_signed(m["delta_vs_bf16_merged_pp"], 2, " pp"),
            _fmt_p(m["mcnemar_exact_p_two_sided"]),
            _fmt(m["strict_hash_em_pct"], 2),
            _fmt(m["format_compliance_pct"], 2),
            _fmt(m["wikitext2_ppl"], 2),
            _fmt(m["weight_gib"], 3),
            _fmt(m["load_vram_gib"], 2),
            _fmt(m["peak_eval_vram_gib"], 2),
            _fmt(m["ttft_512_ms"], 1),
            _fmt(m["decode_tpot_bs1_ms_per_tok"], 2),
            _fmt(m["decode_throughput_bs1_tok_s"], 1),
            _fmt(m["decode_throughput_bs16_tok_s"], 1),
            _fmt(m["effective_bw_bs1_gbs"], 1),
            _fmt(m["effective_bw_pct_of_l4"], 1),
        ]
        for exp, m in em2.items()
    ]
    pair_rows = [
        [
            f"{_label(s['b'])} vs. {_label(s['a'])}",
            _fmt_signed(s["delta_pp"], 2),
            _fmt_ci([s["delta_ci95_pp"]["lower"], s["delta_ci95_pp"]["upper"]]),
            _fmt_ci(s.get("delta_bootstrap_ci95_pp")),
            str(s["a_only_correct"]),
            str(s["b_only_correct"]),
            _fmt_p(s["mcnemar_exact_p_two_sided"]),
        ]
        for s in pairwise.values()
    ]
    equiv_rows = []
    for key, by_margin in equiv.items():
        for margin, m in by_margin.items():
            equiv_rows.append(
                [
                    f"{_label(pairwise[key]['b'])} vs. {_label(pairwise[key]['a'])}",
                    f"+/-{m['margin_pp']:g} pp",
                    _fmt_signed(m["delta_pp"], 2),
                    _fmt_ci(m["ci90_pp"]),
                    _fmt_p(m["p_tost_score"]),
                    m["verdict"],
                ]
            )

    md = [
        "# Experiment summary",
        "",
        f"_Generated {sm['generated_at_utc']} - coverage: training {cov['training']}, "
        f"GSM8K {cov['gsm8k']}, perplexity {cov['wikitext2_ppl']}, inference bench "
        f"{cov['inference_bench']}._",
        "",
        "`N/A` means the corresponding result artifact was not found. Memory is in GiB "
        "(1024^3 bytes); effective bandwidth is in decimal GB/s against the L4 nominal "
        "300 GB/s.",
        "",
        "## Table 1 - PEFT training",
        "",
        _md_table(
            [
                "Model", "Total params", "Trainable params", "Trainable %", "Weight GiB",
                "Pre-train GiB", "Peak train VRAM GiB", "Wall min", "tok/s", "Final train loss",
                "Best eval loss", "GSM8K EM %", "WikiText-2 PPL",
            ],
            train_rows,
        ),
        "",
        "## Table 2 - Quantization and deployment trade-off",
        "",
        "Delta vs BF16 merged is in percentage points (pp); McNemar p-values are two-sided "
        "exact tests on exactly matched GSM8K sample indices. EM 95% CIs are percentile "
        f"bootstrap CIs ({sm['statistics']['bootstrap']['n_resamples']:,} resamples, seed "
        f"{sm['statistics']['bootstrap']['seed']}).",
        "",
        _md_table(
            [
                "Model", "GSM8K EM %", "EM 95% CI", "Delta vs BF16 merged", "McNemar exact p",
                "Strict #### EM %", "Format %", "WikiText-2 PPL", "Weight GiB", "Load VRAM GiB",
                "Eval peak VRAM GiB", "TTFT@512 ms", "TPOT bs1 ms/tok", "Throughput bs1 tok/s",
                "Throughput bs16 tok/s", "Eff BW bs1 GB/s", "Eff BW % of L4",
            ],
            eval_rows,
        ),
        "",
        "## Table 3 - Pairwise exact McNemar tests",
        "",
        "Delta is EM(B) - EM(A) in pp. 'A only' / 'B only' count examples that exactly one "
        "model of the pair answered correctly. The CI is Tango's score interval; the bootstrap "
        "CI resamples the matched examples.",
        "",
        _md_table(
            [
                "Contrast (B vs. A)", "Delta pp", "Delta 95% CI", "Bootstrap 95% CI",
                "A only", "B only", "McNemar exact p",
            ],
            pair_rows,
        ),
        "",
        "## Table 4 - Equivalence tests (TOST)",
        "",
        "`equivalent`: the 90% CI lies inside the margin. `different`: equivalence not shown "
        "and the two-sided McNemar test is significant at 0.05. `inconclusive`: neither was "
        "established.",
        "",
        _md_table(
            ["Contrast (B vs. A)", "Margin", "Delta pp", "90% CI", "p(TOST)", "Verdict"],
            equiv_rows,
        ),
        "",
    ]
    return "\n".join(md)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results", help="Root results directory")
    p.add_argument("--figures_dir", default="figures", help="Output directory for PNG figures")
    p.add_argument("--output_dir", default="reports/generated", help="Output directory for reports")
    p.add_argument("--config", default="configs/experiments.json", help="Experiment config (model geometry)")
    p.add_argument(
        "--no_figures", action="store_true", help="Only regenerate reports (skip figures)"
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    res = Results(Path(args.results_dir), Path(args.config))
    indices = shared_indices(res)
    boot = BootstrapResampler(len(indices), BOOTSTRAP_N_RESAMPLES, BOOTSTRAP_SEED) if indices else None

    summary = build_summary(res, boot, indices)
    out_dir = Path(args.output_dir)
    _write_json(out_dir / "summary_metrics.json", summary["summary_metrics"])
    _write_text(out_dir / "summary_tables.md", render_summary_markdown(summary))

    pairwise = summary["summary_metrics"]["pairwise"]
    error_payload, bad_cases_md = build_error_analysis(res, pairwise)
    _write_json(out_dir / "error_analysis.json", error_payload)
    _write_text(out_dir / "bad_cases.md", bad_cases_md)

    figures: List[str] = []
    if not args.no_figures:
        from src.figures import make_figures

        figures = make_figures(res, boot, indices, Path(args.figures_dir), error_payload)
    print(
        f"[analyze] wrote {len(figures)} figures to {args.figures_dir} and 4 reports to {out_dir} "
        f"(n_eval_samples={len(indices)}, pairwise={len(pairwise)}, equivalence={len(summary['summary_metrics']['equivalence'])})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Shared utilities for the LLM PEFT/quantization lab.

Everything in this module is intentionally import-safe on machines without a
GPU (or even without PyTorch): heavy imports are performed lazily so that the
pure-data helpers can be unit-tested anywhere.

Units
-----
Memory is always tracked in bytes and converted with explicit helpers:
``*_gib`` is binary gibibytes (÷ 1024³) and ``*_gb`` is decimal gigabytes
(÷ 10⁹). A few ``*_gb`` keys written by earlier versions of this code were
actually GiB (the CUDA memory counters); :func:`get_vram_stats` still emits
them as documented legacy aliases with their historical GiB values so that
older JSON artifacts and readers keep working.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LOGGER = logging.getLogger(__name__)

try:  # pragma: no cover - exercised only where torch is installed
    import torch
except Exception:  # pragma: no cover - ImportError or broken CUDA build
    torch = None  # type: ignore[assignment]

# Precision modes supported by :func:`load_model_and_tokenizer`.
DTYPE_PRECISIONS = ("bf16", "fp16")
QUANTIZED_PRECISIONS = (
    "int8_t6",
    "int8_t0",
    "int4_nf4_dq",
    "int4_nf4",
    "int4_fp4",
)
SUPPORTED_PRECISIONS = DTYPE_PRECISIONS + QUANTIZED_PRECISIONS

# Packages imported by the experiment scripts; recorded in every env snapshot.
CORE_PACKAGES = ("transformers", "peft", "bitsandbytes", "accelerate", "datasets")
# Installed-but-unused packages are only recorded on request (``extra_packages``).
OPTIONAL_PACKAGES = ("trl",)

BYTES_PER_GIB = 1024**3
BYTES_PER_GB = 10**9
GB_PER_GIB = BYTES_PER_GIB / BYTES_PER_GB  # 1.073741824

FILE_MODE_READABLE = 0o644


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------
def bytes_to_gib(nbytes: float) -> float:
    """Convert bytes to binary GiB (÷ 1024³)."""
    return float(nbytes) / BYTES_PER_GIB


def bytes_to_gb(nbytes: float) -> float:
    """Convert bytes to decimal GB (÷ 10⁹)."""
    return float(nbytes) / BYTES_PER_GB


def gib_to_gb(gib: float) -> float:
    """Convert binary GiB to decimal GB."""
    return float(gib) * GB_PER_GIB


def gb_to_gib(gb: float) -> float:
    """Convert decimal GB to binary GiB."""
    return float(gb) / GB_PER_GIB


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed Python, NumPy (if present), PyTorch and CUDA for reproducibility.

    ``PYTHONHASHSEED`` is also exported, which fixes hash randomization for
    child processes (the current interpreter's hash seed cannot be changed
    after start-up).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # NumPy is optional
        pass

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Best-effort: older torch builds may not expose this knob.
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Environment / VRAM introspection
# ---------------------------------------------------------------------------
def _pkg_version(name: str) -> str:
    """Return an installed distribution version without importing it."""
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "not installed"


def _git_sha(cwd: str | None = None) -> str | None:
    """Best-effort commit SHA of the repository containing this file."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd or str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return out or None
    except Exception:
        return None


def _os_info() -> dict[str, Any]:
    return {
        "os_platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
    }


def _gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "gpu_name": None,
        "vram_mib": None,
        "compute_capability": None,
        "driver_version": None,
        "bf16_supported": None,
        "device_count": 0,
    }
    if torch is None or not torch.cuda.is_available():
        return info

    try:
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_mib": round(props.total_memory / (1024**2), 1),
                "compute_capability": f"{props.major}.{props.minor}",
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "device_count": torch.cuda.device_count(),
            }
        )
    except Exception as exc:  # pragma: no cover - defensive
        LOGGER.warning("Could not query CUDA device properties: %s", exc)

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        info["driver_version"] = out.strip().splitlines()[0] if out.strip() else None
    except Exception:
        info["driver_version"] = None
    return info


def collect_env_info(
    extra_packages: Sequence[str] = (), include_optional: bool = False
) -> dict[str, Any]:
    """Collect GPU, driver, OS, git and library versions plus a UTC timestamp.

    ``trl`` and other packages no script imports are left out of the default
    snapshot; pass ``include_optional=True`` or name them in ``extra_packages``
    to record them.
    """
    gpu = _gpu_info()
    cuda_version = None
    if torch is not None:
        try:
            cuda_version = torch.version.cuda
        except Exception:
            cuda_version = None

    info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **_os_info(),
        "git_sha": _git_sha(),
        "gpu_name": gpu["gpu_name"],
        "vram_mib": gpu["vram_mib"],
        "compute_capability": gpu["compute_capability"],
        "driver_version": gpu["driver_version"],
        "bf16_supported": gpu["bf16_supported"],
        "device_count": gpu["device_count"],
        "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        "python": ".".join(str(x) for x in sys.version_info[:3]),
        "torch": getattr(torch, "__version__", None) if torch is not None else None,
        "cuda": cuda_version,
    }
    names = list(CORE_PACKAGES)
    if include_optional:
        names += list(OPTIONAL_PACKAGES)
    names += [p for p in extra_packages if p not in names]
    for name in names:
        info[name] = _pkg_version(name)
    return info


def reset_vram_stats(flush_cache: bool = True) -> None:
    """Reset CUDA peak-memory counters (no-op without CUDA).

    ``flush_cache=False`` only resets the peak counters and leaves the caching
    allocator's free blocks in place, which is the right choice between a
    warm-up and a timed region (releasing the cache would push ``cudaMalloc``
    latency into the first timed iteration).
    """
    if torch is None or not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    if flush_cache:
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


_VRAM_KEYS = ("allocated", "reserved", "max_allocated", "max_reserved")


def _vram_bytes(key: str) -> int | None:
    if torch is None or not torch.cuda.is_available():
        return None
    getters = {
        "allocated": torch.cuda.memory_allocated,
        "reserved": torch.cuda.memory_reserved,
        "max_allocated": torch.cuda.max_memory_allocated,
        "max_reserved": torch.cuda.max_memory_reserved,
    }
    return int(getters[key]())


def get_vram_stats() -> dict[str, float]:
    """Return current and peak CUDA memory in GiB rounded to 4 decimals.

    Canonical keys are ``*_gib``. The legacy ``*_gb`` keys are kept as
    aliases with the same (GiB) values for backward compatibility with
    earlier artifacts. Without CUDA every value is ``0.0``.
    """
    stats: dict[str, float] = {}
    for key in _VRAM_KEYS:
        nbytes = _vram_bytes(key)
        gib = 0.0 if nbytes is None else round(bytes_to_gib(nbytes), 4)
        stats[f"{key}_gib"] = gib
        stats[f"{key}_gb"] = gib  # legacy alias: historically GiB despite the name
    return stats


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def _require_torch():
    if torch is None:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "PyTorch is required for this operation but is not installed in the "
            "current interpreter. Run it in a CUDA environment."
        )
    return torch


def _torch_dtype(precision_mode: str):
    _require_torch()
    return torch.bfloat16 if precision_mode == "bf16" else torch.float16


def build_quantization_config(precision_mode: str):
    """Build the BitsAndBytesConfig for a quantized precision mode.

    Parameters
    ----------
    precision_mode:
        One of ``int8_t6``, ``int8_t0``, ``int4_nf4_dq``, ``int4_nf4``,
        ``int4_fp4``.
    """
    if precision_mode not in QUANTIZED_PRECISIONS:
        raise ValueError(
            f"{precision_mode!r} is not a quantized precision mode; "
            f"expected one of {QUANTIZED_PRECISIONS}."
        )
    _require_torch()
    from transformers import BitsAndBytesConfig

    if precision_mode in ("int8_t6", "int8_t0"):
        threshold = 6.0 if precision_mode == "int8_t6" else 0.0
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=threshold)

    if precision_mode == "int4_nf4_dq":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if precision_mode == "int4_nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    # int4_fp4
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def is_quantized_model(model: Any) -> bool:
    """Best-effort detection of a bitsandbytes 4-bit/8-bit model."""
    if model is None:
        return False
    for attr in ("is_loaded_in_4bit", "is_loaded_in_8bit", "is_quantized"):
        if bool(getattr(model, attr, False)):
            return True
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "quantization_config", None):
        return True
    return False


def _from_pretrained_with_dtype(cls, model_id: str, dtype, **kwargs):
    """Load with ``dtype=`` (transformers >=5) and fall back to ``torch_dtype``."""
    try:
        return cls.from_pretrained(model_id, dtype=dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        LOGGER.warning("dtype= unsupported by this transformers build; using torch_dtype=")
        kwargs.pop("dtype", None)
        return cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)


def load_model_and_tokenizer(
    model_id: str,
    precision_mode: str,
    adapter_path: str | os.PathLike | None = None,
    merge_adapter: bool = False,
    device_map: str | dict | None = "auto",
    padding_side: str = "right",
    trust_remote_code: bool = False,
    **model_kwargs: Any,
):
    """Load a causal LM + tokenizer in the requested precision.

    Parameters
    ----------
    model_id:
        Hugging Face model id (e.g. ``Qwen/Qwen2.5-3B``) or local path.
    precision_mode:
        ``bf16``, ``fp16``, ``int8_t6``, ``int8_t0``, ``int4_nf4_dq``,
        ``int4_nf4`` or ``int4_fp4``.
    adapter_path:
        Optional PEFT adapter directory to attach.
    merge_adapter:
        If True, merge the adapter into the base weights and return the plain
        model. Only valid for non-quantized ``bf16``/``fp16`` models.
    device_map:
        Forwarded to ``from_pretrained`` (``"auto"`` by default).
    padding_side:
        Tokenizer padding side (``"right"`` for training, ``"left"`` for
        batched generation).
    trust_remote_code:
        Forwarded to the HF loaders.
    **model_kwargs:
        Extra keyword arguments forwarded to ``from_pretrained``.

    Returns
    -------
    (model, tokenizer)
    """
    _require_torch()
    if precision_mode not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"Unsupported precision_mode={precision_mode!r}; "
            f"expected one of {SUPPORTED_PRECISIONS}."
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
        padding_side=padding_side,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(f"Tokenizer for {model_id} has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: dict[str, Any] = dict(model_kwargs)
    # precision_mode is authoritative; avoid duplicate/conflicting dtype kwargs.
    load_kwargs.pop("dtype", None)
    load_kwargs.pop("torch_dtype", None)
    load_kwargs["trust_remote_code"] = trust_remote_code
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    quantized = precision_mode in QUANTIZED_PRECISIONS
    if quantized:
        if merge_adapter:
            raise ValueError(
                "merge_adapter=True is invalid for quantized precision "
                f"{precision_mode!r}: merging an adapter into 4-bit/8-bit base "
                "weights is lossy/undefined. Load the adapter unmerged instead."
            )
        load_kwargs["quantization_config"] = build_quantization_config(precision_mode)
        if precision_mode in ("int8_t6", "int8_t0"):
            # MatMul8bitLt expects FP16 activations; setting dtype=float16 avoids
            # per-layer BF16->FP16 cast overhead and warning spam on BF16-native models.
            model = _from_pretrained_with_dtype(
                AutoModelForCausalLM, model_id, torch.float16, **load_kwargs
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    else:
        dtype = _torch_dtype(precision_mode)
        model = _from_pretrained_with_dtype(
            AutoModelForCausalLM, model_id, dtype, **load_kwargs
        )

    if adapter_path:
        from peft import PeftModel

        if merge_adapter and (quantized or is_quantized_model(model)):
            raise ValueError(
                "merge_adapter=True is only supported for non-quantized "
                "bf16/fp16 models; the loaded model is quantized."
            )
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
        if merge_adapter:
            LOGGER.info("Merging adapter %s into %s weights", adapter_path, precision_mode)
            model = model.merge_and_unload()

    return model, tokenizer


# ---------------------------------------------------------------------------
# Parameter / memory accounting
# ---------------------------------------------------------------------------
def _quant_state_bytes_of(param: Any) -> int:
    """Bytes held in a bitsandbytes ``quant_state`` (absmax / code / offset / state2)."""
    total = 0
    qs = getattr(param, "quant_state", None)
    if qs is None:
        return 0
    for attr in ("absmax", "code", "offset"):
        t = getattr(qs, attr, None)
        if torch.is_tensor(t):
            total += t.numel() * t.element_size()
    s2 = getattr(qs, "state2", None)
    if s2 is not None:
        for attr in ("absmax", "code"):
            t = getattr(s2, attr, None)
            if torch.is_tensor(t):
                total += t.numel() * t.element_size()
    return total


def quant_state_bytes(model: Any) -> int:
    """Total bytes of dequantization metadata (4-bit/8-bit ``quant_state`` tensors)."""
    _require_torch()
    return sum(_quant_state_bytes_of(p) for p in model.parameters())


def count_parameters(model: Any) -> dict[str, float]:
    """Count parameters and report weight memory in bytes, GiB and decimal GB.

    Handles bitsandbytes ``Params4bit`` tensors where two 4-bit weights are
    packed into each ``uint8`` storage element so ``total`` reflects the true
    logical parameter count (and ``storage_total`` records raw tensor elements).
    ``weight_memory_*`` sums ``numel * element_size`` over parameters and
    buffers (plus quant_state absmax/code tensors when present).
    """
    _require_torch()
    logical_total = 0
    storage_total = 0
    trainable = 0
    param_bytes = 0
    buffer_bytes = 0
    quant_state_bytes_total = 0

    for param in model.parameters():
        n = param.numel()
        storage_total += n
        is_4bit = (
            param.__class__.__name__ == "Params4bit"
            or getattr(param, "bnb_quantized", False)
        )
        logical_n = n * 2 if (is_4bit and param.element_size() == 1) else n
        logical_total += logical_n
        if param.requires_grad:
            trainable += logical_n
        param_bytes += n * param.element_size()
        quant_state_bytes_total += _quant_state_bytes_of(param)

    for buffer in getattr(model, "buffers", lambda: [])():
        if torch.is_tensor(buffer):
            buffer_bytes += buffer.numel() * buffer.element_size()

    total_bytes = param_bytes + buffer_bytes + quant_state_bytes_total
    return {
        "total": int(logical_total),
        "storage_total": int(storage_total),
        "trainable": int(trainable),
        "trainable_pct": round(100.0 * trainable / logical_total, 6) if logical_total else 0.0,
        "weight_memory_bytes": int(total_bytes),
        "weight_memory_gb": round(bytes_to_gb(total_bytes), 6),
        "weight_memory_gib": round(bytes_to_gib(total_bytes), 6),
        "quant_state_memory_bytes": int(quant_state_bytes_total),
        "quant_state_memory_gb": round(bytes_to_gb(quant_state_bytes_total), 6),
        "quant_state_memory_gib": round(bytes_to_gib(quant_state_bytes_total), 6),
    }


# ---------------------------------------------------------------------------
# JSON / JSONL helpers
# ---------------------------------------------------------------------------
def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    if hasattr(value, "item"):  # numpy / torch scalars
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Mapping):
        return dict(value)
    return str(value)


def _publish(tmp_path: str, path: Path) -> None:
    """Make a finished temporary file world-readable, then atomically rename it."""
    try:
        os.chmod(tmp_path, FILE_MODE_READABLE)  # mkstemp creates 0600 files
    except OSError as exc:  # e.g. filesystems without POSIX permissions
        LOGGER.warning("Could not chmod %s: %s", tmp_path, exc)
    os.replace(tmp_path, path)


def _unlink_quietly(tmp_path: str) -> None:
    try:
        os.unlink(tmp_path)
    except OSError:
        pass


def save_json(obj: Any, path: str | os.PathLike, indent: int = 2) -> str:
    """Atomically write ``obj`` as UTF-8 JSON (mode 0644) and return the path as str."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=indent, ensure_ascii=False, default=_json_default)
            fh.write("\n")
        _publish(tmp_name, path)
    except BaseException:
        _unlink_quietly(tmp_name)
        raise
    return str(path)


def load_json(path: str | os.PathLike) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(rows: Iterable[dict], path: str | os.PathLike) -> int:
    """Atomically write an iterable of dicts as UTF-8 JSONL; returns the row count.

    Rows are streamed to ``<path>.tmp`` which is renamed over ``path`` only
    after the last row is written, so readers never observe a partial file and
    an interrupted write never corrupts a previous complete one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=_json_default))
                fh.write("\n")
                count += 1
        _publish(tmp_name, path)
    except BaseException:
        _unlink_quietly(tmp_name)
        raise
    LOGGER.debug("Wrote %d rows to %s", count, path)
    return count


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows

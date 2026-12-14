"""KV-cache geometry and decode roofline arithmetic (pure Python, no torch).

Shared by ``bench_inference.py`` (live measurement) and ``analyze_and_plot.py``
(post-hoc recomputation from recorded primitives), so both use one definition
of the KV-cache footprint and of effective memory bandwidth.

Units
-----
* Bytes are the primitive; ``*_gib`` divides by ``1024**3``, ``*_gb`` by ``10**9``.
* Effective bandwidth is reported in decimal GB/s to match the way NVIDIA
  quotes memory bandwidth (L4: 300 GB/s).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

BYTES_PER_GIB = 1024**3
BYTES_PER_GB = 10**9

# Qwen2.5-3B geometry (also recorded in configs/experiments.json -> "model").
QWEN25_3B_NUM_LAYERS = 36
QWEN25_3B_NUM_ATTENTION_HEADS = 16
QWEN25_3B_NUM_KV_HEADS = 2
QWEN25_3B_HIDDEN_SIZE = 2048
QWEN25_3B_HEAD_DIM = QWEN25_3B_HIDDEN_SIZE // QWEN25_3B_NUM_ATTENTION_HEADS  # 128

# NVIDIA L4 nominal memory bandwidth (decimal GB/s).
L4_PEAK_BW_GBS = 300.0

# Number of bytes per element of the KV cache for each inference precision.
KV_CACHE_ELEM_BYTES = {
    "bf16": 2,
    "fp16": 2,
    "int8_t6": 2,  # FP16 activations
    "int8_t0": 2,  # FP16 activations
    "int4_nf4_dq": 2,  # BF16 activations
    "int4_nf4": 2,
    "int4_fp4": 2,
}


def kv_cache_bytes(
    batch: int,
    seq_len: int,
    *,
    num_layers: int = QWEN25_3B_NUM_LAYERS,
    num_kv_heads: int = QWEN25_3B_NUM_KV_HEADS,
    head_dim: int = QWEN25_3B_HEAD_DIM,
    elem_bytes: int = 2,
) -> int:
    """GQA-aware KV-cache size in bytes.

    ``2 (K and V) * layers * batch * seq_len * num_key_value_heads * head_dim * elem_bytes``.
    With grouped-query attention only ``num_key_value_heads`` heads are cached,
    which for Qwen2.5-3B is ``2 * 128 = 256`` values per token per layer rather
    than the full ``hidden_size = 2048``.
    """
    if elem_bytes <= 0:
        raise ValueError("elem_bytes must be positive (uint8/4-bit packed dtypes are not valid KV dtypes)")
    if batch < 0 or seq_len < 0:
        raise ValueError("batch and seq_len must be non-negative")
    return 2 * num_layers * batch * seq_len * num_kv_heads * head_dim * elem_bytes


def kv_cache_bytes_for_config(config: Any, batch: int, seq_len: int, elem_bytes: int) -> int:
    """KV-cache bytes derived from a ``PretrainedConfig``-like object."""
    if config is None:
        return 0
    num_layers = int(getattr(config, "num_hidden_layers", QWEN25_3B_NUM_LAYERS))
    num_heads = int(getattr(config, "num_attention_heads", QWEN25_3B_NUM_ATTENTION_HEADS))
    hidden = int(getattr(config, "hidden_size", QWEN25_3B_HIDDEN_SIZE))
    num_kv_heads = int(getattr(config, "num_key_value_heads", num_heads))
    head_dim = int(getattr(config, "head_dim", None) or hidden // max(num_heads, 1))
    return kv_cache_bytes(
        batch, seq_len, num_layers=num_layers, num_kv_heads=num_kv_heads,
        head_dim=head_dim, elem_bytes=elem_bytes,
    )


def geometry_from_mapping(mapping: Optional[Mapping[str, Any]]) -> dict:
    """Read (num_layers, num_kv_heads, head_dim) from a config mapping with defaults."""
    model = (mapping or {}).get("model") or {}
    num_heads = int(model.get("num_attention_heads", QWEN25_3B_NUM_ATTENTION_HEADS))
    hidden = int(model.get("hidden_size", QWEN25_3B_HIDDEN_SIZE))
    return {
        "num_layers": int(model.get("num_hidden_layers", QWEN25_3B_NUM_LAYERS)),
        "num_kv_heads": int(model.get("num_key_value_heads", QWEN25_3B_NUM_KV_HEADS)),
        "head_dim": int(model.get("head_dim") or hidden // max(num_heads, 1)),
    }


def kv_cache_elem_bytes(precision: str) -> int:
    """KV-cache element size for an inference precision mode."""
    try:
        return KV_CACHE_ELEM_BYTES[precision]
    except KeyError as exc:
        raise ValueError(
            f"unknown precision {precision!r}; expected one of {sorted(KV_CACHE_ELEM_BYTES)}"
        ) from exc


def effective_bandwidth_gbs(bytes_moved: int, tpot_ms: float) -> float:
    """Decimal GB/s implied by moving ``bytes_moved`` in ``tpot_ms``."""
    if tpot_ms <= 0:
        raise ValueError("tpot_ms must be positive")
    return bytes_moved / (tpot_ms / 1000.0) / BYTES_PER_GB


def pct_of_peak(bandwidth_gbs: float, peak_gbs: float = L4_PEAK_BW_GBS) -> float:
    return 100.0 * bandwidth_gbs / peak_gbs


def decode_bytes_moved(weight_bytes: int, kv_bytes: int, quant_state_bytes: int = 0) -> int:
    """Bytes read per decode step: weights (+ dequantization metadata) + KV cache."""
    return weight_bytes + kv_bytes + quant_state_bytes

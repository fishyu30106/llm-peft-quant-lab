"""Tests for ``src/roofline.py`` (GQA KV-cache bytes, bandwidth units) and
``src/stats.py`` (McNemar, paired confidence intervals, TOST, bootstrap)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.common import GB_PER_GIB, SUPPORTED_PRECISIONS, bytes_to_gb, bytes_to_gib, read_jsonl
from src.roofline import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    KV_CACHE_ELEM_BYTES,
    L4_PEAK_BW_GBS,
    QWEN25_3B_HEAD_DIM,
    QWEN25_3B_HIDDEN_SIZE,
    QWEN25_3B_NUM_ATTENTION_HEADS,
    QWEN25_3B_NUM_KV_HEADS,
    QWEN25_3B_NUM_LAYERS,
    decode_bytes_moved,
    effective_bandwidth_gbs,
    geometry_from_mapping,
    kv_cache_bytes,
    kv_cache_bytes_for_config,
    kv_cache_elem_bytes,
    pct_of_peak,
)
from src.stats import (
    BootstrapResampler,
    mcnemar_chi2,
    mcnemar_exact,
    norm_cdf,
    norm_ppf,
    norm_sf,
    paired_counts,
    paired_diff_ci_score,
    paired_diff_ci_wald,
    tost,
)

# Qwen2.5-3B in BF16: (K and V) x 36 layers x 2 KV heads x 128 head dim x 2 bytes.
BYTES_PER_TOKEN = 2 * 36 * 2 * 128 * 2
L4_VRAM_MIB = 22563.1


# ---------------------------------------------------------------------------
# Roofline geometry
# ---------------------------------------------------------------------------
class TestGeometry:
    def test_qwen25_3b_constants(self):
        assert (QWEN25_3B_NUM_LAYERS, QWEN25_3B_NUM_ATTENTION_HEADS, QWEN25_3B_NUM_KV_HEADS) == (36, 16, 2)
        assert QWEN25_3B_HIDDEN_SIZE == 2048
        assert QWEN25_3B_HEAD_DIM == 2048 // 16 == 128

    def test_experiment_config_records_the_same_geometry(self, repo_root):
        config = json.loads((repo_root / "configs" / "experiments.json").read_text(encoding="utf-8"))
        model = config["model"]

        assert geometry_from_mapping(config) == {"num_layers": 36, "num_kv_heads": 2, "head_dim": 128}
        assert (model["num_hidden_layers"], model["num_attention_heads"], model["num_key_value_heads"]) == (36, 16, 2)
        assert model["hidden_size"] // model["num_attention_heads"] == 128

    def test_geometry_defaults_and_overrides(self):
        defaults = {"num_layers": 36, "num_kv_heads": 2, "head_dim": 128}
        assert geometry_from_mapping(None) == defaults
        assert geometry_from_mapping({}) == defaults
        mha = {"model": {"num_hidden_layers": 2, "num_attention_heads": 8, "hidden_size": 512}}
        # a missing num_key_value_heads falls back to the Qwen2.5-3B default (2)
        assert geometry_from_mapping(mha) == {"num_layers": 2, "num_kv_heads": 2, "head_dim": 64}
        explicit = {"model": {**mha["model"], "num_key_value_heads": 8, "head_dim": 32}}
        assert geometry_from_mapping(explicit) == {"num_layers": 2, "num_kv_heads": 8, "head_dim": 32}


# ---------------------------------------------------------------------------
# KV-cache bytes
# ---------------------------------------------------------------------------
class TestKvCacheBytes:
    @pytest.mark.parametrize("batch, seq_len", [(1, 1), (1, 256), (1, 384), (4, 512), (16, 384)])
    def test_gqa_formula(self, batch, seq_len):
        expected = 2 * 36 * batch * seq_len * 2 * 128 * 2
        assert kv_cache_bytes(batch, seq_len) == expected

    def test_one_token_costs_36_kib(self):
        assert kv_cache_bytes(1, 1) == BYTES_PER_TOKEN == 36 * 1024

    def test_gqa_is_eight_times_smaller_than_multi_head_attention(self):
        mha = kv_cache_bytes(1, 1, num_kv_heads=QWEN25_3B_NUM_ATTENTION_HEADS)

        assert mha == 2 * 36 * QWEN25_3B_HIDDEN_SIZE * 2 == 8 * BYTES_PER_TOKEN
        assert mha // kv_cache_bytes(1, 1) == QWEN25_3B_NUM_ATTENTION_HEADS // QWEN25_3B_NUM_KV_HEADS == 8

    def test_scales_linearly_with_batch_and_sequence_length(self):
        assert kv_cache_bytes(16, 384) == 16 * 384 * kv_cache_bytes(1, 1)
        assert kv_cache_bytes(16, 384) == 16 * 384 * BYTES_PER_TOKEN == 226_492_416

    @pytest.mark.parametrize("elem_bytes", [1, 2, 4])
    def test_element_size_scales_the_footprint(self, elem_bytes):
        # (K, V) x layers x batch x tokens x KV heads x head dim x element size
        assert kv_cache_bytes(2, 128, elem_bytes=elem_bytes) == 2 * 36 * 2 * 128 * 2 * 128 * elem_bytes

    def test_zero_sized_cache(self):
        assert kv_cache_bytes(0, 10) == 0
        assert kv_cache_bytes(10, 0) == 0

    @pytest.mark.parametrize("batch, seq_len", [(-1, 1), (1, -1)])
    def test_negative_shapes_are_rejected(self, batch, seq_len):
        with pytest.raises(ValueError):
            kv_cache_bytes(batch, seq_len)

    @pytest.mark.parametrize("elem_bytes", [0, -2])
    def test_non_positive_element_size_is_rejected(self, elem_bytes):
        with pytest.raises(ValueError):
            kv_cache_bytes(1, 1, elem_bytes=elem_bytes)


class TestKvCacheFromConfig:
    def test_pretrained_config_matches_the_explicit_arguments(self):
        config = SimpleNamespace(
            num_hidden_layers=36, num_attention_heads=16, hidden_size=2048, num_key_value_heads=2
        )
        assert kv_cache_bytes_for_config(config, 8, 1024, 2) == kv_cache_bytes(8, 1024)

    def test_none_config_is_zero(self):
        assert kv_cache_bytes_for_config(None, 1, 1, 2) == 0

    def test_missing_kv_heads_falls_back_to_multi_head_attention(self):
        config = SimpleNamespace(num_hidden_layers=4, num_attention_heads=8, hidden_size=512)
        assert kv_cache_bytes_for_config(config, 1, 1, 2) == 2 * 4 * 1 * 1 * 8 * 64 * 2

    def test_explicit_head_dim_wins(self):
        config = SimpleNamespace(
            num_hidden_layers=2, num_attention_heads=4, hidden_size=512, num_key_value_heads=1, head_dim=16
        )
        assert kv_cache_bytes_for_config(config, 1, 1, 2) == 2 * 2 * 1 * 1 * 16 * 2


# ---------------------------------------------------------------------------
# Bandwidth and units
# ---------------------------------------------------------------------------
class TestBandwidth:
    @pytest.mark.parametrize("precision", sorted(KV_CACHE_ELEM_BYTES))
    def test_every_precision_uses_a_16_bit_kv_cache(self, precision):
        assert kv_cache_elem_bytes(precision) == 2

    def test_kv_cache_modes_are_exactly_the_supported_precisions(self):
        assert set(KV_CACHE_ELEM_BYTES) == set(SUPPORTED_PRECISIONS)

    def test_unknown_precision_is_rejected(self):
        with pytest.raises(ValueError, match="unknown precision"):
            kv_cache_elem_bytes("int3")

    @pytest.mark.parametrize(
        "bytes_moved, tpot_ms, expected_gbs",
        [(6e9, 20.0, 300.0), (3e9, 10.0, 300.0), (6e9, 40.0, 150.0), (1.5e9, 5.0, 300.0)],
    )
    def test_effective_bandwidth_is_decimal_gb_per_second(self, bytes_moved, tpot_ms, expected_gbs):
        assert effective_bandwidth_gbs(bytes_moved, tpot_ms) == pytest.approx(expected_gbs, rel=1e-12)

    @pytest.mark.parametrize("tpot_ms", [0, -1.0])
    def test_non_positive_tpot_is_rejected(self, tpot_ms):
        with pytest.raises(ValueError):
            effective_bandwidth_gbs(1e9, tpot_ms)

    def test_pct_of_peak(self):
        assert L4_PEAK_BW_GBS == 300.0
        assert pct_of_peak(150.0) == 50.0
        assert pct_of_peak(300.0) == 100.0
        assert pct_of_peak(60.0, 120.0) == 50.0

    def test_decode_bytes_moved(self):
        assert decode_bytes_moved(10, 5) == 15
        assert decode_bytes_moved(10, 5, 2) == 17


class TestDecimalVsBinaryUnits:
    @pytest.mark.parametrize(
        "nbytes",
        [0, 1024**3, 10**9, 3_085_938_688 * 2, L4_VRAM_MIB * 1024**2, 16 * 384 * BYTES_PER_TOKEN],
    )
    def test_the_same_byte_count_converts_consistently(self, nbytes):
        assert bytes_to_gib(nbytes) == pytest.approx(nbytes / BYTES_PER_GIB, rel=1e-12)
        assert bytes_to_gb(nbytes) == pytest.approx(nbytes / BYTES_PER_GB, rel=1e-12)
        assert bytes_to_gb(nbytes) == pytest.approx(bytes_to_gib(nbytes) * GB_PER_GIB, rel=1e-12)
        assert BYTES_PER_GIB == 1024**3 and BYTES_PER_GB == 10**9

    @pytest.mark.parametrize(
        "bytes_moved, tpot_ms",
        [(6e9, 20.0), (6_171_877_376, 41.6), (16 * 384 * BYTES_PER_TOKEN + 1_872_000_000, 61.63)],
    )
    def test_bandwidth_in_gib_per_s_is_gb_per_s_divided_by_gb_per_gib(self, bytes_moved, tpot_ms):
        seconds = tpot_ms / 1000.0
        gb_per_s = effective_bandwidth_gbs(bytes_moved, tpot_ms)
        gib_per_s = bytes_moved / seconds / BYTES_PER_GIB

        assert gb_per_s == pytest.approx(bytes_moved / seconds / BYTES_PER_GB, rel=1e-12)
        assert gib_per_s == pytest.approx(gb_per_s / GB_PER_GIB, rel=1e-12)
        assert gib_per_s * GB_PER_GIB == pytest.approx(gb_per_s, rel=1e-12)  # and back again

    def test_l4_peak_bandwidth_and_memory_in_both_units(self):
        assert 300.0 / GB_PER_GIB == pytest.approx(300.0 * 10**9 / 2**30, rel=1e-12)  # 279.40 GiB/s
        vram_bytes = L4_VRAM_MIB * 1024**2
        assert bytes_to_gib(vram_bytes) == pytest.approx(L4_VRAM_MIB / 1024, rel=1e-12)  # 22.03 GiB
        assert bytes_to_gb(vram_bytes) == pytest.approx(L4_VRAM_MIB * 2**20 / 10**9, rel=1e-12)  # 23.66 GB
        assert bytes_to_gb(vram_bytes) > bytes_to_gib(vram_bytes)  # GB are the smaller unit


# ---------------------------------------------------------------------------
# Normal helpers and paired table
# ---------------------------------------------------------------------------
class TestNormalHelpers:
    @pytest.mark.parametrize("z", [-3.5, -1.25, 0.0, 0.9876, 4.2])
    def test_tail_and_cdf_are_symmetric(self, z):
        assert norm_sf(z) == pytest.approx(norm_cdf(-z), abs=1e-15)
        assert norm_cdf(z) + norm_sf(z) == pytest.approx(1.0, abs=1e-15)

    def test_standard_values(self):
        assert norm_cdf(0.0) == 0.5
        assert norm_sf(0.0) == 0.5

    @pytest.mark.parametrize(
        "p, z", [(0.5, 0.0), (0.975, 1.959963984540054), (0.025, -1.959963984540054), (0.995, 2.5758293035489004)]
    )
    def test_known_quantiles(self, p, z):
        assert norm_ppf(p) == pytest.approx(z, abs=1e-9)
        assert norm_cdf(z) == pytest.approx(p, abs=1e-9)

    @pytest.mark.parametrize("z", [-3.5, -1.2345, 0.0, 0.9876, 4.2])
    def test_ppf_inverts_cdf(self, z):
        assert norm_ppf(norm_cdf(z)) == pytest.approx(z, abs=1e-12)

    @pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.1])
    def test_ppf_rejects_values_outside_the_open_unit_interval(self, p):
        with pytest.raises(ValueError):
            norm_ppf(p)


class TestPairedCounts:
    def test_table_from_aligned_vectors_with_missing_pairs(self):
        a_correct = [True, True, True, False, False, None, True]
        b_correct = [True, False, True, True, False, True, None]

        table = paired_counts(a_correct, b_correct)

        assert table == {"both_correct": 2, "a_only_correct": 1, "b_only_correct": 1, "both_wrong": 1}

    def test_counts_sum_to_the_number_of_complete_pairs(self):
        rng = np.random.default_rng(0)
        a_correct = [bool(x) for x in rng.integers(0, 2, 200)]
        b_correct = [bool(x) for x in rng.integers(0, 2, 200)]
        a_correct[3] = a_correct[17] = None  # two pairs are incomplete and must be skipped

        table = paired_counts(a_correct, b_correct)

        complete = [(x, y) for x, y in zip(a_correct, b_correct) if x is not None and y is not None]
        assert sum(table.values()) == len(complete) == 198
        assert table["both_correct"] == sum(1 for x, y in complete if x and y)
        assert table["a_only_correct"] == sum(1 for x, y in complete if x and not y)
        assert table["b_only_correct"] == sum(1 for x, y in complete if y and not x)
        assert table["both_wrong"] == sum(1 for x, y in complete if not x and not y)

    def test_length_mismatch_is_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            paired_counts([True], [True, False])


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------
class TestMcNemarExact:
    @pytest.mark.parametrize(
        "b_only, a_only, expected",
        [
            (0, 0, None),  # no discordant pairs: the test is undefined
            (1, 0, 1.0),  # a single discordant pair: 2 * 1/2
            (10, 0, 2 / 2**10),  # all ten discordant pairs on one side
            (9, 1, 2 * 11 / 2**10),
            (8, 2, 2 * 56 / 2**10),  # 2 * (C(10,0) + C(10,1) + C(10,2)) / 2^10 = 0.109375
            (7, 3, 2 * 176 / 2**10),
            (6, 4, 2 * 386 / 2**10),
            (5, 5, 1.0),  # perfectly balanced
            (13, 3, 2 * 697 / 2**16),
        ],
    )
    def test_known_values(self, b_only, a_only, expected):
        p = mcnemar_exact(b_only, a_only)

        if expected is None:
            assert p is None
        else:
            assert p == pytest.approx(expected, rel=1e-12)

    def test_is_symmetric(self):
        assert mcnemar_exact(3, 8) == mcnemar_exact(8, 3)

    def test_is_bounded_by_zero_and_one(self):
        for b_only in range(1, 8):  # (0, 0) is undefined and returns None
            for a_only in range(8):
                assert 0.0 < mcnemar_exact(b_only, a_only) <= 1.0


def test_mcnemar_exact_matches_scipy_exact_binomial_test():
    binomtest = pytest.importorskip("scipy.stats", reason="SciPy is the independent oracle").binomtest

    for b_only in range(13):
        for a_only in range(13):
            n = b_only + a_only
            actual = mcnemar_exact(b_only, a_only)
            if n == 0:
                assert actual is None
                continue
            expected = binomtest(min(b_only, a_only), n, 0.5).pvalue
            assert actual == pytest.approx(expected, rel=1e-10), (b_only, a_only)


def test_mcnemar_chi2_matches_the_closed_form_survival_function():
    pytest.importorskip("scipy.stats", reason="SciPy is the independent oracle")

    for b_only, a_only in [(8, 2), (13, 3), (1, 0), (5, 0), (1, 1), (47, 35)]:
        n = b_only + a_only
        statistic = (abs(b_only - a_only) - 1.0) ** 2 / n
        # survival function of chi-square with one degree of freedom
        assert mcnemar_chi2(b_only, a_only) == pytest.approx(math.erfc(math.sqrt(statistic / 2.0)), rel=1e-12)
    assert mcnemar_chi2(0, 0) is None


def _correctness(eval_gsm8k_dir, exp_name):
    return [bool(row["correct"]) for row in read_jsonl(eval_gsm8k_dir / f"{exp_name}_preds.jsonl")]


def test_mcnemar_exact_on_recorded_predictions(eval_gsm8k_dir):
    binomtest = pytest.importorskip("scipy.stats", reason="SciPy is the independent oracle").binomtest
    reference = _correctness(eval_gsm8k_dir, "lora_r16_bf16_merged")
    few_shot = _correctness(eval_gsm8k_dir, "base_bf16_4shot")

    table = paired_counts(reference, few_shot)
    discordant = table["b_only_correct"] + table["a_only_correct"]
    p = mcnemar_exact(table["b_only_correct"], table["a_only_correct"])

    assert sum(reference) == 920 and sum(few_shot) == 1042
    assert table["both_correct"] + table["a_only_correct"] == 920
    assert table["both_correct"] + table["b_only_correct"] == 1042
    assert sum(table.values()) == 1319
    assert p == pytest.approx(binomtest(min(table["b_only_correct"], table["a_only_correct"]), discordant, 0.5).pvalue, rel=1e-10)
    assert f"{p:.2e}" == "1.04e-13"


# ---------------------------------------------------------------------------
# Paired difference CIs and TOST
# ---------------------------------------------------------------------------
class TestPairedDiffCi:
    def test_wald_matches_the_hand_computation(self):
        a, b, c, d = 100, 8, 2, 30
        n = a + b + c + d
        delta = (c - b) / n
        se = math.sqrt((b + c - (b - c) ** 2 / n) / n**2)
        z = 1.959963984540054

        out = paired_diff_ci_wald(a, b, c, d)

        assert out["delta"] == pytest.approx(delta)
        assert out["se"] == pytest.approx(se)
        assert out["lower"] == pytest.approx(delta - z * se)
        assert out["upper"] == pytest.approx(delta + z * se)
        assert out["alpha"] == 0.05

    @pytest.mark.parametrize("table", [(100, 8, 2, 30), (200, 15, 9, 60), (50, 3, 3, 20), (1000, 61, 43, 212)])
    def test_score_interval_brackets_the_estimate_and_nests(self, table):
        wide = paired_diff_ci_score(*table, alpha=0.05)
        narrow = paired_diff_ci_score(*table, alpha=0.10)

        assert wide["lower"] < wide["delta"] < wide["upper"]
        assert wide["lower"] <= narrow["lower"] < narrow["delta"] < narrow["upper"] <= wide["upper"]
        assert wide["delta"] == paired_diff_ci_wald(*table)["delta"]

    def test_empty_table_is_rejected(self):
        with pytest.raises(ValueError, match="empty"):
            paired_diff_ci_wald(0, 0, 0, 0)


class TestTost:
    @pytest.mark.parametrize("table, margin", [((100, 8, 2, 30), 0.05), ((100, 8, 2, 30), 0.10), ((200, 15, 9, 60), 0.02)])
    def test_wald_matches_the_closed_form(self, table, margin):
        a, b, c, d = table
        n = a + b + c + d
        delta = (c - b) / n
        se = math.sqrt((b + c - (b - c) ** 2 / n) / n**2)

        out = tost(a, b, c, d, margin, method="wald")

        assert out["delta"] == pytest.approx(delta)
        assert out["margin"] == margin
        assert out["method"] == "wald"
        assert out["p_lower"] == pytest.approx(0.5 * math.erfc((delta + margin) / se / math.sqrt(2)), rel=1e-12)
        assert out["p_upper"] == pytest.approx(0.5 * math.erfc(-(delta - margin) / se / math.sqrt(2)), rel=1e-12)
        assert out["p_tost"] == max(out["p_lower"], out["p_upper"])
        assert out["equivalent"] is (out["p_tost"] < out["alpha"])

    @pytest.mark.parametrize("method", ["score", "wald"])
    @pytest.mark.parametrize("table", [(100, 8, 2, 30), (200, 15, 9, 60), (50, 3, 3, 20)])
    @pytest.mark.parametrize("margin", [0.01, 0.2])
    def test_equivalence_iff_the_two_alpha_ci_lies_inside_the_margin(self, method, table, margin):
        a, b, c, d = table
        ci_function = paired_diff_ci_wald if method == "wald" else paired_diff_ci_score

        ci = ci_function(a, b, c, d, alpha=2 * 0.05)
        inside = -margin < ci["lower"] and ci["upper"] < margin

        assert tost(a, b, c, d, margin, method=method)["equivalent"] is inside

    @pytest.mark.parametrize("method", ["score", "wald"])
    def test_wide_margin_is_equivalent_and_a_hairline_margin_is_not(self, method):
        wide = tost(100, 8, 2, 30, margin=0.5, method=method)
        tight = tost(100, 8, 2, 30, margin=1e-4, method=method)

        assert wide["equivalent"] is True
        assert wide["p_tost"] < 1e-6
        assert tight["equivalent"] is False
        assert tight["p_tost"] > 0.5

    @pytest.mark.parametrize(
        "call",
        [
            lambda: tost(100, 8, 2, 30, margin=0.0),
            lambda: tost(100, 8, 2, 30, margin=-0.1),
            lambda: tost(100, 8, 2, 30, margin=0.1, method="bootstrap"),
        ],
    )
    def test_invalid_arguments_are_rejected(self, call):
        with pytest.raises(ValueError):
            call()


class TestTostBounds:
    """The two one-sided p-values stay inside [0, 1] and bound the decision."""

    @pytest.mark.parametrize("method", ["score", "wald"])
    def test_pvalues_are_bounded_and_the_larger_one_decides(self, method):
        for table in [(100, 8, 2, 30), (200, 15, 9, 60), (50, 3, 3, 20), (1000, 61, 43, 212)]:
            for margin in (0.01, 0.05, 0.2):
                out = tost(*table, margin, method=method)

                assert 0.0 <= out["p_lower"] <= 1.0
                assert 0.0 <= out["p_upper"] <= 1.0
                assert out["p_tost"] == max(out["p_lower"], out["p_upper"])
                assert out["equivalent"] is (out["p_tost"] < 0.05)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
class TestBootstrap:
    def test_indices_are_deterministic_for_a_seed(self):
        first = BootstrapResampler(40, n_resamples=250, seed=42)
        second = BootstrapResampler(40, n_resamples=250, seed=42)

        assert np.array_equal(first.indices, second.indices)
        assert first.indices.dtype == np.int32
        assert first.indices.shape == (250, 40)
        assert 0 <= first.indices.min() and first.indices.max() < 40
        assert not np.array_equal(first.indices, BootstrapResampler(40, 250, seed=43).indices)

    def test_indices_come_from_the_documented_generator(self):
        expected = np.random.default_rng(42).integers(0, 40, size=(250, 40), dtype=np.int32)
        assert np.array_equal(BootstrapResampler(40, 250, 42).indices, expected)

    def test_ci_is_identical_for_resamplers_sharing_a_seed(self):
        values = np.random.default_rng(0).normal(size=64)

        first = BootstrapResampler(64, 500, 7).mean_ci(values)
        second = BootstrapResampler(64, 500, 7).mean_ci(values)

        assert first == second
        assert first != BootstrapResampler(64, 500, 8).mean_ci(values)

    def test_mean_ci_equals_a_direct_numpy_percentile(self):
        values = np.random.default_rng(1).normal(10, 2, size=64)
        boot = BootstrapResampler(64, 1000, 3)

        resampled_means = values[boot.indices].mean(axis=1)
        lower, upper = np.percentile(resampled_means, [2.5, 97.5])
        ci = boot.mean_ci(values)

        assert ci["mean"] == pytest.approx(values.mean())
        assert (ci["lower"], ci["upper"]) == pytest.approx((lower, upper), rel=1e-12)
        assert ci["lower"] < ci["mean"] < ci["upper"]
        assert ci["alpha"] == 0.05

    def test_chunking_does_not_change_the_result(self):
        values = np.random.default_rng(2).integers(0, 2, 1500).astype(np.float64)
        boot = BootstrapResampler(1500, 3000, 5)  # 2_000_000 // 1500 = 1333 rows per block: 3 blocks

        expected = tuple(np.percentile(values[boot.indices].mean(axis=1), [2.5, 97.5]))
        ci = boot.mean_ci(values)

        assert (ci["lower"], ci["upper"]) == pytest.approx(expected, rel=1e-12)

    def test_constant_vectors_give_degenerate_intervals(self):
        boot = BootstrapResampler(10, 200, 0)

        assert boot.mean_ci([1.0] * 10) == {"mean": 1.0, "lower": 1.0, "upper": 1.0, "alpha": 0.05}
        assert boot.mean_ci([0.0] * 10)["upper"] == 0.0

    def test_delta_ci_is_the_paired_difference(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 2, 32).astype(np.float64)
        b = rng.integers(0, 2, 32).astype(np.float64)
        boot = BootstrapResampler(32, 500, 9)

        delta = boot.delta_ci(a, b)

        assert delta == pytest.approx(boot.mean_ci(b - a))
        assert delta["mean"] == pytest.approx((b - a).mean())

    @pytest.mark.parametrize("args", [(0, 10, 1), (10, 0, 1)])
    def test_invalid_sizes_are_rejected(self, args):
        with pytest.raises(ValueError):
            BootstrapResampler(*args)

    def test_wrong_lengths_are_rejected(self):
        boot = BootstrapResampler(8, 50, 1)
        with pytest.raises(ValueError):
            boot.mean_ci([0.0] * 7)
        with pytest.raises(ValueError):
            boot.delta_ci([0.0] * 8, [1.0] * 7)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_percentile_ci_rejects_invalid_alpha(self, alpha):
        with pytest.raises(ValueError):
            BootstrapResampler.percentile_ci(np.linspace(0, 1, 101), alpha=alpha)


def test_bootstrap_interval_on_recorded_predictions(eval_gsm8k_dir):
    rows = read_jsonl(eval_gsm8k_dir / "lora_r16_bf16_merged_preds.jsonl")
    correct = np.array([1.0 if row["correct"] else 0.0 for row in rows])

    first = BootstrapResampler(len(rows), 2000, 42).mean_ci(correct)
    second = BootstrapResampler(len(rows), 2000, 42).mean_ci(correct)

    assert first == second
    assert first["mean"] == pytest.approx(920 / 1319)
    assert first["lower"] < first["mean"] < first["upper"]
    assert 0.04 < first["upper"] - first["lower"] < 0.07


# ---------------------------------------------------------------------------
# Experiment config against recorded benchmark runs
# ---------------------------------------------------------------------------
def test_experiment_config_benchmark_matches_recorded_runs(repo_root):
    config = json.loads((repo_root / "configs" / "experiments.json").read_text(encoding="utf-8"))
    benchmark = config["benchmark"]

    for exp_name in benchmark["model_configs"]:
        recorded = json.loads((repo_root / "results" / "bench" / f"{exp_name}_bench.json").read_text(encoding="utf-8"))
        assert recorded["config"] == {
            "prefill_lens": benchmark["prefill_lens"],
            "decode_batches": benchmark["decode_batch_sizes"],
            "decode_prompt_len": benchmark["decode_prompt_len"],
            "decode_new_tokens": benchmark["gen_tokens"],
            "warmup": benchmark["warmup_iters"],
            "iters": benchmark["timed_iters"],
        }
        assert recorded["precision"] != ""
    assert benchmark["grid_cells_per_config"] == len(benchmark["prefill_lens"]) + len(benchmark["decode_batch_sizes"]) == 7

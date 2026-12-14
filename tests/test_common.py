"""Tests for ``src/common.py``: atomic JSON/JSONL writers, byte-unit helpers
and seed determinism. Everything here runs on CPU."""

from __future__ import annotations

import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import common
from src.common import (
    BYTES_PER_GB,
    BYTES_PER_GIB,
    CORE_PACKAGES,
    DTYPE_PRECISIONS,
    FILE_MODE_READABLE,
    GB_PER_GIB,
    OPTIONAL_PACKAGES,
    QUANTIZED_PRECISIONS,
    SUPPORTED_PRECISIONS,
    bytes_to_gb,
    bytes_to_gib,
    collect_env_info,
    count_parameters,
    gb_to_gib,
    get_vram_stats,
    gib_to_gb,
    is_quantized_model,
    load_json,
    read_jsonl,
    reset_vram_stats,
    save_json,
    set_seed,
    write_jsonl,
)

NO_CUDA = pytest.mark.skipif(
    getattr(common, "torch", None) is not None and common.torch.cuda.is_available(),
    reason="expects a machine without CUDA",
)


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _entries(directory: Path) -> list:
    return sorted(entry.name for entry in directory.iterdir())


# ---------------------------------------------------------------------------
# save_json
# ---------------------------------------------------------------------------
class TestSaveJson:
    def test_writes_utf8_json_with_trailing_newline(self, tmp_path):
        path = tmp_path / "nested" / "out.json"
        payload = {"exact_match_acc": 0.697498, "label": "café"}

        returned = save_json(payload, path)

        raw = path.read_bytes()
        assert returned == str(path)
        assert raw.endswith(b"\n")
        assert load_json(path) == payload
        assert "café" in raw.decode("utf-8")  # ensure_ascii=False keeps it readable

    def test_file_mode_is_0644_even_under_restrictive_umask(self, tmp_path):
        path = tmp_path / "out.json"
        previous = os.umask(0o077)
        try:
            save_json({"a": 1}, path)
        finally:
            os.umask(previous)

        assert FILE_MODE_READABLE == 0o644
        assert _mode(path) == 0o644

    def test_overwrite_replaces_content_and_permissions(self, tmp_path):
        path = tmp_path / "out.json"
        save_json({"old": True}, path)
        path.chmod(0o600)

        save_json({"new": True}, path)

        assert load_json(path) == {"new": True}
        assert _mode(path) == 0o644

    @pytest.mark.parametrize("indent", [2, 4, None])
    def test_indent_is_configurable(self, tmp_path, indent):
        path = tmp_path / "out.json"

        save_json({"a": {"b": 1}}, path, indent=indent)

        lines = path.read_text(encoding="utf-8").splitlines()
        assert load_json(path) == {"a": {"b": 1}}
        if indent is None:
            assert lines == ['{"a": {"b": 1}}']
        else:
            assert lines[1] == " " * indent + '"a": {'
            assert lines[2] == " " * (2 * indent) + '"b": 1'

    def test_serializes_path_containers_and_numpy_scalars(self, tmp_path):
        path = tmp_path / "out.json"
        payload = {"p": Path("a") / "b", "t": (1, 2), "s": {"x", "y"}, "n": np.float32(1.5), "i": np.int64(7)}

        save_json(payload, path)

        loaded = load_json(path)
        assert loaded["p"] == str(Path("a") / "b")
        assert loaded["t"] == [1, 2]
        assert set(loaded["s"]) == {"x", "y"}
        assert loaded["n"] == 1.5
        assert loaded["i"] == 7

    def test_failed_write_keeps_previous_file_and_leaves_no_temp_files(self, tmp_path):
        path = tmp_path / "out.json"
        save_json({"ok": 1}, path)
        before = path.read_bytes()

        with pytest.raises(TypeError):  # dict keys must be str/int/float/bool/None
            save_json({(1, 2): "not a valid key"}, path)

        assert path.read_bytes() == before
        assert _entries(tmp_path) == ["out.json"]


# ---------------------------------------------------------------------------
# write_jsonl / read_jsonl
# ---------------------------------------------------------------------------
class TestJsonl:
    ROWS = [
        {"idx": 0, "question": "héllo", "correct": True},
        {"idx": 1, "question": "x" * 80, "correct": False, "note": "引用"},
    ]

    def test_roundtrip(self, tmp_path):
        path = tmp_path / "rows.jsonl"

        assert write_jsonl(self.ROWS, path) == 2
        assert read_jsonl(path) == self.ROWS

    def test_one_json_object_per_line(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        write_jsonl(self.ROWS, path)

        lines = path.read_text(encoding="utf-8").splitlines()

        assert len(lines) == 2
        assert [json.loads(line) for line in lines] == self.ROWS

    def test_empty_iterable_writes_an_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"

        assert write_jsonl([], path) == 0
        assert path.exists() and path.stat().st_size == 0
        assert read_jsonl(path) == []

    def test_accepts_a_one_shot_generator_and_returns_the_count(self, tmp_path):
        path = tmp_path / "rows.jsonl"

        assert write_jsonl(({"i": i} for i in range(5)), path) == 5
        assert [row["i"] for row in read_jsonl(path)] == [0, 1, 2, 3, 4]

    def test_serializes_paths_and_tuples(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        write_jsonl([{"p": Path("a"), "t": (1, 2)}], path)
        assert read_jsonl(path) == [{"p": "a", "t": [1, 2]}]

    def test_read_skips_blank_lines(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        path.write_text('\n{"a": 1}\n\n{"a": 2}\n\n', encoding="utf-8")
        assert read_jsonl(path) == [{"a": 1}, {"a": 2}]

    def test_invalid_json_reports_the_line_number(self, tmp_path):
        path = tmp_path / "bad.jsonl"
        path.write_text('{"a": 1}\nnot json\n', encoding="utf-8")

        with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
            read_jsonl(path)

    def test_file_mode_is_0644_under_restrictive_umask(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        previous = os.umask(0o077)
        try:
            write_jsonl(self.ROWS, path)
        finally:
            os.umask(previous)

        assert _mode(path) == 0o644

    def test_interrupted_write_keeps_previous_file_and_cleans_up(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        write_jsonl([{"i": 0}], path)
        before = path.read_bytes()

        def exploding_rows():
            yield {"i": 1}
            raise RuntimeError("interrupted")

        with pytest.raises(RuntimeError):
            write_jsonl(exploding_rows(), path)

        assert path.read_bytes() == before
        assert _entries(tmp_path) == ["rows.jsonl"]

    def test_accepts_string_paths(self, tmp_path):
        path = tmp_path / "rows.jsonl"
        write_jsonl([{"i": 0}], str(path))
        assert read_jsonl(str(path)) == [{"i": 0}]
        assert load_json(save_json({"a": 1}, str(tmp_path / "x.json"))) == {"a": 1}


# ---------------------------------------------------------------------------
# Unit helpers
# ---------------------------------------------------------------------------
class TestUnits:
    def test_constants(self):
        assert BYTES_PER_GIB == 1024**3
        assert BYTES_PER_GB == 10**9
        assert GB_PER_GIB == BYTES_PER_GIB / BYTES_PER_GB == 1.073741824

    @pytest.mark.parametrize(
        "nbytes, gib, gb",
        [
            (0, 0.0, 0.0),
            (1024**3, 1.0, 1.073741824),
            (10**9, 10**9 / 1024**3, 1.0),
            (24 * 1024**3, 24.0, 24 * 1.073741824),
        ],
    )
    def test_bytes_to_gib_and_gb(self, nbytes, gib, gb):
        assert bytes_to_gib(nbytes) == pytest.approx(gib, rel=1e-12)
        assert bytes_to_gb(nbytes) == pytest.approx(gb, rel=1e-12)

    def test_qwen25_3b_bf16_weights_in_both_units(self):
        weight_bytes = 3_085_938_688 * 2  # parameters x 2-byte BF16

        assert bytes_to_gb(weight_bytes) == pytest.approx(6.171877376, abs=1e-9)
        assert bytes_to_gib(weight_bytes) == pytest.approx(5.748008728027344, abs=1e-9)
        assert bytes_to_gb(weight_bytes) > bytes_to_gib(weight_bytes)  # decimal GB are smaller units

    @pytest.mark.parametrize("gib", [0.0, 0.5, 1.0, 2.0343, 5.748, 22.0343])
    def test_gib_gb_conversions_are_inverse(self, gib):
        assert gib_to_gb(gib) == pytest.approx(gib * 1.073741824, rel=1e-12)
        assert gb_to_gib(gib_to_gb(gib)) == pytest.approx(gib, rel=1e-12)
        assert bytes_to_gb(gib * 1024**3) == pytest.approx(gib_to_gb(gib), rel=1e-12)

    def test_recorded_l4_memory_in_both_units(self):
        vram_mib = 22563.1  # torch total_memory of the recorded L4
        vram_bytes = vram_mib * 1024**2

        assert round(bytes_to_gib(vram_bytes) * 1024, 1) == vram_mib
        assert bytes_to_gib(vram_bytes) == pytest.approx(vram_mib / 1024, rel=1e-12)
        assert bytes_to_gb(vram_bytes) == pytest.approx(23.6591251456, abs=1e-9)

    @NO_CUDA
    def test_vram_stats_are_zero_without_cuda(self):
        stats = get_vram_stats()

        keys = ("allocated", "reserved", "max_allocated", "max_reserved")
        assert set(stats) == {f"{key}_{unit}" for key in keys for unit in ("gib", "gb")}
        assert set(stats.values()) == {0.0}
        reset_vram_stats()  # no-op without CUDA


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
class TestSetSeed:
    @staticmethod
    def _draw():
        return {"python": [random.random() for _ in range(3)], "numpy": np.random.rand(4).tolist()}

    def test_same_seed_reproduces_the_same_stream(self):
        set_seed(123)
        first = self._draw()
        set_seed(123)
        assert self._draw() == first

    def test_different_seeds_give_different_streams(self):
        set_seed(1)
        first = self._draw()
        set_seed(2)
        assert self._draw() != first

    def test_exports_pythonhashseed(self):
        set_seed(42)
        assert os.environ["PYTHONHASHSEED"] == "42"

    def test_same_seed_gives_the_same_stream_in_a_fresh_process(self, repo_root):
        code = (
            "import json, random, numpy as np; from src.common import set_seed; "
            "set_seed(2024); print(json.dumps([random.random(), np.random.rand(4).tolist()]))"
        )
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=repo_root, env=env, capture_output=True, text=True, check=True
        )

        set_seed(2024)
        expected = [random.random(), np.random.rand(4).tolist()]
        assert json.loads(proc.stdout.strip().splitlines()[-1]) == expected


def test_torch_generator_is_seeded_and_flags_are_deterministic():
    torch = pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")

    set_seed(7)
    first = torch.rand(5)
    set_seed(7)
    assert torch.equal(torch.rand(5), first)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


# ---------------------------------------------------------------------------
# Environment introspection and model helpers
# ---------------------------------------------------------------------------
class TestEnvInfo:
    def test_collect_env_info_records_the_core_packages(self):
        info = collect_env_info()

        for key in (
            "timestamp_utc", "os_platform", "kernel", "machine", "git_sha",
            "gpu_name", "vram_mib", "compute_capability", "driver_version",
            "bf16_supported", "device_count", "cuda_available", "python", "torch", "cuda",
            *CORE_PACKAGES,
        ):
            assert key in info
        assert set(OPTIONAL_PACKAGES).isdisjoint(info)
        assert "trl" in collect_env_info(include_optional=True)
        assert "safetensors" in collect_env_info(extra_packages=("safetensors",))

    @NO_CUDA
    def test_without_cuda_the_gpu_fields_are_empty(self):
        info = collect_env_info()

        assert info["cuda_available"] is False
        assert info["gpu_name"] is None and info["vram_mib"] is None
        assert info["device_count"] == 0 and info["driver_version"] is None


def test_precision_modes_are_partitioned():
    assert SUPPORTED_PRECISIONS == DTYPE_PRECISIONS + QUANTIZED_PRECISIONS
    assert set(DTYPE_PRECISIONS).isdisjoint(QUANTIZED_PRECISIONS)


@pytest.mark.parametrize(
    "model, expected",
    [
        (None, False),
        (SimpleNamespace(), False),
        (SimpleNamespace(is_loaded_in_4bit=True), True),
        (SimpleNamespace(is_loaded_in_8bit=True), True),
        (SimpleNamespace(is_quantized=True), True),
        (SimpleNamespace(config=SimpleNamespace(quantization_config={"bits": 4})), True),
    ],
)
def test_is_quantized_model(model, expected):
    assert is_quantized_model(model) is expected


class TestBuildQuantizationConfig:
    torch = pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")
    pytest.importorskip("transformers", reason="transformers is optional for the CPU tests")

    @pytest.mark.parametrize(
        "mode, expected",
        [
            ("int8_t6", {"load_in_8bit": True, "llm_int8_threshold": 6.0}),
            ("int8_t0", {"load_in_8bit": True, "llm_int8_threshold": 0.0}),
            ("int4_nf4_dq", {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True}),
            ("int4_nf4", {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": False}),
            ("int4_fp4", {"load_in_4bit": True, "bnb_4bit_quant_type": "fp4", "bnb_4bit_use_double_quant": False}),
        ],
    )
    def test_quantized_modes(self, mode, expected):
        config = common.build_quantization_config(mode)

        for key, value in expected.items():
            assert getattr(config, key) == value
        if mode.startswith("int4"):
            assert config.bnb_4bit_compute_dtype == self.torch.bfloat16

    @pytest.mark.parametrize("mode", [*DTYPE_PRECISIONS, "int4", "", None])
    def test_rejects_non_quantized_modes(self, mode):
        with pytest.raises(ValueError):
            common.build_quantization_config(mode)


def test_unknown_precision_is_rejected_before_any_model_is_loaded():
    pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")

    with pytest.raises(ValueError, match="precision_mode"):
        common.load_model_and_tokenizer("unused-id", precision_mode="int4")


def test_count_parameters_includes_buffers_and_reports_bytes():
    torch = pytest.importorskip("torch", reason="PyTorch is optional for the CPU tests")

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))

    out = count_parameters(model)

    param_bytes = (16 + 4 + 4 + 4) * 4  # 28 float32 parameters
    buffer_bytes = 4 * 4 + 4 * 4 + 8  # running_mean, running_var, num_batches_tracked
    assert out["total"] == 28
    assert out["trainable"] == 28
    assert out["trainable_pct"] == 100.0
    assert out["weight_memory_bytes"] == param_bytes + buffer_bytes
    assert out["weight_memory_gb"] == round((param_bytes + buffer_bytes) / 1e9, 6)
    assert out["quant_state_memory_bytes"] == 0

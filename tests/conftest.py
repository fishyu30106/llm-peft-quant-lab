"""Shared fixtures: repository paths used by the artifact-backed tests."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def results_dir(repo_root: Path) -> Path:
    return repo_root / "results"


@pytest.fixture(scope="session")
def eval_gsm8k_dir(results_dir: Path) -> Path:
    return results_dir / "eval_gsm8k"

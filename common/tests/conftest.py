"""Shared pytest set-up: make baseline/src importable and expose fixture paths."""

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
BASELINE_DIR = TESTS_DIR.parent
REPO_ROOT = BASELINE_DIR.parent
SRC_DIR = BASELINE_DIR / "src"
CONFIGS_DIR = BASELINE_DIR / "configs"
FIXTURE_DATA = TESTS_DIR / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = TESTS_DIR / "data" / "tiny_split.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def tiny_data() -> Path:
    return FIXTURE_DATA


@pytest.fixture
def tiny_split() -> Path:
    return FIXTURE_SPLIT

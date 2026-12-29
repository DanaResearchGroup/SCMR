"""Pytest set-up for the baseline tests: make common/src importable and expose fixture paths.

The names of ``common/tests/conftest.py`` are repeated here with the same values: when several
test directories are collected in one pytest call, ``from conftest import ...`` in a test can
resolve to either file.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_DIR = REPO_ROOT / "common"
SRC_DIR = COMMON_DIR / "src"
FIXTURE_DATA = COMMON_DIR / "tests" / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = COMMON_DIR / "tests" / "data" / "tiny_split.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def tiny_data() -> Path:
    return FIXTURE_DATA


@pytest.fixture
def tiny_split() -> Path:
    return FIXTURE_SPLIT

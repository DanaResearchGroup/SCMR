"""Make common/src and representations/src importable for the tests in this directory.

The fixture paths of ``common/tests/conftest.py`` and ``baseline/tests/conftest.py`` are repeated
here under the same names: when several test directories are collected in one pytest call,
``from conftest import ...`` in a test of another directory can resolve to this file, and must
find the same values.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DATA = REPO_ROOT / "common" / "tests" / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = REPO_ROOT / "common" / "tests" / "data" / "tiny_split.json"

for _p in (REPO_ROOT / "common" / "src", REPO_ROOT / "representations" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

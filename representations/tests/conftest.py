"""Make baseline/src and representations/src importable for the tests in this directory.

The fixture paths of ``baseline/tests/conftest.py`` are repeated here under the same names:
when both test directories are collected in one pytest call, ``from conftest import ...`` in a
baseline test can resolve to this file, and must find the same values.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DATA = REPO_ROOT / "baseline" / "tests" / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = REPO_ROOT / "baseline" / "tests" / "data" / "tiny_split.json"

for _p in (REPO_ROOT / "baseline" / "src", REPO_ROOT / "representations" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

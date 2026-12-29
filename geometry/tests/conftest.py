"""Make geometry/src and common/src importable for the tests in this directory.

The fixture paths of ``common/tests/conftest.py`` are repeated under the same names, because with
several test directories in one pytest call ``from conftest import ...`` can resolve to this file.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DATA = REPO_ROOT / "common" / "tests" / "data" / "tiny_reactions.csv"
FIXTURE_SPLIT = REPO_ROOT / "common" / "tests" / "data" / "tiny_split.json"

for _p in (REPO_ROOT / "common" / "src", REPO_ROOT / "geometry" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

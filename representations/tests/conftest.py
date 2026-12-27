"""Make baseline/src and representations/src importable for the tests in this directory."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT / "baseline" / "src", REPO_ROOT / "representations" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

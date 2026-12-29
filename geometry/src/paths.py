"""Locations of the shared code and data; the only place in geometry/ that names them.

Importing this module makes the shared modules (common, evaluate, train) importable.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_SRC = REPO_ROOT / "baseline" / "src"
REACTIONS = REPO_ROOT / "baseline" / "data" / "processed" / "reactions.csv"

GEOMETRY_DIR = REPO_ROOT / "geometry"
ARCHIVE = GEOMETRY_DIR / "data" / "raw" / "wb97xd3.tar.gz"
GEOMETRIES = GEOMETRY_DIR / "data" / "processed" / "geometries.npz"
REPORT = GEOMETRY_DIR / "results" / "geometry_report.json"
RUNS = GEOMETRY_DIR / "runs"

if str(SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(SHARED_SRC))

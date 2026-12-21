"""Diagnostic split files: scaffold split with the scaffold as the only unit (as in the paper).

The headline scaffold splits (baseline/splits/scaffold_seed<k>.json) use as unit the connected
component of (same reactant scaffold) or (same duplicate group). This script builds the same
splits with the Bemis-Murcko scaffold of the forward reactant as the only unit, using the
functions of baseline/splits/make_splits.py (not modified) and the same seeds, ratios and
filling rule (Chemprop v1 ``scaffold_balanced``: units larger than half the validation or test
size first, shuffled; then the rest, shuffled; train is filled first).

Without the duplicate-group link, the two reactions of a duplicate group (in RDB7 always a
reaction and its reverse written as a separate entry) can land in different parts. Such
reactions are counted. Because the training code refuses splits in which a duplicate group
straddles parts (regime other than random_ungrouped), the member in the later part
(val or test) is moved to ``excluded``: it is neither trained on nor tested. This removes a
handful of rows and makes the test set slightly cleaner than the paper's would be.

Usage (from the repository root):

    python baseline/diagnostics/make_scaffold_only_splits.py [--seeds 0 1] [--force]

Output: baseline/diagnostics/splits/scaffold_only_seed<k>.json (regime "scaffold", so the
frozen config baseline/configs/cgr_scaffold.yaml can be used unchanged).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "baseline" / "splits"))
import make_splits as ms  # noqa: E402

OUT_DIR = REPO / "baseline" / "diagnostics" / "splits"
ORDER = {"train": 0, "val": 1, "test": 2}


def scaffold_only_units(data: ms.Data) -> list[list[str]]:
    return ms.components(data.ids, [data.scaffold])


def split_scaffold_only(data: ms.Data, seed: int, ratios) -> dict:
    """Same procedure as make_splits.split_scaffold, with scaffold-only units."""
    n = len(data.ids)
    units = scaffold_only_units(data)
    val_size, test_size = ratios[1] * n, ratios[2] * n
    big = [u for u in units if len(u) > val_size / 2 or len(u) > test_size / 2]
    small = [u for u in units if not (len(u) > val_size / 2 or len(u) > test_size / 2)]
    rng = random.Random(seed)
    rng.shuffle(big)
    rng.shuffle(small)
    parts = ms.fill(big + small, ratios, n)

    # Duplicate groups that straddle parts: keep the member in the earliest part.
    where = {rid: p for p in ms.PARTS for rid in parts[p]}
    by_group: dict[int, list[str]] = defaultdict(list)
    for rid in data.ids:
        by_group[data.group[rid]].append(rid)
    excluded, straddle = [], []
    for g, rids in sorted(by_group.items()):
        ps = {where[r] for r in rids}
        if len(ps) > 1:
            first = min(ps, key=ORDER.get)
            drop = [r for r in rids if where[r] != first]
            straddle.append({"group_id": int(g), "parts": sorted(ps, key=ORDER.get),
                             "kept_in": first, "excluded": sorted(drop),
                             "scaffolds": sorted({data.scaffold[r] for r in rids})})
            excluded += drop
    excl = set(excluded)
    parts = {p: sorted(r for r in parts[p] if r not in excl) for p in ms.PARTS}
    largest = max(units, key=len)
    return {
        "parts": parts,
        "excluded": sorted(excl),
        "stats": {
            "unit": "scaffold only",
            "n_units": len(units),
            "n_big_units": len(big),
            "big_unit_sizes": sorted((len(u) for u in big), reverse=True),
            "n_scaffolds": len(set(data.scaffold.values())),
            "largest_unit_size": len(largest),
            "n_acyclic_reactions": sum(s == "" for s in data.scaffold.values()),
            "n_duplicate_groups_straddling": len(straddle),
            "straddling_groups": straddle,
            "achieved_ratios_before_exclusion": [
                round(len(parts[p]) / n, 6) for p in ms.PARTS],
        },
    }


def build(data: ms.Data, seed: int, ratios) -> dict:
    res = split_scaffold_only(data, seed, ratios)
    parts = res["parts"]
    return {
        "name": f"scaffold_only_seed{seed}",
        "regime": "scaffold",
        "seed": seed,
        "test_family": None,
        "test_type": None,
        "test_type_key": None,
        "val_scheme": "scaffold_balanced_scaffold_only",
        "ratios": list(ratios),
        "train": parts["train"],
        "val": parts["val"],
        "test": parts["test"],
        "excluded": res["excluded"],
        "n": {"train": len(parts["train"]), "val": len(parts["val"]),
              "test": len(parts["test"]), "excluded": len(res["excluded"])},
        "reactions_sha256": data.sha256,
        "params": {"ratios": list(ratios), "diagnostic": True},
        "stats": res["stats"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reactions", type=Path, default=REPO / ms.DEFAULT_REACTIONS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ms.RDLogger.DisableLog("rdApp.*")
    data = ms.Data(a.reactions)
    cfg = ms.load_config(REPO / ms.DEFAULT_CONFIG)
    ratios = [float(x) for x in cfg["ratios"]]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        s = build(data, seed, ratios)
        path = a.out_dir / f"{s['name']}.json"
        if path.exists() and not a.force:
            old = json.loads(path.read_text())
            same = {k: v for k, v in old.items() if k != "created_utc"} == \
                   {k: v for k, v in s.items() if k != "created_utc"}
            print(f"{path.name}: exists ({'identical' if same else 'DIFFERENT'} content); not written")
            continue
        ms.write_json(path, s)
        st = s["stats"]
        print(f"{s['name']}: n={s['n']} units={st['n_units']} big={st['big_unit_sizes']} "
              f"straddling groups={st['n_duplicate_groups_straddling']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

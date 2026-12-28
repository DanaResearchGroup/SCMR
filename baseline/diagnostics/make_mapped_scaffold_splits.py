"""Diagnostic split files: scaffold split with scaffolds computed on the atom-mapped reactant.

Chemprop v1 up to version 1.5.2 computed the Bemis-Murcko scaffold of a reaction on the reactant
molecule as parsed for the model, i.e. with its atom-map numbers (``generate_scaffold`` in
``chemprop/data/scaffold.py``; version 1.6 clears the map numbers first). The scaffold SMILES then
carries the map numbers of the ring atoms, so the same ring system numbered differently in two
reactants counts as two scaffolds. This script builds splits with that scaffold as the only unit,
to test whether such a split explains the published scaffold-split errors.

The scaffold is computed as those versions do with ``--explicit_h``: the reactant side is parsed
without removing hydrogens and without adjusting them, map numbers are kept, and
``MurckoScaffoldSmiles(mol, includeChirality=False)`` is called. Everything else is as in
make_scaffold_only_splits.py: seeds, ratios, the Chemprop v1 ``scaffold_balanced`` filling rule,
and the treatment of duplicate groups that straddle parts (the member in the later part is moved
to ``excluded``).

Usage (from the repository root):

    python baseline/diagnostics/make_mapped_scaffold_splits.py [--seeds 0 1 2 3 4]
    python baseline/diagnostics/make_mapped_scaffold_splits.py --prefix b97_mapped_scaffold \
        --reactions baseline/data/processed/reactions_b97d3.csv

Output: baseline/diagnostics/splits/<prefix>_seed<k>.json (regime "scaffold").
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
from rdkit import Chem  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

OUT_DIR = REPO / "baseline" / "diagnostics" / "splits"
ORDER = {"train": 0, "val": 1, "test": 2}


def mapped_scaffold(rxn_smiles: str) -> str:
    """Scaffold SMILES of the reactant with its atom-map numbers, as Chemprop v1 <= 1.5.2 gives."""
    mol = Chem.MolFromSmiles(rxn_smiles.split(">>")[0], sanitize=False)
    if mol is None:
        raise ValueError(f"cannot parse reactant of {rxn_smiles}")
    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def mapped_scaffolds(data: ms.Data) -> dict[str, str]:
    return {rid: mapped_scaffold(data.smiles[rid]) for rid in data.ids}


def scaffold_only_units(data: ms.Data, scaffold: dict[str, str]) -> list[list[str]]:
    return ms.components(data.ids, [scaffold])


def split_scaffold_only(data: ms.Data, seed: int, ratios, mapped: dict[str, str]) -> dict:
    """Same procedure as make_splits.split_scaffold, with the mapped scaffold as the only unit."""
    n = len(data.ids)
    units = scaffold_only_units(data, mapped)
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
    train_plain = {data.scaffold[r] for r in parts["train"]}
    seen = {p: (sum(data.scaffold[r] in train_plain for r in parts[p]) / len(parts[p]) if parts[p] else None)
            for p in ("val", "test")}
    return {
        "parts": parts,
        "excluded": sorted(excl),
        "stats": {
            "unit": "scaffold of the atom-mapped reactant",
            "n_mapped_scaffolds": len(set(mapped.values())),
            "share_of_test_reactions_with_plain_scaffold_in_train": round(seen["test"], 4),
            "share_of_val_reactions_with_plain_scaffold_in_train": round(seen["val"], 4),
            "share_of_test_reactions_acyclic": round(
                sum(data.scaffold[r] == "" for r in parts["test"]) / len(parts["test"]), 4),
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


def build(data: ms.Data, seed: int, ratios, mapped: dict[str, str], prefix: str) -> dict:
    res = split_scaffold_only(data, seed, ratios, mapped)
    parts = res["parts"]
    return {
        "name": f"{prefix}_seed{seed}",
        "regime": "scaffold",
        "seed": seed,
        "test_family": None,
        "test_type": None,
        "test_type_key": None,
        "val_scheme": "scaffold_balanced_mapped_scaffold",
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


def load_data(path: Path) -> ms.Data:
    """ms.Data of a reactions table. The B97-D3 table of the pretraining check gives the label
    ``not_in_cc`` to several reaction-type keys, which ms.Data refuses; for loading only, such a
    label is made unique per key in a temporary copy (types play no role in these splits)."""
    import tempfile

    import pandas as pd

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    n_keys = df.groupby("rxn_type")["rxn_type_key"].nunique()
    shared = set(n_keys[n_keys > 1].index)
    if not shared:
        return ms.Data(path)
    rows = df["rxn_type"].isin(shared)
    df.loc[rows, "rxn_type"] = df.loc[rows, "rxn_type"] + "|" + df.loc[rows, "rxn_type_key"]
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / path.name
        df.to_csv(copy, index=False)
        data = ms.Data(copy)
    data.sha256 = ms.sha256_file(path)
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reactions", type=Path, default=REPO / ms.DEFAULT_REACTIONS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--prefix", default="mapped_scaffold")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    ms.RDLogger.DisableLog("rdApp.*")
    data = load_data(a.reactions)
    cfg = ms.load_config(REPO / ms.DEFAULT_CONFIG)
    ratios = [float(x) for x in cfg["ratios"]]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    mapped = mapped_scaffolds(data)
    for seed in a.seeds:
        s = build(data, seed, ratios, mapped, a.prefix)
        path = a.out_dir / f"{s['name']}.json"
        if path.exists() and not a.force:
            old = json.loads(path.read_text())
            same = {k: v for k, v in old.items() if k != "created_utc"} == \
                   {k: v for k, v in s.items() if k != "created_utc"}
            print(f"{path.name}: exists ({'identical' if same else 'DIFFERENT'} content); not written")
            continue
        ms.write_json(path, s)
        st = s["stats"]
        print(f"{s['name']}: n={s['n']} units={st['n_units']} (plain scaffolds {st['n_scaffolds']}) "
              f"big={st['big_unit_sizes']} straddling groups={st['n_duplicate_groups_straddling']} "
              f"test reactions with plain scaffold in train="
              f"{st['share_of_test_reactions_with_plain_scaffold_in_train']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

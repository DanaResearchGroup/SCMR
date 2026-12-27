"""Prepare the two DFT tables of RDB7 (wB97X-D3 and B97-D3) for the pretraining check.

Run from the repository root, after baseline/data/download.py and baseline/data/prepare.py:

    python baseline/pretrain/prepare_dft.py

Input:  baseline/data/raw/{ccsdtf12_dz,wb97xd3,b97d3}.csv, baseline/data/processed/reactions.csv
Output: baseline/data/processed/reactions_wb97xd3.csv   (one row per reaction direction)
        baseline/data/processed/reactions_b97d3.csv     (the same, plus three extra columns)
        baseline/pretrain/results/prep_dft_report.json  (all counts and checksums)
        baseline/pretrain/results/DFT_DATA.md           (generated from the report)

wB97X-D3 has the reactions of the coupled-cluster table (checked: same idx, identical SMILES), so
its table is the processed coupled-cluster table with ``barrier`` and ``dh`` replaced.

B97-D3 has its own reactions and numbering. It goes through ``prepare()`` of baseline/data/prepare.py
itself (written to a temporary directory), then:
  * reaction IDs get the prefix ``b97`` instead of ``rxn``;
  * ``rxn_type`` becomes the type ID the coupled-cluster table gives to the same ``rxn_type_key``,
    or ``not_in_cc`` when the key does not occur there;
  * extra columns, with the same value on both rows of a reaction: ``scaffold`` (scaffold of the
    forward reactant, make_splits.reactant_scaffold; empty when acyclic), ``conn_key``
    (connectivity key of the forward direction) and ``cc_match`` (the coupled-cluster reaction
    IDs with the same connectivity key, forward or reversed, joined by ';'; empty when none).

Read the B97-D3 table with ``load_b97_table`` (it keeps empty strings empty). Energies in kcal/mol.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase

REPO = Path(__file__).resolve().parents[2]
for _p in ("src", "data", "splits"):
    sys.path.insert(0, str(REPO / "baseline" / _p))
import make_splits as ms  # noqa: E402
import prepare as prep  # noqa: E402
from common import load_reactions, repo_rel, sha256_file, write_json  # noqa: E402

RAW_DIR = REPO / "baseline" / "data" / "raw"
PROCESSED_DIR = REPO / "baseline" / "data" / "processed"
RESULTS_DIR = REPO / "baseline" / "pretrain" / "results"
CHECKSUMS = REPO / "baseline" / "data" / "checksums.json"

CC_RAW, WB97_RAW, B97_RAW = "ccsdtf12_dz.csv", "wb97xd3.csv", "b97d3.csv"
CC_TABLE, WB97_TABLE, B97_TABLE = "reactions.csv", "reactions_wb97xd3.csv", "reactions_b97d3.csv"
B97_PREFIX = "b97"
NOT_IN_CC = "not_in_cc"
EXTRA_COLUMNS = ["scaffold", "conn_key", "cc_match"]

# Counts quoted in the design section of baseline/pretrain/README.md, compared in the report.
DESIGN_COUNTS = {"b97_reactions_matched": 10594, "b97_reactions_unmatched": 5708,
                 "cc_reactions_with_b97_match": 10572}


# ---------------------------------------------------------------------------
# Connectivity keys
# ---------------------------------------------------------------------------
def side_connectivity(smiles: str) -> str:
    """Canonical SMILES of one reaction side reduced to elements and connectivity.

    Explicit hydrogens are kept; atom maps, charges, radicals, bond orders, aromaticity and
    stereochemistry are removed.
    """
    mol = prep.parse_smiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse {smiles!r}")
    mol = Chem.RWMol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
        atom.SetFormalCharge(0)
        atom.SetNumRadicalElectrons(0)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(True)
        atom.SetIsAromatic(False)
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in mol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
        bond.SetStereo(Chem.BondStereo.STEREONONE)
        bond.SetBondDir(Chem.BondDir.NONE)
    mol.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)


def connectivity_key(rxn_smiles: str) -> str:
    """Connectivity key of a reaction: reactant key >> product key."""
    reactant, product = rxn_smiles.split(">>")
    return f"{side_connectivity(reactant)}>>{side_connectivity(product)}"


def reverse_key(key: str) -> str:
    reactant, product = key.split(">>")
    return f"{product}>>{reactant}"


def match_keys(keys: list[str], cc_keys: dict[str, str]) -> list[list[str]]:
    """For every key the sorted coupled-cluster reaction IDs with that key, forward or reversed."""
    by_key: dict[str, list[str]] = defaultdict(list)
    for rid, key in cc_keys.items():
        by_key[key].append(rid)
    return [sorted(set(by_key.get(k, [])) | set(by_key.get(reverse_key(k), []))) for k in keys]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def read_text_table(path: Path) -> pd.DataFrame:
    """CSV as strings, empty fields kept as empty strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_b97_table(path: Path) -> pd.DataFrame:
    """The B97-D3 table with one row per reaction (forward rows), empty strings kept."""
    df = read_text_table(path)
    missing = [c for c in EXTRA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; run prepare_dft.py")
    fwd = df[df["direction"] == "forward"].reset_index(drop=True)
    if set(fwd["reaction_id"]) != set(df["reaction_id"]):
        raise ValueError(f"{path}: some reactions have no forward row")
    fwd["group_id"] = fwd["group_id"].astype(int)
    return fwd


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Same format as prepare.py writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def check_same_reactions(raw: pd.DataFrame, cc_raw: pd.DataFrame) -> None:
    """Raise unless both raw tables hold the same idx set with identical rsmi and psmi."""
    for name, df in (("the table", raw), ("the coupled-cluster table", cc_raw)):
        if df["idx"].duplicated().any():
            raise ValueError(f"repeated idx values in {name}")
    a, b = raw.set_index("idx"), cc_raw.set_index("idx")
    if set(a.index) != set(b.index):
        raise ValueError(f"different idx sets: {len(set(a.index) - set(b.index))} only in the table, "
                         f"{len(set(b.index) - set(a.index))} only in the coupled-cluster table")
    for col in ("rsmi", "psmi"):
        n = int((a[col] != b[col].reindex(a.index)).sum())
        if n:
            raise ValueError(f"{n} reactions have a different {col} than in the coupled-cluster table")


def replace_energies(cc: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Processed coupled-cluster table with barrier and dh taken from another raw table.

    Forward rows: dE0 and dHrxn298. Reverse rows as in prepare.py: barrier - dh and -dh.
    """
    ids, _ = prep.make_reaction_ids(raw, "idx")
    ea = pd.Series(pd.to_numeric(raw["dE0"]).to_numpy(float), index=ids)
    dh = pd.Series(pd.to_numeric(raw["dHrxn298"]).to_numpy(float), index=ids)
    if not (np.isfinite(ea).all() and np.isfinite(dh).all()):
        raise ValueError("missing or non-finite dE0 or dHrxn298 values")
    out = cc.copy()
    e = ea.loc[cc["reaction_id"]].to_numpy()
    h = dh.loc[cc["reaction_id"]].to_numpy()
    rev = (cc["direction"] == "reverse").to_numpy()
    out["barrier"] = np.where(rev, e - h, e)
    out["dh"] = np.where(rev, -h + 0.0, h)  # + 0.0 turns -0.0 into 0.0
    return out


def build_b97(raw_path: Path, cc: pd.DataFrame, cc_keys: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """B97-D3 table (both directions) and the report of prepare.py on the raw file."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        report = prep.prepare(raw_path, tmp, tmp / "report.json", tmp / "card.md",
                              tmp / "family_counts.csv", CHECKSUMS)
        df = read_text_table(tmp / "reactions.csv")
    for col in ("row_id", "reaction_id"):
        if not df[col].str.startswith("rxn").all():
            raise ValueError(f"unexpected {col} values from prepare.py")
        df[col] = B97_PREFIX + df[col].str[len("rxn"):]
    type_of_key = dict(zip(cc["rxn_type_key"], cc["rxn_type"]))
    df["rxn_type"] = df["rxn_type_key"].map(type_of_key).fillna(NOT_IN_CC)

    fwd = df[df["direction"] == "forward"]
    ids = fwd["reaction_id"].tolist()
    keys = [connectivity_key(s) for s in fwd["rxn_smiles"]]
    matches = match_keys(keys, cc_keys)
    extra = {
        "scaffold": dict(zip(ids, (ms.reactant_scaffold(s) for s in fwd["rxn_smiles"]))),
        "conn_key": dict(zip(ids, keys)),
        "cc_match": dict(zip(ids, (";".join(m) for m in matches))),
    }
    for col in EXTRA_COLUMNS:
        df[col] = df["reaction_id"].map(extra[col])
    return df, report


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------
def agreement(dft, cc) -> dict:
    """DFT against coupled-cluster barriers: n, MAE, mean difference (DFT - CC), Pearson r, and
    the MAE that remains after an ordinary least-squares fit of CC on DFT on the same pairs."""
    x, y = np.asarray(dft, float), np.asarray(cc, float)
    if len(x) < 2:
        return {"n": int(len(x))}
    slope, intercept = np.polyfit(x, y, 1)
    return {"n": int(len(x)), "mae": round(float(np.abs(x - y).mean()), 4),
            "mean_difference": round(float((x - y).mean()), 4),
            "r": round(float(np.corrcoef(x, y)[0, 1]), 4),
            "mae_after_linear_fit": round(float(np.abs(slope * x + intercept - y).mean()), 4)}


def plain_smiles_pairs(b97: pd.DataFrame, cc: pd.DataFrame) -> list[tuple[int, int]]:
    """Positions (b97, cc) of forward rows with equal unmapped SMILES (stereo kept, explicit H
    removed) of reactant and product: the duplicate key of prepare.py."""
    def keys(df):
        return [tuple(prep.unmapped_key(prep.parse_smiles(s)) for s in smi.split(">>"))
                for smi in df["rxn_smiles"]]
    first = defaultdict(list)
    for j, k in enumerate(keys(cc)):
        first[k].append(j)
    return [(i, j) for i, k in enumerate(keys(b97)) for j in first.get(k, [])]


def b97_counts(b97: pd.DataFrame, cc: pd.DataFrame, cc_keys: dict[str, str]) -> dict:
    """Matching and type counts; ``b97`` and ``cc`` hold the forward rows."""
    b97, cc = b97.reset_index(drop=True), cc.reset_index(drop=True)
    b_ea, c_ea = b97["barrier"].astype(float).to_numpy(), cc["barrier"].astype(float).to_numpy()
    c_pos = {r: j for j, r in enumerate(cc["reaction_id"])}
    matched = b97["cc_match"] != ""
    lists = [m.split(";") if m else [] for m in b97["cc_match"]]
    cc_matched = {r for m in lists for r in m}
    same = [(i, c_pos[r]) for i, m in enumerate(lists) for r in m
            if cc_keys[r] == b97["conn_key"].iat[i]]
    fwd_matched = {i for i, _ in same}
    plain = plain_smiles_pairs(b97, cc)

    def pairs(p):
        return agreement([b_ea[i] for i, _ in p], [c_ea[j] for _, j in p])

    absent = b97[b97["rxn_type"] == NOT_IN_CC]
    matching = {
        "b97_reactions": int(len(b97)),
        "b97_reactions_matched": int(matched.sum()),
        "b97_reactions_unmatched": int((~matched).sum()),
        "b97_reactions_matched_same_direction": len(fwd_matched),
        "b97_reactions_matched_reversed_only": int(matched.sum()) - len(fwd_matched),
        "b97_reactions_with_more_than_one_cc_match": int(sum(len(m) > 1 for m in lists)),
        "cc_reactions": int(len(cc)),
        "cc_reactions_with_b97_match": len(cc_matched),
        "cc_reactions_without_b97_match": int(len(cc)) - len(cc_matched),
    }
    return {
        "matching": matching,
        "design_counts": {k: {"design": v, "found": matching[k], "agrees": matching[k] == v}
                          for k, v in DESIGN_COUNTS.items()},
        "barrier_agreement_forward": {
            "connectivity_key_same_direction_all_pairs": pairs(same),
            "plain_unmapped_smiles_all_pairs": pairs(plain),
        },
        "types": {
            "n_type_keys": int(b97["rxn_type_key"].nunique()),
            "n_type_keys_absent_from_cc": int(absent["rxn_type_key"].nunique()),
            "n_reactions_of_absent_type_keys": int(len(absent)),
            "absent_type_keys": {k: int(v) for k, v in
                                 absent["rxn_type_key"].value_counts().sort_index().items()},
        },
        "scaffolds": {
            "n_scaffolds": int(b97["scaffold"].nunique()),
            "n_acyclic_reactions": int((b97["scaffold"] == "").sum()),
        },
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def render_markdown(rep: dict) -> str:
    b, w = rep["b97d3"], rep["wb97xd3"]
    m, t = b["matching"], b["types"]
    lines = [
        "# DFT tables for the pretraining check", "",
        "Generated by `baseline/pretrain/prepare_dft.py`; do not edit. Details: "
        "`prep_dft_report.json`. Energies in kcal/mol.", "",
        "## Rows per step", "",
        "| table | step | in | out | dropped |", "|---|---|---:|---:|---|",
        f"| ωB97X-D3 | energies replaced in the coupled-cluster table (directions) | {w['rows_in']} "
        f"| {w['rows_out']} | none |",
    ]
    for s in b["steps"]:
        drop = ", ".join(f"{k}: {v}" for k, v in s["dropped"].items()) or "none"
        lines.append(f"| B97-D3 | {s['step']} | {s['rows_in']} | {s['rows_out']} | {drop} |")
    lines += [
        "", "(`5_reverse_rows` counts reaction directions on output, reactions on input.)", "",
        f"ωB97X-D3: same `idx` set and identical atom-mapped SMILES as the coupled-cluster file "
        f"({w['n_reactions']} reactions).", "",
        "## B97-D3 reactions matched to coupled-cluster reactions", "",
        "By connectivity key, forward or reversed.", "",
        "| count | value | design README |", "|---|---:|---:|",
    ]
    for k, v in m.items():
        lines.append(f"| {k.replace('_', ' ')} | {v} | {DESIGN_COUNTS.get(k, '')} |")
    lines += [
        "", f"Duplicate groups in the B97-D3 table: {b['duplicates']['n_groups']} "
        f"({b['duplicates']['n_groups_with_more_than_one_reaction']} with more than one reaction). "
        f"Negative reverse barriers: {b['n_negative_reverse_barriers']}.", "",
        "## Forward barriers against coupled cluster", "",
        "Difference = DFT - CCSD(T)-F12a. The last column is the MAE after a linear fit on the "
        "same pairs.", "",
        "| level | pairs | n | MAE | mean difference | r | MAE after fit |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    rows = [("ωB97X-D3", "same idx", w["barrier_agreement_forward"])]
    rows += [("B97-D3", k.replace("_", " "), v) for k, v in b["barrier_agreement_forward"].items()]
    for level, what, a in rows:
        if a["n"] < 2:
            lines.append(f"| {level} | {what} | {a['n']} | | | | |")
        else:
            lines.append(f"| {level} | {what} | {a['n']} | {a['mae']:.2f} | {a['mean_difference']:+.2f} "
                         f"| {a['r']:.3f} | {a['mae_after_linear_fit']:.2f} |")
    lines += [
        "", "## Reaction types and scaffolds of the B97-D3 table", "",
        f"{t['n_type_keys']} type keys, {t['n_type_keys_absent_from_cc']} of them absent from the "
        f"coupled-cluster table ({t['n_reactions_of_absent_type_keys']} reactions, `rxn_type` = "
        f"`{NOT_IN_CC}`). {b['scaffolds']['n_scaffolds']} reactant scaffolds (the empty scaffold "
        f"included); {b['scaffolds']['n_acyclic_reactions']} reactions have an acyclic reactant.", "",
        "## Files", "", "| file | role | sha256 |", "|---|---|---|",
    ]
    for role in ("inputs", "outputs"):
        for path, sha in rep[role].items():
            lines.append(f"| `{path}` | {role[:-1]} | `{sha}` |")
    return "\n".join(lines) + "\n"


def run(raw_dir: Path, processed_dir: Path, results_dir: Path) -> dict:
    RDLogger.DisableLog("rdApp.*")
    raw = {n: raw_dir / n for n in (CC_RAW, WB97_RAW, B97_RAW)}
    cc_path = processed_dir / CC_TABLE
    pins = json.loads(CHECKSUMS.read_text())["files"]
    raw_sha = {n: sha256_file(p) for n, p in raw.items()}

    cc = read_text_table(cc_path)
    cc_raw, wb_raw = read_text_table(raw[CC_RAW]), read_text_table(raw[WB97_RAW])

    # ---- wB97X-D3 -------------------------------------------------------------
    check_same_reactions(wb_raw, cc_raw)
    # replace_energies() must mirror prepare.py: fed with the coupled-cluster energies it has to
    # give back reactions.csv byte for byte.
    with tempfile.TemporaryDirectory() as tmp:
        again = Path(tmp) / "again.csv"
        write_table(replace_energies(cc, cc_raw), again)
        if again.read_bytes() != cc_path.read_bytes():
            raise AssertionError(f"reverse-row derivation does not reproduce {cc_path}")
    wb = replace_energies(cc, wb_raw)
    wb_path = processed_dir / WB97_TABLE
    write_table(wb, wb_path)

    # ---- B97-D3 ---------------------------------------------------------------
    cc_fwd = cc[cc["direction"] == "forward"].reset_index(drop=True)
    cc_keys = {r: connectivity_key(s) for r, s in zip(cc_fwd["reaction_id"], cc_fwd["rxn_smiles"])}
    b97, prep_report = build_b97(raw[B97_RAW], cc, cc_keys)
    b97_path = processed_dir / B97_TABLE
    write_table(b97, b97_path)

    for path in (wb_path, b97_path):  # schema and per-reaction consistency
        load_reactions(path)

    wb_fwd = wb[wb["direction"] == "forward"]
    b97_fwd = b97[b97["direction"] == "forward"]
    rep = {
        "inputs": {**{repo_rel(p): raw_sha[n] for n, p in raw.items()},
                   repo_rel(cc_path): sha256_file(cc_path)},
        "raw_sha256_matches_pin": {n: pins.get(n, {}).get("sha256") == raw_sha[n] for n in raw},
        "outputs": {repo_rel(p): sha256_file(p) for p in (wb_path, b97_path)},
        "wb97xd3": {
            "n_reactions": int(wb["reaction_id"].nunique()),
            "same_idx_and_smiles_as_cc": True,
            "rows_in": int(len(cc)), "rows_out": int(len(wb)), "dropped": {},
            "n_negative_reverse_barriers": int((wb.loc[wb["direction"] == "reverse", "barrier"] < 0).sum()),
            "barrier_agreement_forward": agreement(wb_fwd["barrier"].astype(float),
                                                   cc_fwd["barrier"].astype(float)),
        },
        "b97d3": {
            "n_reactions": int(b97["reaction_id"].nunique()), "n_rows": int(len(b97)),
            "steps": prep_report["steps"],
            "dropped_rows": prep_report["dropped_rows"],
            "hydrogen_mapping": prep_report["hydrogen_mapping"],
            "duplicates": prep_report["duplicates"],
            "n_negative_reverse_barriers": prep_report["reverse"]["n_negative"],
            "forward_barrier": prep_report["reverse"]["forward_barrier_kcal_mol"],
            "reverse_barrier": prep_report["reverse"]["reverse_barrier_kcal_mol"],
            **b97_counts(b97_fwd, cc_fwd, cc_keys),
        },
        "versions": {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "prep_dft_report.json", rep)
    (results_dir / "DFT_DATA.md").write_text(render_markdown(rep))
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)
    needed = [args.raw_dir / n for n in (CC_RAW, WB97_RAW, B97_RAW)] + [args.processed_dir / CC_TABLE]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        print(f"prepare_dft.py: missing {', '.join(missing)}; run baseline/data/download.py and "
              "baseline/data/prepare.py first", file=sys.stderr)
        return 1
    rep = run(args.raw_dir, args.processed_dir, args.results_dir)
    for s in rep["b97d3"]["steps"]:
        print(f"B97-D3 {s['step']:<22} in {s['rows_in']:>6}  out {s['rows_out']:>6}  dropped {s['dropped'] or '-'}")
    for k, v in rep["b97d3"]["design_counts"].items():
        print(f"{k}: {v['found']} (design README: {v['design']})")
        if not v["agrees"]:
            print(f"WARNING: {k} differs from the design README", file=sys.stderr)
    print(f"wrote {', '.join(rep['outputs'])} and {repo_rel(args.results_dir)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

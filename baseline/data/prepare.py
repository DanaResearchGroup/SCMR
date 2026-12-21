"""Prepare the RDB7 barrier-height data for training and splitting.

Run from the repository root:

    python baseline/data/prepare.py

Input:  baseline/data/raw/ccsdtf12_dz.csv (fetched by baseline/data/download.py)
Output: baseline/data/processed/reactions.csv     (one row per reaction direction)
        baseline/data/processed/dropped_rows.csv  (raw index and reason)
        baseline/data/prep_report.json            (all counts and checksums)
        baseline/data/DATA_CARD.md                (generated from the report)
        baseline/results/family_counts.csv
        baseline/results/reaction_type_counts.csv

Every filtering step is done here; nothing is removed by hand. The steps are
(1) load, (2) parse and value checks, (3) atom-map checks, (4) duplicate groups,
(5) reverse rows, (6) family table, (7) reaction types from bond changes. See
DATA_CARD.md for the numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bond_changes import reaction_keys  # noqa: E402

# ---------------------------------------------------------------------------
# Raw column mapping. This is the ONLY place that knows the raw column names.
# For each field the candidates are tried in order: first an exact match, then a
# case-insensitive match. The first entry is the expected name. Override any
# field on the command line (--col-<field> NAME); for "index", "--col-index ''"
# means "the file has no index column, use the row number".
# A combined reaction SMILES column ("reactant>>product") is used only when the
# separate reactant and product columns are both absent.
# ---------------------------------------------------------------------------
RAW_COLUMNS: dict[str, tuple[str, ...]] = {
    "index": ("idx", "index", "rxn_idx", "reaction_id", "rxn_id", "id"),
    "rsmi": ("rsmi", "reactant_smiles", "r_smiles", "reactant", "reactants"),
    "psmi": ("psmi", "product_smiles", "p_smiles", "product", "products"),
    "rxn_smiles": ("rxn_smiles", "smiles", "reaction_smiles", "rxn"),
    "barrier": ("ea", "Ea", "dE0", "barrier", "activation_energy", "E_a"),
    "dh": ("dh", "dH", "dHrxn298", "dE_rxn", "dh_rxn", "delta_h", "enthalpy"),
    "family": ("rmg_family", "family", "rxn_family", "reaction_family", "rmg_rxn_family"),
}
REQUIRED_FIELDS = ("barrier", "dh", "family")  # plus (rsmi and psmi) or rxn_smiles

# Reactions with an empty family field are kept and get this label. In RDB7 most
# reactions have no RMG family (RMG templates did not match them); they are valid
# barrier data for the random and scaffold regimes and are never a LOFO test fold.
NO_FAMILY_LABEL = "unlabelled"

DEFAULT_RAW = Path("baseline/data/raw/ccsdtf12_dz.csv")
DEFAULT_PROCESSED_DIR = Path("baseline/data/processed")
DEFAULT_REPORT = Path("baseline/data/prep_report.json")
DEFAULT_DATA_CARD = Path("baseline/data/DATA_CARD.md")
DEFAULT_FAMILY_COUNTS = Path("baseline/results/family_counts.csv")
DEFAULT_TYPE_COUNTS = Path("baseline/results/reaction_type_counts.csv")
DEFAULT_CHECKSUMS = Path("baseline/data/checksums.json")

SOURCE = {
    "name": "RDB7",
    "zenodo_record": "6618262",
    "url": "https://zenodo.org/records/6618262",
    "license": "CC BY 4.0",
    "citation": (
        "K. Spiekermann, L. Pattanaik, W. H. Green, High accuracy barrier heights, "
        "enthalpies, and rate coefficients for chemical reactions, Sci. Data 9, 417 (2022)."
    ),
    "level_of_theory": "CCSD(T)-F12/cc-pVDZ-F12",
    "units": "kcal/mol",
    "scope": "gas-phase reactions of H, C, N and O with up to 7 heavy atoms",
}
# What the source says about the two energy columns, and what follows from it.
# The Zenodo record description (v1.0.1) only says: "Atom-mapped SMILES, barrier
# heights, reaction enthalpies, and Reaction Mechanism Generator (RMG) reaction
# family for each reaction are listed in the comma-separated values files ..." and
# "The values in all of these files are in kcal/mol" (the latter in v1.1.0). It does
# not state the zero-point or temperature basis; the column names carry it.
COLUMN_DEFINITIONS = [
    ("dE0", "forward barrier height in kcal/mol. The Zenodo description calls it a barrier "
            "height and gives no further definition. The name indicates the 0 K energy "
            "difference E0(TS) - E0(reactant), E0 being the electronic energy plus zero-point "
            "energy; this reading is not confirmed by the record text."),
    ("dHrxn298", "reaction enthalpy at 298 K in kcal/mol (from the name; the Zenodo text says "
                 "only 'reaction enthalpies'). The v1.1.0 notes call it Delta H_rxn."),
    ("rmg_family", "RMG reaction family. Empty for most reactions; the record does not say "
                   "why (presumably no RMG family template matched). Empty values are kept with "
                   f"the label '{NO_FAMILY_LABEL}'."),
    ("rinchi, pinchi", "InChI of reactant and product (added in v1.0.1); not used."),
]
ENERGY_BASIS_NOTE = (
    "Read this way, the barrier (0 K, zero-point corrected) and the reaction enthalpy (298 K) "
    "are not on the same basis, so barrier_reverse = dE0 - dHrxn298 is an approximation: it differs from the "
    "0 K reverse barrier by the thermal enthalpy change of the reaction between 0 and 298 K "
    "(of the order of 1 kcal/mol, a few kcal/mol when the number of molecules changes). The "
    "record also describes bond additivity corrections fitted for enthalpies; whether dHrxn298 "
    "includes them is not stated. The reverse rows carry these approximations."
)
COVERAGE_NOTE = (
    "each reaction has one reactant and at most three products, so bimolecular "
    "radical reactions are almost absent"
)
LOW_REVERSE_BARRIER = 0.5  # kcal/mol; reverse barriers below this are reported
LIST_LIMIT_CARD = 20  # how many IDs the data card prints per list

OUTPUT_COLUMNS = ["row_id", "reaction_id", "group_id", "direction", "family",
                  "rxn_type", "rxn_type_key", "rxn_change_key", "rxn_smiles", "barrier", "dh"]

# ---------------------------------------------------------------------------
# Reaction types (step 7). The key functions live in bond_changes.py.
# ---------------------------------------------------------------------------
BOND_ORDER_MODE = "kekule_min"
TYPE_LEVEL = "L3"         # rxn_type / rxn_type_key
CHANGE_KEY_LEVEL = "L1"   # rxn_change_key
NO_CHANGE_KEY = "none"    # stored instead of the empty key of a reaction without bond changes
TYPE_FOLD_MIN_SIZE = 100  # reported in the data card; equals the default loto_min_type_size
TYPE_COUNT_COLUMNS = ["rxn_type", "rxn_type_key", "n_reactions", "share", "n_labelled",
                      "top_family", "top_family_n"]
REACTION_TYPE_DEFINITION = (
    "The bond changes of a reaction are read from its atom maps: a bond (identified by the map "
    "numbers of its two atoms) counts as changed if it exists on one side only or with a "
    "different bond order on the two sides. The reaction type (`rxn_type_key`, level L3) counts "
    "the broken (b), formed (f) and order-changed (c) bonds separately in the classes XX "
    "(heavy atom - heavy atom), XH (heavy atom - hydrogen) and HH (hydrogen - hydrogen), for "
    "example `XH:b1f1 XX:b0f0c2`; element identities other than H are dropped. `rxn_change_key` "
    "(level L1) keeps the element pair and the bond orders before and after for every changed "
    "bond, for example `C-C:1>2 C-H:1>0 C-O:2>1 H-O:0>1`. Both keys are direction-invariant (the "
    "smaller of the keys of the two directions is used), so both rows of a reaction carry the same "
    "values. `rxn_type` numbers the types T01, T02, ... by decreasing number of reactions (ties "
    "broken by the key string)."
)
REACTION_TYPE_MODE_NOTE = (
    "Bond orders are Kekule orders, and of all Kekule structures of the two sides the pair with "
    "the fewest bond changes is used (mode kekule_min, ties broken by the smallest L1 key). This "
    "makes the key independent of the Kekule structure RDKit happens to pick for each side, and "
    "an aromatic ring that is formed or destroyed counts only the bonds whose order really changes "
    "(aromatic 1.5 orders would mark every ring bond as changed)."
)
REACTION_TYPE_CAVEATS = [
    "Formal-charge resonance forms are not normalised: the same molecule drawn as a neutral and as "
    "a charge-separated structure (for example an azide or a nitrone) gives different bond orders, "
    "so the same chemistry can fall into different types.",
    "L3 drops element identities and bond orders, so one type merges chemically different "
    "reactions (for example radical addition to a C=C and to a C=O bond, or hydrogen shifts "
    "between different pairs of C, N and O atoms).",
]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    """Path relative to the working directory when possible (keeps reports portable)."""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _parser_params() -> Chem.SmilesParserParams:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    params.sanitize = True
    return params


PARSER_PARAMS = _parser_params()


def parse_smiles(smiles: str) -> Chem.Mol | None:
    """Parse an atom-mapped explicit-H SMILES, keeping the hydrogens."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip(), PARSER_PARAMS)


def resolve_columns(columns: list[str], overrides: dict[str, str | None]) -> dict[str, str | None]:
    """Map each field to a raw column name (or None). Exits with a clear message on failure."""
    found: dict[str, str | None] = {}
    lower = {c.lower(): c for c in columns}
    problems = []
    for field, candidates in RAW_COLUMNS.items():
        if field in overrides and overrides[field] is not None:
            name = overrides[field]
            if name == "":
                found[field] = None
                continue
            if name not in columns:
                problems.append(f"--col-{field.replace('_', '-')} {name!r} is not a column")
                continue
            found[field] = name
            continue
        match = next((c for c in candidates if c in columns), None)
        if match is None:
            match = next((lower[c.lower()] for c in candidates if c.lower() in lower), None)
        found[field] = match
    for field in REQUIRED_FIELDS:
        if field not in found or found[field] is None:
            if not any(field in p for p in problems):
                problems.append(f"no column for '{field}' (tried {', '.join(RAW_COLUMNS[field])})")
    has_pair = found.get("rsmi") is not None and found.get("psmi") is not None
    if not has_pair and found.get("rxn_smiles") is None:
        problems.append(
            "no reaction SMILES: need reactant and product columns "
            f"(tried {', '.join(RAW_COLUMNS['rsmi'])} / {', '.join(RAW_COLUMNS['psmi'])}) "
            f"or a combined column (tried {', '.join(RAW_COLUMNS['rxn_smiles'])})"
        )
    if has_pair:
        found["rxn_smiles"] = None
    else:
        found["rsmi"] = found["psmi"] = None
    if problems:
        raise SystemExit(
            "prepare.py: cannot map the raw columns.\n  "
            + "\n  ".join(problems)
            + f"\nColumns found in the file: {', '.join(columns)}"
            + "\nEdit RAW_COLUMNS at the top of baseline/data/prepare.py or pass --col-<field> NAME."
        )
    return found


def make_reaction_ids(raw: pd.DataFrame, index_col: str | None) -> tuple[list[str], str]:
    """Zero-padded reaction IDs from the index column (or the row number)."""
    if index_col is None:
        values = list(range(len(raw)))
        source = "row number in the raw file (0-based; the file has no index column)"
    else:
        col = raw[index_col]
        try:
            as_float = pd.to_numeric(col, errors="raise").astype(float)
        except (ValueError, TypeError):
            raise SystemExit(
                f"prepare.py: index column {index_col!r} is not numeric; "
                "pass --col-index '' to use the row number instead."
            )
        if as_float.isna().any() or not np.all(np.mod(as_float, 1) == 0) or (as_float < 0).any():
            raise SystemExit(
                f"prepare.py: index column {index_col!r} has missing, negative or non-integer "
                "values; pass --col-index '' to use the row number instead."
            )
        values = as_float.astype(int).tolist()
        if len(set(values)) != len(values):
            raise SystemExit(
                f"prepare.py: index column {index_col!r} has repeated values; "
                "pass --col-index '' to use the row number instead."
            )
        source = f"raw column '{index_col}'"
    width = max(6, len(str(max(values) if values else 0)))
    return [f"rxn{v:0{width}d}" for v in values], source


def family_label_hygiene(labels: list[str]) -> dict:
    """Counts of empty labels, labels with surrounding whitespace, and labels that differ
    only in case, whitespace, '-' or '_' (possible spelling variants of one family)."""
    stripped = [lab.strip() for lab in labels]
    distinct = sorted(set(x for x in stripped if x))
    by_norm: dict[str, list[str]] = defaultdict(list)
    for lab in distinct:
        by_norm[lab.lower().replace("-", "_").replace(" ", "_")].append(lab)
    return {
        "n_empty": int(sum(not x for x in stripped)),
        "empty_label": NO_FAMILY_LABEL,
        "n_with_surrounding_whitespace": int(sum(a != b for a, b in zip(labels, stripped) if b)),
        "n_distinct_labels": len(distinct),
        "possible_variants": [v for v in by_norm.values() if len(v) > 1],
    }


# ---------------------------------------------------------------------------
# Step 3: atom-map checks
# ---------------------------------------------------------------------------
def side_atoms(mol: Chem.Mol) -> dict:
    """Per-side atom bookkeeping for the map checks."""
    heavy_unmapped = 0
    h_atoms_unmapped = 0
    implicit_h = 0  # hydrogens that are not explicit atoms (cannot carry a map number)
    maps = []
    elements = Counter()
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        m = atom.GetAtomMapNum()
        elements[sym] += 1
        hcount = atom.GetTotalNumHs()  # H not present as atoms
        implicit_h += hcount
        elements["H"] += hcount
        if m == 0:
            if atom.GetAtomicNum() == 1:
                h_atoms_unmapped += 1
            else:
                heavy_unmapped += 1
        else:
            maps.append((m, sym))
    nums = [m for m, _ in maps]
    return {
        "heavy_unmapped": heavy_unmapped,
        "h_unmapped": h_atoms_unmapped + implicit_h,
        "duplicate_maps": len(nums) != len(set(nums)),
        "maps": Counter(maps),
        "heavy_maps": Counter((m, s) for m, s in maps if s != "H"),
        "elements": elements,
    }


def map_check(rmol: Chem.Mol, pmol: Chem.Mol) -> tuple[str | None, bool]:
    """Return (failure reason or None, all hydrogens mapped on both sides)."""
    r, p = side_atoms(rmol), side_atoms(pmol)
    h_mapped = r["h_unmapped"] == 0 and p["h_unmapped"] == 0
    if r["heavy_unmapped"] or p["heavy_unmapped"]:
        return "unmapped_heavy_atom", h_mapped
    if r["duplicate_maps"] or p["duplicate_maps"]:
        return "duplicate_map_number", h_mapped
    if r["heavy_maps"] != p["heavy_maps"] or r["elements"] != p["elements"]:
        return "unbalanced_atoms", h_mapped
    if not h_mapped:
        return "unmapped_hydrogen", h_mapped
    if r["maps"] != p["maps"]:
        return "unbalanced_atoms", h_mapped
    return None, h_mapped


# ---------------------------------------------------------------------------
# Step 4: duplicate keys and groups
# ---------------------------------------------------------------------------
def unmapped_key(mol: Chem.Mol, stereo: bool = True) -> str:
    """Canonical SMILES without atom maps and explicit H; fragments sorted."""
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    m = Chem.RemoveHs(m)
    smi = Chem.MolToSmiles(m, isomericSmiles=stereo)
    return ".".join(sorted(smi.split(".")))


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(rkeys: list[str], pkeys: list[str]) -> list[int]:
    """Connected components of 'same (r, p) key' or 'reverse of each other'.

    Returns group ids 0..G-1, numbered in order of first appearance.
    """
    n = len(rkeys)
    uf = UnionFind(n)
    first: dict[tuple[str, str], int] = {}
    for i, key in enumerate(zip(rkeys, pkeys)):
        if key in first:
            uf.union(i, first[key])
        else:
            first[key] = i
    for key, i in first.items():
        rev = (key[1], key[0])
        if rev in first:
            uf.union(i, first[rev])
    remap: dict[int, int] = {}
    out = []
    for i in range(n):
        root = uf.find(i)
        if root not in remap:
            remap[root] = len(remap)
        out.append(remap[root])
    return out


def describe(values) -> dict:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": round(float(arr.min()), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
    }


def duplicate_stats(df: pd.DataFrame, rkeys, pkeys, rkeys_ns, pkeys_ns) -> dict:
    """Statistics on duplicate groups. ``df`` has reaction_id, group_id, family, barrier."""
    sizes = Counter(df["group_id"].tolist())
    multi = {g: s for g, s in sizes.items() if s > 1}
    size_hist = Counter(multi.values())

    exact: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, key in enumerate(zip(rkeys, pkeys)):
        exact[key].append(i)
    exact_sets = [idx for idx in exact.values() if len(idx) > 1]
    barrier = df["barrier"].to_numpy()
    spreads = [float(barrier[idx].max() - barrier[idx].min()) for idx in exact_sets]

    reverse_pairs = set()
    for key in exact:
        if key[0] != key[1] and (key[1], key[0]) in exact:
            reverse_pairs.add(tuple(sorted([key, (key[1], key[0])])))
    groups_with_reverse = {df["group_id"].iat[exact[pair[0]][0]] for pair in reverse_pairs}
    # Independent check of the reverse-barrier formula: when a reaction was also computed in the
    # opposite direction, its barrier should equal barrier - dh of the other one.
    dh = df["dh"].to_numpy()
    formula_dev, dh_sum = [], []
    for a_key, b_key in sorted(reverse_pairs):
        for i in exact[a_key]:
            for j in exact[b_key]:
                formula_dev += [barrier[j] - (barrier[i] - dh[i]), barrier[i] - (barrier[j] - dh[j])]
                dh_sum.append(dh[i] + dh[j])
    abs_dev = np.abs(formula_dev)

    fam_by_group = df.groupby("group_id")["family"].nunique()
    mixed = sorted(int(g) for g in fam_by_group[fam_by_group > 1].index)
    mixed_detail = []
    for g in mixed:
        sub = df[df["group_id"] == g]
        mixed_detail.append({
            "group_id": g,
            "reaction_ids": sorted(sub["reaction_id"].tolist()),
            "families": sorted(sub["family"].unique().tolist()),
        })

    identity = [df["reaction_id"].iat[i] for i in range(len(df)) if rkeys[i] == pkeys[i]]

    groups_ns = build_groups(rkeys_ns, pkeys_ns)
    n_groups = len(sizes)
    n_groups_ns = len(set(groups_ns))
    exact_ns = Counter(zip(rkeys_ns, pkeys_ns))

    return {
        "n_reactions": int(len(df)),
        "n_groups": int(n_groups),
        "n_groups_with_more_than_one_reaction": len(multi),
        "n_reactions_in_multi_reaction_groups": int(sum(multi.values())),
        "group_size_histogram": {str(k): v for k, v in sorted(size_hist.items())},
        "exact_duplicates": {
            "n_sets": len(exact_sets),
            "n_reactions": int(sum(len(s) for s in exact_sets)),
            "n_extra_reactions": int(sum(len(s) - 1 for s in exact_sets)),
            "barrier_spread_kcal_mol": describe(spreads),
            "n_sets_spread_above_1_kcal_mol": int(sum(s > 1.0 for s in spreads)),
        },
        "reverse_pairs": {
            "n_pairs": len(reverse_pairs),
            "n_groups_containing_a_reverse_pair": len(groups_with_reverse),
            "formula_check": {
                "note": ("for each reaction A with a reverse partner B: barrier_B - (barrier_A - dh_A), "
                         "kcal/mol, both orientations"),
                "deviation": describe(formula_dev),
                "abs_deviation": describe(abs_dev),
                "n_abs_deviation_above_1": int((abs_dev > 1.0).sum()),
                "dh_A_plus_dh_B": describe(dh_sum),
            },
        },
        "groups_with_more_than_one_family": {
            "count": len(mixed),
            "groups": mixed_detail,
        },
        "identity_reactions": {
            "note": "reactant key equals product key after removing atom maps and H; kept",
            "count": len(identity),
            "reaction_ids": sorted(identity),
        },
        "ignoring_stereo": {
            "n_groups": int(n_groups_ns),
            "extra_merged_groups": int(n_groups - n_groups_ns),
            "n_exact_duplicate_extra_reactions": int(sum(c - 1 for c in exact_ns.values() if c > 1)),
            "note": "groups are built with stereochemistry; these numbers show what ignoring it would change",
        },
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def type_ids(keys: list[str]) -> dict[str, str]:
    """Type ID per key: T01, T02, ... by decreasing count, ties broken by the key string."""
    counts = Counter(keys)
    order = sorted(counts, key=lambda k: (-counts[k], k))
    width = max(2, len(str(len(order))))
    return {k: f"T{i + 1:0{width}d}" for i, k in enumerate(order)}


def reaction_type_table(fwd: pd.DataFrame) -> pd.DataFrame:
    """One row per type (``fwd`` has family, rxn_type, rxn_type_key; one row per reaction)."""
    n_total = max(len(fwd), 1)
    rows = []
    for (tid, key), g in fwd.groupby(["rxn_type", "rxn_type_key"], sort=True):
        lab = g.loc[g["family"] != NO_FAMILY_LABEL, "family"]
        top, top_n = "", 0
        if len(lab):
            vc = Counter(lab)
            top, top_n = min(vc.items(), key=lambda kv: (-kv[1], kv[0]))
        rows.append({"rxn_type": tid, "rxn_type_key": key, "n_reactions": int(len(g)),
                     "share": round(len(g) / n_total, 6), "n_labelled": int(len(lab)),
                     "top_family": top, "top_family_n": int(top_n)})
    return pd.DataFrame(rows, columns=TYPE_COUNT_COLUMNS).sort_values("rxn_type").reset_index(drop=True)


def stored_key(key: str) -> str:
    return key if key else NO_CHANGE_KEY


def prepare(raw_path: Path, processed_dir: Path, report_path: Path, card_path: Path,
            family_counts_path: Path, checksums_path: Path | None,
            overrides: dict[str, str | None] | None = None, build_reverse: bool = True,
            type_counts_path: Path | None = None) -> dict:
    if type_counts_path is None:
        type_counts_path = Path(family_counts_path).parent / DEFAULT_TYPE_COUNTS.name
    RDLogger.DisableLog("rdApp.*")
    overrides = overrides or {}
    steps = []
    dropped: list[dict] = []

    # ---- step 1: load --------------------------------------------------------
    raw_sha = sha256_file(raw_path)
    raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    cols = resolve_columns(list(raw.columns), overrides)
    reaction_ids, id_source = make_reaction_ids(raw, cols["index"])
    raw_index = raw[cols["index"]].tolist() if cols["index"] else [str(i) for i in range(len(raw))]

    if cols["rxn_smiles"]:
        parts = raw[cols["rxn_smiles"]].str.split(">>", n=1, expand=True)
        rsmi = parts[0].fillna("").tolist()
        psmi = (parts[1] if parts.shape[1] > 1 else pd.Series([""] * len(raw))).fillna("").tolist()
    else:
        rsmi = raw[cols["rsmi"]].tolist()
        psmi = raw[cols["psmi"]].tolist()
    barrier = pd.to_numeric(raw[cols["barrier"]].replace("", np.nan), errors="coerce").to_numpy(float)
    dh = pd.to_numeric(raw[cols["dh"]].replace("", np.nan), errors="coerce").to_numpy(float)
    family_raw = raw[cols["family"]].fillna("").tolist()
    family_hygiene = family_label_hygiene(family_raw)
    family = [f.strip() or NO_FAMILY_LABEL for f in family_raw]
    steps.append({"step": "1_load", "rows_in": len(raw), "rows_out": len(raw), "dropped": {}})

    def drop(i: int, step: str, reason: str, detail: str = "") -> None:
        dropped.append({"raw_index": raw_index[i], "reaction_id": reaction_ids[i],
                        "step": step, "reason": reason, "detail": detail})

    # ---- step 2: parse and value checks ---------------------------------------
    alive = []
    mols: dict[int, tuple[Chem.Mol, Chem.Mol]] = {}
    reasons = Counter()
    for i in range(len(raw)):
        problems = []
        if not str(rsmi[i]).strip() or not str(psmi[i]).strip():
            problems.append("missing_smiles")
        if not math.isfinite(barrier[i]):
            problems.append("nonfinite_barrier")
        if not math.isfinite(dh[i]):
            problems.append("nonfinite_dh")
        rmol = pmol = None
        if "missing_smiles" not in problems:
            rmol, pmol = parse_smiles(rsmi[i]), parse_smiles(psmi[i])
            if rmol is None:
                problems.append("unparsable_reactant_smiles")
            if pmol is None:
                problems.append("unparsable_product_smiles")
        if problems:
            # Parse failures are listed first so they are never hidden by value problems.
            order = ["missing_smiles", "unparsable_reactant_smiles", "unparsable_product_smiles",
                     "nonfinite_barrier", "nonfinite_dh"]
            problems.sort(key=order.index)
            reasons[problems[0]] += 1
            drop(i, "2_parse_and_values", problems[0], ";".join(problems))
        else:
            alive.append(i)
            mols[i] = (rmol, pmol)
    steps.append({"step": "2_parse_and_values", "rows_in": len(raw), "rows_out": len(alive),
                  "dropped": dict(sorted(reasons.items()))})

    # ---- step 3: atom-map checks ----------------------------------------------
    n_in = len(alive)
    reasons = Counter()
    keep = []
    n_h_mapped = 0
    for i in alive:
        reason, h_mapped = map_check(*mols[i])
        n_h_mapped += int(h_mapped)
        if reason:
            reasons[reason] += 1
            drop(i, "3_atom_map", reason)
        else:
            keep.append(i)
    alive = keep
    steps.append({"step": "3_atom_map", "rows_in": n_in, "rows_out": len(alive),
                  "dropped": dict(sorted(reasons.items()))})
    h_mapping = {
        "rows_checked": n_in,
        "rows_with_all_hydrogens_mapped": n_h_mapped,
        "rows_with_unmapped_hydrogens": n_in - n_h_mapped,
        "note": ("rows whose heavy atoms are mapped but whose hydrogens are not (or are implicit) "
                 "are dropped under the reason 'unmapped_hydrogen', because the CGR needs "
                 "explicit mapped hydrogens"),
    }

    # ---- step 4: duplicate groups (nothing dropped) ---------------------------
    rkeys = [unmapped_key(mols[i][0]) for i in alive]
    pkeys = [unmapped_key(mols[i][1]) for i in alive]
    rkeys_ns = [unmapped_key(mols[i][0], stereo=False) for i in alive]
    pkeys_ns = [unmapped_key(mols[i][1], stereo=False) for i in alive]
    group_ids = build_groups(rkeys, pkeys)
    fwd = pd.DataFrame({
        "reaction_id": [reaction_ids[i] for i in alive],
        "group_id": group_ids,
        "family": [family[i] for i in alive],
        "rsmi": [str(rsmi[i]).strip() for i in alive],
        "psmi": [str(psmi[i]).strip() for i in alive],
        "barrier": [float(barrier[i]) for i in alive],
        "dh": [float(dh[i]) for i in alive],
    })
    dup = duplicate_stats(fwd, rkeys, pkeys, rkeys_ns, pkeys_ns)

    # Reaction-type keys (step 7 below reports them; computed here so the rows carry them).
    keys = [reaction_keys(f"{r}>>{p}", BOND_ORDER_MODE) for r, p in zip(fwd["rsmi"], fwd["psmi"])]
    fwd["rxn_type_key"] = [stored_key(k[TYPE_LEVEL]) for k in keys]
    fwd["rxn_change_key"] = [stored_key(k[CHANGE_KEY_LEVEL]) for k in keys]
    tid = type_ids(fwd["rxn_type_key"].tolist())
    fwd["rxn_type"] = fwd["rxn_type_key"].map(tid)
    steps.append({"step": "4_duplicate_groups", "rows_in": len(alive), "rows_out": len(alive),
                  "dropped": {}})

    # ---- step 5: reverse rows -------------------------------------------------
    rev_barrier = fwd["barrier"] - fwd["dh"]
    n_products = fwd["psmi"].str.count(r"\.") + 1
    neg = fwd.loc[rev_barrier < 0, "reaction_id"].tolist()
    low = fwd.loc[rev_barrier < LOW_REVERSE_BARRIER, "reaction_id"].tolist()
    reverse_stats = {
        "built": build_reverse,
        "formula": "barrier_reverse = barrier_forward - dh_forward; dh_reverse = -dh_forward",
        "reverse_barrier_kcal_mol": describe(rev_barrier),
        "n_negative": len(neg),
        "n_below_0.5": len(low),
        "negative_reaction_ids": sorted(neg),
        "below_0.5_reaction_ids": sorted(low),
        "forward_barrier_kcal_mol": describe(fwd["barrier"]),
        "n_forward_negative": int((fwd["barrier"] < 0).sum()),
        "n_products_all": {str(k): int(v) for k, v in sorted(n_products.value_counts().items())},
        "n_products_negative": {str(k): int(v) for k, v in
                                sorted(n_products[rev_barrier < 0].value_counts().items())},
        "families_negative": {str(k): int(v) for k, v in
                              sorted(fwd.loc[rev_barrier < 0, "family"].value_counts().items())},
        "note": "reverse barriers are computed and reported even with --no-reverse; nothing is dropped",
    }
    f_rows = pd.DataFrame({
        "row_id": fwd["reaction_id"] + "_f",
        "reaction_id": fwd["reaction_id"],
        "group_id": fwd["group_id"],
        "direction": "forward",
        "family": fwd["family"],
        "rxn_type": fwd["rxn_type"],
        "rxn_type_key": fwd["rxn_type_key"],
        "rxn_change_key": fwd["rxn_change_key"],
        "rxn_smiles": fwd["rsmi"] + ">>" + fwd["psmi"],
        "barrier": fwd["barrier"],
        "dh": fwd["dh"],
    })
    frames = [f_rows]
    if build_reverse:
        frames.append(pd.DataFrame({
            "row_id": fwd["reaction_id"] + "_r",
            "reaction_id": fwd["reaction_id"],
            "group_id": fwd["group_id"],
            "direction": "reverse",
            "family": fwd["family"],
            "rxn_type": fwd["rxn_type"],
            "rxn_type_key": fwd["rxn_type_key"],
            "rxn_change_key": fwd["rxn_change_key"],
            "rxn_smiles": fwd["psmi"] + ">>" + fwd["rsmi"],
            "barrier": rev_barrier,
            "dh": -fwd["dh"] + 0.0,  # + 0.0 turns -0.0 into 0.0
        }))
    out = pd.concat(frames, ignore_index=True)
    out["_order"] = out["direction"].map({"forward": 0, "reverse": 1})
    out = out.sort_values(["reaction_id", "_order"]).drop(columns="_order").reset_index(drop=True)
    out = out[OUTPUT_COLUMNS]
    steps.append({"step": "5_reverse_rows", "rows_in": len(fwd), "rows_out": len(out),
                  "dropped": {}, "note": "rows_out counts reaction directions"})

    # ---- step 6: family table -------------------------------------------------
    fc = fwd["family"].value_counts().rename_axis("family").reset_index(name="n_reactions")
    fc = fc.sort_values(["n_reactions", "family"], ascending=[False, True]).reset_index(drop=True)
    fc["share"] = (fc["n_reactions"] / max(len(fwd), 1)).round(6)
    steps.append({"step": "6_family_table", "rows_in": len(fwd), "rows_out": len(fwd),
                  "dropped": {}, "n_families": int(len(fc))})

    # ---- step 7: reaction types ------------------------------------------------
    tc = reaction_type_table(fwd)
    big = tc[tc["n_reactions"] >= TYPE_FOLD_MIN_SIZE]
    grp_types = fwd.groupby("group_id")["rxn_type"].nunique()
    grp_change = fwd.groupby("group_id")["rxn_change_key"].nunique()
    reaction_types = {
        "definition": REACTION_TYPE_DEFINITION,
        "bond_order_mode": BOND_ORDER_MODE,
        "bond_order_mode_note": REACTION_TYPE_MODE_NOTE,
        "type_level": TYPE_LEVEL,
        "change_key_level": CHANGE_KEY_LEVEL,
        "no_change_key": NO_CHANGE_KEY,
        "n_reactions_without_bond_change": int((fwd["rxn_type_key"] == NO_CHANGE_KEY).sum()),
        "n_types": int(len(tc)),
        "n_change_keys": int(fwd["rxn_change_key"].nunique()),
        "fold_min_size": TYPE_FOLD_MIN_SIZE,
        "n_types_ge_fold_min_size": int(len(big)),
        "n_reactions_in_types_ge_fold_min_size": int(big["n_reactions"].sum()),
        "share_in_types_ge_fold_min_size": round(float(big["n_reactions"].sum() / max(len(fwd), 1)), 6),
        "n_groups_with_more_than_one_type": int((grp_types > 1).sum()),
        "n_groups_with_more_than_one_change_key": int((grp_change > 1).sum()),
        "caveats": REACTION_TYPE_CAVEATS,
        "counts": [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
                   for r in tc.to_dict("records")],
    }
    steps.append({"step": "7_reaction_types", "rows_in": len(fwd), "rows_out": len(fwd),
                  "dropped": {}, "n_types": int(len(tc))})

    # ---- write outputs --------------------------------------------------------
    processed_dir.mkdir(parents=True, exist_ok=True)
    reactions_path = processed_dir / "reactions.csv"
    dropped_path = processed_dir / "dropped_rows.csv"
    out.to_csv(reactions_path, index=False, float_format="%.6f", lineterminator="\n")
    pd.DataFrame(dropped, columns=["raw_index", "reaction_id", "step", "reason", "detail"]).to_csv(
        dropped_path, index=False, lineterminator="\n")
    family_counts_path.parent.mkdir(parents=True, exist_ok=True)
    fc.to_csv(family_counts_path, index=False, lineterminator="\n")
    type_counts_path.parent.mkdir(parents=True, exist_ok=True)
    tc.to_csv(type_counts_path, index=False, lineterminator="\n")

    checksums = {}
    if checksums_path is not None and Path(checksums_path).exists():
        checksums = json.loads(Path(checksums_path).read_text())
    pinned = checksums.get("files", {}).get(raw_path.name)

    report = {
        "source": {**SOURCE,
                   "version": checksums.get("version"),
                   "doi": checksums.get("doi"),
                   "raw_file": raw_path.name},
        "input": {
            "path": rel(raw_path),
            "sha256": raw_sha,
            "pinned": pinned,
            "sha256_matches_pin": (None if not pinned else pinned.get("sha256") == raw_sha),
            "n_rows": int(len(raw)),
            "columns_found": list(raw.columns),
            "column_mapping": cols,
            "reaction_id_source": id_source,
        },
        "options": {"build_reverse": build_reverse},
        "steps": steps,
        "hydrogen_mapping": h_mapping,
        "dropped_rows": sorted(dropped, key=lambda d: d["reaction_id"]),
        "duplicates": dup,
        "reverse": reverse_stats,
        "column_definitions": [{"column": c, "definition": d} for c, d in COLUMN_DEFINITIONS],
        "energy_basis_note": ENERGY_BASIS_NOTE,
        "families": {
            "n_families": int(len(fc)),
            "n_labelled_families": int((fc["family"] != NO_FAMILY_LABEL).sum()),
            "n_unlabelled_reactions": int((fwd["family"] == NO_FAMILY_LABEL).sum()),
            "label_hygiene": family_hygiene,
            "counts": [{"family": f, "n_reactions": int(n), "share": float(s)}
                       for f, n, s in fc.itertuples(index=False)],
        },
        "reaction_types": reaction_types,
        "output": {
            "reactions_csv": rel(reactions_path),
            "reactions_sha256": sha256_file(reactions_path),
            "n_rows": int(len(out)),
            "n_reactions": int(len(fwd)),
            "dropped_rows_csv": rel(dropped_path),
            "family_counts_csv": rel(family_counts_path),
            "reaction_type_counts_csv": rel(type_counts_path),
        },
        "versions": {
            "python": platform.python_version(),
            "rdkit": rdBase.rdkitVersion,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(render_data_card(report))
    return report


# ---------------------------------------------------------------------------
# Data card
# ---------------------------------------------------------------------------
def _ids(ids: list[str]) -> str:
    if not ids:
        return "none"
    shown = ", ".join(ids[:LIST_LIMIT_CARD])
    more = f" (and {len(ids) - LIST_LIMIT_CARD} more, see prep_report.json)" if len(ids) > LIST_LIMIT_CARD else ""
    return shown + more


def render_data_card(report: dict) -> str:
    src, inp, dup, rev = report["source"], report["input"], report["duplicates"], report["reverse"]
    L = []
    L.append("# Data card: RDB7 barrier heights (processed)")
    L.append("")
    L.append("This file is generated by `baseline/data/prepare.py` from `baseline/data/prep_report.json`. "
             "Do not edit it by hand; rerun the script instead.")
    L.append("")
    L.append("## Source")
    L.append("")
    L.append(f"- Dataset: {src['name']}, Zenodo record {src['zenodo_record']} ({src['url']})")
    L.append(f"- Version: {src.get('version') or 'not recorded'}")
    L.append(f"- DOI: {src.get('doi') or 'not recorded'}")
    L.append(f"- Licence: {src['license']}")
    L.append(f"- Citation: {src['citation']}")
    L.append(f"- Raw file: `{src['raw_file']}`")
    L.append(f"- Scope: {src['scope']}")
    L.append(f"- Level of theory: {src['level_of_theory']}")
    L.append(f"- Units: barrier and reaction enthalpy in {src['units']}")
    m = inp["column_mapping"]
    L.append("- Raw columns used: " + ", ".join(f"{k} = `{v}`" for k, v in m.items() if v))
    L.append(f"- Reaction IDs (`rxnNNNNNN`) come from the {inp['reaction_id_source']}.")
    L.append("")
    L.append("## Column definitions")
    L.append("")
    for c in report.get("column_definitions", []):
        L.append(f"- `{c['column']}`: {c['definition']}")
    L.append("")
    if report.get("energy_basis_note"):
        L.append(report["energy_basis_note"])
        L.append("")
    L.append("## Checksums")
    L.append("")
    L.append(f"- sha256 of the raw file used: `{inp['sha256']}`")
    pin = inp.get("pinned")
    if pin:
        L.append(f"- Pinned in `baseline/data/checksums.json`: md5 `{pin.get('md5')}`, "
                 f"sha256 `{pin.get('sha256')}`, {pin.get('size_bytes')} bytes")
        L.append(f"- Raw file matches the pinned sha256: {'yes' if inp['sha256_matches_pin'] else 'NO'}")
    else:
        L.append("- No pinned checksum for this file in `baseline/data/checksums.json` "
                 "(run `python baseline/data/download.py --pin`).")
    L.append(f"- sha256 of `{report['output']['reactions_csv']}`: `{report['output']['reactions_sha256']}`")
    L.append("")
    L.append("## Coverage")
    L.append("")
    L.append(f"Coverage note: {COVERAGE_NOTE}.")
    L.append("")
    L.append("## Processing steps")
    L.append("")
    L.append("| Step | Rows in | Rows out | Dropped (reason: count) |")
    L.append("|---|---:|---:|---|")
    for s in report["steps"]:
        d = ", ".join(f"{k}: {v}" for k, v in s["dropped"].items()) or "-"
        L.append(f"| {s['step']} | {s['rows_in']} | {s['rows_out']} | {d} |")
    L.append("")
    L.append("Step 5 doubles the rows: every reaction appears once per direction "
             "(`row_id` ending in `_f` or `_r`)" if report["options"]["build_reverse"]
             else "Step 5 was run with `--no-reverse`: only forward rows are written.")
    L.append("")
    L.append("Reasons for dropping a row:")
    L.append("")
    L.append("- `missing_smiles`, `unparsable_reactant_smiles`, `unparsable_product_smiles`: the SMILES is "
             "empty or RDKit cannot parse and sanitise it (parsed with hydrogens kept).")
    L.append("- `nonfinite_barrier`, `nonfinite_dh`: the barrier or enthalpy is missing or not a finite number.")
    L.append("- `unmapped_heavy_atom`: a heavy atom has no atom-map number.")
    L.append("- `duplicate_map_number`: a map number is used twice on one side.")
    L.append("- `unbalanced_atoms`: the (map number, element) pairs or the element counts differ "
             "between reactant and product.")
    L.append("- `unmapped_hydrogen`: heavy atoms are mapped and balanced, but at least one hydrogen "
             "has no map number or is implicit. Dropped because the CGR needs explicit mapped hydrogens; "
             "counted separately so this decision is visible.")
    L.append("")
    L.append("Each dropped row is listed with its raw index in `baseline/data/processed/dropped_rows.csv` "
             "and in `prep_report.json`.")
    if report["dropped_rows"]:
        L.append("")
        L.append("| Reaction ID | Raw index | Step | Reason |")
        L.append("|---|---|---|---|")
        for d in report["dropped_rows"][:LIST_LIMIT_CARD]:
            L.append(f"| {d['reaction_id']} | {d['raw_index']} | {d['step']} | {d['reason']} |")
        if len(report["dropped_rows"]) > LIST_LIMIT_CARD:
            L.append("")
            L.append(f"({len(report['dropped_rows']) - LIST_LIMIT_CARD} more in `prep_report.json`.)")
    h = report["hydrogen_mapping"]
    L.append("")
    L.append(f"Hydrogen mapping: of {h['rows_checked']} rows reaching the atom-map check, "
             f"{h['rows_with_all_hydrogens_mapped']} have every hydrogen as an explicit mapped atom and "
             f"{h['rows_with_unmapped_hydrogens']} do not.")
    L.append("")
    L.append("## Duplicates")
    L.append("")
    L.append("Each side of a reaction is reduced to a canonical SMILES without atom maps and without explicit "
             "hydrogens (fragments sorted, stereochemistry kept). Reactions with the same (reactant, product) "
             "key, or with the keys swapped (a reverse pair), are joined; `group_id` is the connected "
             "component. Nothing is dropped. Distinct transition states for the same reactant and product "
             "are legitimate, so exact duplicates are kept.")
    L.append("")
    ex = dup["exact_duplicates"]
    sp = ex["barrier_spread_kcal_mol"]
    L.append(f"- Reactions: {dup['n_reactions']}; groups: {dup['n_groups']}")
    L.append(f"- Groups with more than one reaction: {dup['n_groups_with_more_than_one_reaction']} "
             f"({dup['n_reactions_in_multi_reaction_groups']} reactions); sizes (size: count): "
             + (", ".join(f"{k}: {v}" for k, v in dup["group_size_histogram"].items()) or "none"))
    L.append(f"- Exact-duplicate sets (same reactant and product key): {ex['n_sets']} "
             f"({ex['n_reactions']} reactions, {ex['n_extra_reactions']} beyond the first of each set)")
    if sp.get("count"):
        L.append(f"- Barrier spread inside exact-duplicate sets (max - min, kcal/mol): min {sp['min']}, "
                 f"median {sp['median']}, max {sp['max']}; sets with spread above 1 kcal/mol: "
                 f"{ex['n_sets_spread_above_1_kcal_mol']}")
    L.append(f"- Reverse pairs (one reaction written in both directions): {dup['reverse_pairs']['n_pairs']}")
    fc_ = dup["reverse_pairs"].get("formula_check")
    if fc_ and fc_["deviation"].get("count"):
        dv, adv = fc_["deviation"], fc_["abs_deviation"]
        L.append(f"  - Check of the reverse formula on these pairs (barrier of B minus (barrier - dh) of A, "
                 f"{dv['count']} comparisons): median {dv['median']}, median absolute {adv['median']}, "
                 f"max absolute {adv['max']} kcal/mol; {fc_['n_abs_deviation_above_1']} above 1 kcal/mol. "
                 f"dh_A + dh_B: median {fc_['dh_A_plus_dh_B']['median']}, max {fc_['dh_A_plus_dh_B']['max']}.")
    mf = dup["groups_with_more_than_one_family"]
    L.append(f"- Groups with more than one family label: {mf['count']}")
    for g in mf["groups"][:LIST_LIMIT_CARD]:
        L.append(f"  - group {g['group_id']}: {', '.join(g['families'])} ({', '.join(g['reaction_ids'])})")
    idr = dup["identity_reactions"]
    L.append(f"- Identity reactions (reactant key equals product key, e.g. degenerate hydrogen shifts; kept): "
             f"{idr['count']}: {_ids(idr['reaction_ids'])}")
    ns = dup["ignoring_stereo"]
    L.append(f"- If stereochemistry were ignored: {ns['n_groups']} groups "
             f"({ns['extra_merged_groups']} fewer), and {ns['n_exact_duplicate_extra_reactions']} "
             "exact-duplicate reactions beyond the first of each set.")
    L.append("")
    L.append("## Reverse reactions")
    L.append("")
    L.append(f"Formula: {rev['formula']} (both in kcal/mol).")
    rb = rev["reverse_barrier_kcal_mol"]
    if rb.get("count"):
        L.append(f"- Reverse barriers: min {rb['min']}, median {rb['median']}, max {rb['max']}")
    L.append(f"- Negative reverse barriers: {rev['n_negative']}: {_ids(rev['negative_reaction_ids'])}")
    L.append(f"- Reverse barriers below {LOW_REVERSE_BARRIER} kcal/mol: {rev['n_below_0.5']}: "
             f"{_ids(rev['below_0.5_reaction_ids'])}")
    L.append(f"- Negative forward barriers: {rev['n_forward_negative']}")
    L.append("- Number of products (all reactions; reactions with a negative reverse barrier): "
             + ", ".join(f"{k}: {v}" for k, v in rev["n_products_all"].items()) + "; "
             + (", ".join(f"{k}: {v}" for k, v in rev["n_products_negative"].items()) or "none"))
    L.append("- Families of the reactions with a negative reverse barrier: "
             + (", ".join(f"{k}: {v}" for k, v in rev["families_negative"].items()) or "none"))
    L.append("- These rows are kept. See 'Column definitions' for the energy basis of the formula.")
    L.append("")
    L.append("## Families")
    L.append("")
    fams = report["families"]
    L.append(f"{fams['n_labelled_families']} RMG family labels plus `{NO_FAMILY_LABEL}` "
             f"({fams['n_unlabelled_reactions']} reactions with an empty family field), counted on "
             f"forward reactions (full table: `{report['output']['family_counts_csv']}`). "
             f"`{NO_FAMILY_LABEL}` is not a family: those reactions are used for training in every "
             "regime and are never a LOFO test fold.")
    hy = fams["label_hygiene"]
    L.append("")
    L.append(f"Label hygiene (raw field): {hy['n_empty']} empty, {hy['n_with_surrounding_whitespace']} "
             f"with leading or trailing whitespace (stripped), {hy['n_distinct_labels']} distinct "
             "non-empty labels, labels differing only in case, '-', '_' or spaces: "
             + ("; ".join(" / ".join(v) for v in hy["possible_variants"]) or "none") + ".")
    L.append("")
    L.append("| Family | Reactions | Share |")
    L.append("|---|---:|---:|")
    for f in fams["counts"]:
        L.append(f"| {f['family']} | {f['n_reactions']} | {f['share']:.4f} |")
    L.append("")
    rt = report.get("reaction_types")
    if rt:
        L.append("## Reaction types")
        L.append("")
        L.append(rt["definition"])
        L.append("")
        L.append(rt["bond_order_mode_note"])
        L.append("")
        L.append(f"- Reaction types (L3): {rt['n_types']}; detailed bond-change keys (L1, "
                 f"`rxn_change_key`): {rt['n_change_keys']}.")
        L.append(f"- Types with at least {rt['fold_min_size']} reactions: "
                 f"{rt['n_types_ge_fold_min_size']}, covering {rt['n_reactions_in_types_ge_fold_min_size']} "
                 f"reactions ({100 * rt['share_in_types_ge_fold_min_size']:.1f} %). These are the "
                 "test folds of the leave-one-type-out regime with the default `loto_min_type_size`.")
        L.append(f"- Reactions without any bond change (key `{rt['no_change_key']}`): "
                 f"{rt['n_reactions_without_bond_change']}.")
        L.append(f"- Duplicate groups whose reactions have different types: "
                 f"{rt['n_groups_with_more_than_one_type']}; different L1 keys: "
                 f"{rt['n_groups_with_more_than_one_change_key']}.")
        L.append("")
        L.append("Caveats:")
        L.append("")
        for c in rt["caveats"]:
            L.append(f"- {c}")
        L.append("")
        L.append(f"Types with at least {rt['fold_min_size']} reactions (all types: "
                 f"`{report['output'].get('reaction_type_counts_csv', 'reaction_type_counts.csv')}`; "
                 "labelled = with an RMG family label):")
        L.append("")
        L.append("| Type | Key | Reactions | Share | Labelled | Most common family |")
        L.append("|---|---|---:|---:|---:|---|")
        for t in rt["counts"]:
            if t["n_reactions"] >= rt["fold_min_size"]:
                top = f"{t['top_family']} ({t['top_family_n']})" if t["top_family"] else "-"
                L.append(f"| {t['rxn_type']} | `{t['rxn_type_key']}` | {t['n_reactions']} | "
                         f"{t['share']:.4f} | {t['n_labelled']} | {top} |")
        L.append("")
    L.append("## Software")
    L.append("")
    L.append(", ".join(f"{k} {v}" for k, v in report["versions"].items()))
    L.append("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="raw CSV (default: %(default)s)")
    ap.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--data-card", type=Path, default=DEFAULT_DATA_CARD)
    ap.add_argument("--family-counts", type=Path, default=DEFAULT_FAMILY_COUNTS)
    ap.add_argument("--type-counts", type=Path, default=None,
                    help=f"reaction-type table (default: next to --family-counts, {DEFAULT_TYPE_COUNTS.name})")
    ap.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    ap.add_argument("--no-reverse", action="store_true", help="write forward rows only")
    for field in RAW_COLUMNS:
        ap.add_argument(f"--col-{field.replace('_', '-')}", dest=f"col_{field}", default=None,
                        help=f"raw column for '{field}' (default: auto-detect from {', '.join(RAW_COLUMNS[field])})")
    args = ap.parse_args(argv)
    if not args.raw.exists():
        print(f"prepare.py: raw file {args.raw} not found; run baseline/data/download.py first.",
              file=sys.stderr)
        return 1
    overrides = {f: getattr(args, f"col_{f}") for f in RAW_COLUMNS}
    report = prepare(args.raw, args.processed_dir, args.report, args.data_card,
                     args.family_counts, args.checksums, overrides, build_reverse=not args.no_reverse,
                     type_counts_path=args.type_counts)
    for s in report["steps"]:
        print(f"{s['step']:<22} in {s['rows_in']:>6}  out {s['rows_out']:>6}  dropped {s['dropped'] or '-'}")
    print(f"wrote {report['output']['reactions_csv']} ({report['output']['n_rows']} rows, "
          f"{report['output']['n_reactions']} reactions)")
    print(f"wrote {rel(args.report)} and {rel(args.data_card)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

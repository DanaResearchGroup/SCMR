"""Group reactions by the bonds that change, as a basis for a leave-one-reaction-type-out split.

Run from the repository root:

    python baseline/analysis/bond_change_groups.py
    python baseline/analysis/bond_change_groups.py --default-mode kekule

For every reaction the bond changes are read from the atom maps: both sides are parsed with
RDKit keeping the explicit, mapped hydrogens, every bond is identified by the pair of map
numbers of its atoms, and a bond counts as changed if it exists on one side only or exists on
both sides with a different bond order (order 0 = no bond).

Bond orders are computed in three modes:

* ``aromatic``: RDKit bond orders after sanitisation (aromatic bonds have order 1.5);
* ``kekule``: after ``Chem.Kekulize(mol, clearAromaticFlags=True)`` on each side separately;
* ``kekule_min`` (default): Kekule orders, but over all Kekule structures of the two sides the
  pair with the fewest bond changes is used (ties broken by the smallest L1 key). This removes
  the dependence on which Kekule structure RDKit picks for each side.

Three reaction-type keys are derived from the list of changes (each key is a sorted multiset
rendered as a string, parts joined by spaces):

* L1 ``detailed``: ``<elemA>-<elemB>:<order before>><order after>`` per changed bond,
  elements sorted alphabetically, e.g. ``C-H:1>0 C-O:2>1 H-O:0>1``.
* L2 ``typed``: ``<elemA>-<elemB>:<formed|broken|up|down>`` per changed bond.
* L3 ``counts``: element identity is dropped except for hydrogen. Changes are split into
  three classes by the atoms involved, ``XX`` (heavy-heavy), ``XH`` (heavy-hydrogen) and
  ``HH`` (hydrogen-hydrogen), and within each class counted as ``b`` (broken), ``f`` (formed)
  and ``c`` (order changed, up or down). Classes with no change are left out, e.g.
  ``XH:b1f1 XX:b0f0c2``.

Every key is direction-invariant: the key of the reverse reaction is built by swapping
before/after (formed<->broken, up<->down) and the lexicographically smaller of the two strings
is used, so a reaction and its reverse always get the same key.

Outputs are written to ``baseline/results/bond_change/``:

* ``reaction_types.csv``: one row per reaction (forward row) with its keys;
* ``type_counts_<level>.csv``: one row per key per level;
* ``summary.json`` and ``SUMMARY.md``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DEFAULT_DATA = Path("baseline/data/processed/reactions.csv")
DEFAULT_OUT = Path("baseline/results/bond_change")
NO_FAMILY_LABEL = "unlabelled"  # set by baseline/data/prepare.py; not a family
MODES = ("aromatic", "kekule", "kekule_min")
LEVELS = ("L1", "L2", "L3")
LEVEL_NAMES = {"L1": "detailed", "L2": "typed", "L3": "counts"}
SIZE_THRESHOLDS = (50, 100, 200, 500)
TOP_N = 25
BARRIER_TOP_N = 15
FOLD_MIN_SIZE = 100
MODE_REASONS = {
    "aromatic": (
        "Aromatic orders are deterministic and leave unchanged aromatic rings unchanged, but "
        "forming or destroying an aromatic ring marks every ring bond as changed (1.5 vs 1 or 2)."
    ),
    "kekule": (
        "RDKit's Kekule structure of each side, chosen independently; not unique, so unchanged "
        "aromatic rings can show spurious changes and formed or destroyed rings depend on an "
        "arbitrary choice."
    ),
    "kekule_min": (
        "Kekule bond orders, so a formed or destroyed aromatic ring shows only the bonds that "
        "actually change order between Kekule structures; the Kekule structure of each side is "
        "chosen to minimise the number of changes (ties broken by the smallest L1 key), which "
        "makes the choice deterministic and removes spurious changes in unchanged rings."
    ),
}


# --------------------------------------------------------------------------------------------
# Parsing and bond changes
# --------------------------------------------------------------------------------------------
def parse_side(smiles: str, kekulize: bool) -> Chem.Mol:
    """Parse one side of a reaction SMILES, keeping explicit hydrogens."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    if kekulize:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def bond_table(mol: Chem.Mol) -> tuple[dict[frozenset, float], dict[int, str]]:
    """Map {frozenset(mapA, mapB): bond order} and {map number: element symbol}."""
    elements = {}
    for atom in mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m == 0:
            raise ValueError("unmapped atom in reaction SMILES")
        if m in elements:
            raise ValueError(f"duplicate atom map number {m}")
        elements[m] = atom.GetSymbol()
    bonds = {}
    for bond in mol.GetBonds():
        a = bond.GetBeginAtom().GetAtomMapNum()
        b = bond.GetEndAtom().GetAtomMapNum()
        bonds[frozenset((a, b))] = bond.GetBondTypeAsDouble()
    return bonds, elements


def kekule_forms(mol: Chem.Mol, max_forms: int = 256) -> list[dict[frozenset, float]]:
    """All Kekule bond tables of a sanitised (aromatic) molecule.

    The atoms that carry an aromatic double bond in RDKit's own Kekule structure are kept
    fixed; every perfect matching of these atoms over the aromatic bonds gives one Kekule
    structure. Non-aromatic bonds keep their order. Returns RDKit's structure first.
    """
    base, _ = bond_table(Chem.Mol(mol))
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    kek_bonds, _ = bond_table(kek)
    arom = [k for k, v in base.items() if v == 1.5]
    if not arom:
        return [kek_bonds]
    covered = sorted({m for k in arom if kek_bonds[k] == 2.0 for m in k})
    nbrs: dict[int, list[int]] = {m: [] for m in covered}
    for k in arom:
        a, b = tuple(k)
        if a in nbrs and b in nbrs:
            nbrs[a].append(b)
            nbrs[b].append(a)
    forms: list[dict[frozenset, float]] = [kek_bonds]
    seen = {frozenset(k for k in arom if kek_bonds[k] == 2.0)}

    def rec(free: set[int], chosen: list[frozenset]) -> None:
        if len(forms) >= max_forms:
            return
        if not free:
            dbl = frozenset(chosen)
            if dbl not in seen:
                seen.add(dbl)
                form = dict(kek_bonds)
                for k in arom:
                    form[k] = 2.0 if k in dbl else 1.0
                forms.append(form)
            return
        a = min(free)
        for b in nbrs[a]:
            if b in free:
                rec(free - {a, b}, chosen + [frozenset((a, b))])

    rec(set(covered), [])
    return forms


def _diff(rb, pb, elements) -> list[tuple[str, str, float, float]]:
    changes = []
    for pair in set(rb) | set(pb):
        before, after = rb.get(pair, 0.0), pb.get(pair, 0.0)
        if before != after:
            ea, eb = sorted(elements[m] for m in pair)
            changes.append((ea, eb, before, after))
    return changes


def bond_tables(rxn_smiles: str, mode: str = "aromatic"):
    """(reactant bonds, product bonds, elements) for one reaction in the given mode.

    ``mode`` is one of ``aromatic`` (RDKit aromatic orders, 1.5), ``kekule`` (RDKit's Kekule
    structure of each side, chosen independently) or ``kekule_min`` (over all Kekule
    structures of both sides, the pair with the fewest bond changes; ties broken by the
    smallest L1 key).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    reac, prod = rxn_smiles.split(">>")
    r_mol = parse_side(reac, mode == "kekule")
    p_mol = parse_side(prod, mode == "kekule")
    rb, re_ = bond_table(r_mol)
    pb, pe = bond_table(p_mol)
    if re_ != pe:
        raise ValueError("reactant and product atom maps or elements differ")
    if mode != "kekule_min":
        return rb, pb, re_
    best = None
    p_forms = kekule_forms(p_mol)
    for rf in kekule_forms(r_mol):
        for pf in p_forms:
            ch = _diff(rf, pf, re_)
            score = (len(ch), keys_from_changes(ch)["L1"])
            if best is None or score < best[0]:
                best = (score, rf, pf)
    return best[1], best[2], re_


def bond_changes(rxn_smiles: str, mode: str = "aromatic") -> list[tuple[str, str, float, float]]:
    """List of (elemA, elemB, order before, order after) for every changed bond.

    elemA <= elemB alphabetically; order 0 means no bond. See ``bond_tables`` for ``mode``.
    """
    return _diff(*bond_tables(rxn_smiles, mode))


def _fmt_order(x: float) -> str:
    return f"{x:g}"


def _change_type(before: float, after: float) -> str:
    if before == 0:
        return "formed"
    if after == 0:
        return "broken"
    return "up" if after > before else "down"


def _l1(changes) -> str:
    return " ".join(sorted(f"{a}-{b}:{_fmt_order(x)}>{_fmt_order(y)}" for a, b, x, y in changes))


def _l2(changes) -> str:
    return " ".join(sorted(f"{a}-{b}:{_change_type(x, y)}" for a, b, x, y in changes))


def _l3(changes) -> str:
    counts: dict[str, Counter] = {}
    for a, b, x, y in changes:
        n_h = (a == "H") + (b == "H")
        cls = {0: "XX", 1: "XH", 2: "HH"}[n_h]
        kind = {"formed": "f", "broken": "b"}.get(_change_type(x, y), "c")
        counts.setdefault(cls, Counter())[kind] += 1
    parts = []
    for cls in sorted(counts):
        c = counts[cls]
        s = f"{cls}:b{c['b']}f{c['f']}"
        if c["c"]:
            s += f"c{c['c']}"
        parts.append(s)
    return " ".join(parts)


KEY_FUNCS = {"L1": _l1, "L2": _l2, "L3": _l3}


def keys_from_changes(changes) -> dict[str, str]:
    """Direction-invariant keys for all levels (minimum over the two directions)."""
    reverse = [(a, b, y, x) for a, b, x, y in changes]
    return {lvl: min(f(changes), f(reverse)) for lvl, f in KEY_FUNCS.items()}


def reaction_keys(rxn_smiles: str, mode: str = "aromatic") -> dict[str, str]:
    return keys_from_changes(bond_changes(rxn_smiles, mode))


def spurious_kekule_changes(rxn_smiles: str, mode: str = "kekule") -> int:
    """Number of bonds aromatic on both sides whose Kekule orders differ between the sides.

    In ``kekule`` mode some of these are artefacts of RDKit choosing a Kekule structure for
    each side independently; in ``kekule_min`` mode they are the minimum needed (for example
    when a hydrogen moves between atoms of an aromatic ring).
    """
    ra, pa, _ = bond_tables(rxn_smiles, "aromatic")
    rk, pk, _ = bond_tables(rxn_smiles, mode)
    return sum(
        1 for pair in set(ra) & set(pa)
        if ra[pair] == 1.5 and pa[pair] == 1.5 and rk[pair] != pk[pair]
    )


def side_info(rxn_smiles: str) -> dict:
    reac, prod = rxn_smiles.split(">>")
    r, p = parse_side(reac, False), parse_side(prod, False)
    charged = [any(a.GetFormalCharge() != 0 for a in m.GetAtoms()) for m in (r, p)]
    aromatic = [any(b.GetIsAromatic() for b in m.GetBonds()) for m in (r, p)]
    charge = [{a.GetAtomMapNum(): a.GetFormalCharge() for a in m.GetAtoms()} for m in (r, p)]
    return {
        "charge_change": charge[0] != charge[1],
        "n_kekule_forms_reactant": len(kekule_forms(r)),
        "n_kekule_forms_product": len(kekule_forms(p)),
        "n_reactants": len(Chem.GetMolFrags(r)),
        "n_products": len(Chem.GetMolFrags(p)),
        "charged_reactant": charged[0],
        "charged_product": charged[1],
        "aromatic_reactant": aromatic[0],
        "aromatic_product": aromatic[1],
    }


# --------------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------------
def compute_types(df: pd.DataFrame) -> pd.DataFrame:
    """Keys in both modes for every row (forward and reverse)."""
    rows = []
    for rec in df.itertuples(index=False):
        out = {"row_id": rec.row_id}
        for mode in MODES:
            changes = bond_changes(rec.rxn_smiles, mode)
            for lvl, key in keys_from_changes(changes).items():
                out[f"{mode}_{lvl}"] = key
            out[f"{mode}_n_changes"] = len(changes)
        if rec.direction == "forward":
            out.update(side_info(rec.rxn_smiles))
            for mode in ("kekule", "kekule_min"):
                out[f"n_spurious_{mode}"] = spurious_kekule_changes(rec.rxn_smiles, mode)
        rows.append(out)
    return pd.DataFrame(rows)


def type_counts(rt: pd.DataFrame, col: str) -> pd.DataFrame:
    n_total = len(rt)
    rows = []
    for key, g in rt.groupby(col, sort=False):
        lab = g.loc[g["family"] != NO_FAMILY_LABEL, "family"]
        top_fam, top_n = ("", 0)
        if len(lab):
            vc = lab.value_counts()
            top_fam, top_n = vc.index[0], int(vc.iloc[0])
        rows.append({
            "key": key,
            "n_reactions": len(g),
            "n_labelled": len(lab),
            "top_family": top_fam,
            "top_family_n": top_n,
            "barrier_mean": g["barrier"].mean(),
            "barrier_std": g["barrier"].std(ddof=1) if len(g) > 1 else np.nan,
        })
    tc = pd.DataFrame(rows).sort_values(["n_reactions", "key"], ascending=[False, True])
    tc.insert(2, "share", tc["n_reactions"] / n_total)
    tc.insert(3, "cumulative_share", tc["share"].cumsum())
    tc["purity"] = np.where(tc["n_labelled"] > 0, tc["top_family_n"] / tc["n_labelled"].clip(lower=1), np.nan)
    return tc.reset_index(drop=True)


def size_stats(tc: pd.DataFrame, n_total: int) -> dict:
    n = tc["n_reactions"]
    out = {
        "n_keys": len(tc),
        "max": int(n.max()),
        "median": float(n.median()),
        "n_singletons": int((n == 1).sum()),
        "singleton_share": float((n == 1).sum() / n_total),
    }
    for t in SIZE_THRESHOLDS:
        out[f"n_keys_ge_{t}"] = int((n >= t).sum())
        out[f"share_in_keys_ge_{t}"] = float(n[n >= t].sum() / n_total)
    return out


def family_agreement(rt: pd.DataFrame, col: str) -> list[dict]:
    lab = rt[rt["family"] != NO_FAMILY_LABEL]
    unl = rt[rt["family"] == NO_FAMILY_LABEL]
    unl_counts = unl[col].value_counts()
    all_counts = rt[col].value_counts()
    rows = []
    for fam, g in lab.groupby("family"):
        vc = g[col].value_counts()
        keys = set(vc.index)
        top_key = vc.index[0]
        rows.append({
            "family": fam,
            "n": len(g),
            "n_keys": len(vc),
            "largest_key": top_key,
            "share_in_largest_key": float(vc.iloc[0] / len(g)),
            "n_unlabelled_sharing_any_key": int(unl_counts.reindex(list(keys)).fillna(0).sum()),
            "n_unlabelled_in_largest_key": int(unl_counts.get(top_key, 0)),
            "n_other_labelled_sharing_any_key": int(
                ((lab["family"] != fam) & lab[col].isin(keys)).sum()
            ),
            "n_total_in_its_keys": int(all_counts.reindex(list(keys)).sum()),
        })
    return sorted(rows, key=lambda r: -r["n"])


def fold_proposal(tc: pd.DataFrame, n_total: int, min_size: int) -> dict:
    folds = tc[tc["n_reactions"] >= min_size]
    return {
        "min_size": min_size,
        "n_folds": len(folds),
        "tested_share": float(folds["n_reactions"].sum() / n_total),
        "never_tested_share": float(1 - folds["n_reactions"].sum() / n_total),
        "folds": [
            {"key": r.key, "n": int(r.n_reactions), "share": float(r.share)}
            for r in folds.itertuples(index=False)
        ],
    }


def group_consistency(df: pd.DataFrame, keys: pd.DataFrame, col: str) -> dict:
    m = df[["row_id", "reaction_id", "group_id", "direction"]].merge(keys[["row_id", col]], on="row_id")
    per_rxn = m.groupby("reaction_id")[col].nunique()
    per_grp = m.groupby("group_id")[col].nunique()
    return {
        "reactions_with_forward_reverse_mismatch": int((per_rxn > 1).sum()),
        "groups_with_multiple_reactions": int((m.groupby("group_id")["reaction_id"].nunique() > 1).sum()),
        "groups_with_different_keys": int((per_grp > 1).sum()),
        "groups_with_different_keys_ids": [int(g) for g in per_grp[per_grp > 1].index[:50]],
    }


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------
def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else format(v, floatfmt))
            else:
                cells.append(f"`{v}`" if isinstance(v, str) and (":" in v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary_md(path: Path, summary: dict, tcs: dict[str, pd.DataFrame], agree: dict) -> None:
    d = summary["default_mode"]
    L = []
    L.append("# Reaction types from bond changes\n")
    L.append("Generated by `baseline/analysis/bond_change_groups.py`. One row per reaction "
             f"(forward direction); {summary['n_reactions']} reactions, "
             f"{summary['n_labelled']} with an RMG family label.\n")
    L.append(f"Default bond-order mode: **{d}**. {summary['default_mode_reason']}\n")
    L.append("Key levels: L1 = element pair and bond orders before/after; L2 = element pair and "
             "formed/broken/up/down; L3 = counts of broken (b), formed (f) and order-changed (c) "
             "bonds per class XX (heavy-heavy), XH (heavy-H), HH (H-H). All keys are "
             "direction-invariant.\n")

    L.append("## Bond-order modes: aromatic vs Kekule\n")
    ak = summary["mode_comparison"]
    L.append("Modes: `aromatic` = RDKit aromatic orders (1.5); `kekule` = RDKit's Kekule structure "
             "of each side, chosen independently; `kekule_min` = over all Kekule structures of both "
             "sides, the pair with the fewest bond changes.\n")
    L.append(_md_table(pd.DataFrame([
        {"level": lvl,
         **{f"keys_{m}": summary["levels"][m][lvl]["n_keys"] for m in MODES},
         **{f"keys>=100_{m}": summary["levels"][m][lvl]["n_keys_ge_100"] for m in MODES},
         **{f"diff_{pair}": ak["n_different_key"][pair][lvl] for pair in ak["n_different_key"]}}
        for lvl in LEVELS])))
    L.append("")
    L.append("`diff_A_vs_B` = number of reactions whose key differs between modes A and B.\n")
    L.append(f"- Reactions with an aromatic bond on either side: {ak['n_with_aromatic_bond']}; "
             f"aromatic on reactant side only: {ak['n_aromatic_reactant_only']}, product side only: "
             f"{ak['n_aromatic_product_only']}, both sides: {ak['n_aromatic_both']}.")
    ex = ak["kekule_extra_changes"]
    L.append(f"- Non-uniqueness of Kekule structures: RDKit's independent choice (`kekule`) gives "
             f"more bond changes than the minimum (`kekule_min`) in {ex['n_reactions']} reactions "
             f"({ex['n_bonds']} extra changed bonds in total); these extra changes are artefacts.")
    for m in ("kekule", "kekule_min"):
        v = ak["aromatic_both_sides_order_differs"][m]
        L.append(f"- Bonds aromatic on both sides whose Kekule order differs between the sides, mode "
                 f"`{m}`: {v['n_reactions']} reactions, {v['n_bonds']} bonds. In `kekule_min` these "
                 "are unavoidable (e.g. a hydrogen moving between ring atoms of an aromatic ring "
                 "shifts the Kekule pattern), and invisible in `aromatic` mode.")
    L.append(f"- Reactions with more than one Kekule structure on a side that is aromatic on that "
             f"side only (ring formed or destroyed; the `kekule` key then depends on an arbitrary "
             f"choice): {ak['n_one_sided_with_several_forms']}.")
    c = summary["charges"]
    L.append(f"- Reactions with a formal charge on either side: {c['n_any_charge']} "
             f"(reactant {c['n_charged_reactant']}, product {c['n_charged_product']}, both "
             f"{c['n_charged_both']}); with a formal charge that differs between the sides on "
             f"some mapped atom: {c['n_charge_changes']}. Charge-separated resonance forms are "
             "not normalised.\n")

    L.append(f"## Key size distribution ({d} mode)\n")
    rows = []
    for lvl in LEVELS:
        s = summary["levels"][d][lvl]
        r = {"level": lvl, "n_keys": s["n_keys"], "max": s["max"], "median": s["median"]}
        for t in SIZE_THRESHOLDS:
            r[f">={t} keys"] = s[f"n_keys_ge_{t}"]
            r[f">={t} share"] = s[f"share_in_keys_ge_{t}"]
        r["singletons"] = s["n_singletons"]
        r["singleton share"] = s["singleton_share"]
        rows.append(r)
    L.append(_md_table(pd.DataFrame(rows)))
    L.append("")

    for lvl in LEVELS:
        L.append(f"## Top {TOP_N} keys, {lvl} ({LEVEL_NAMES[lvl]})\n")
        t = tcs[lvl].head(TOP_N)[["key", "n_reactions", "share", "cumulative_share", "n_labelled",
                                  "top_family", "top_family_n"]]
        L.append(_md_table(t))
        L.append("")

    for lvl in LEVELS:
        L.append(f"## RMG families vs {lvl} keys\n")
        a = pd.DataFrame(agree[lvl])[["family", "n", "n_keys", "share_in_largest_key",
                                      "n_unlabelled_in_largest_key", "n_unlabelled_sharing_any_key",
                                      "n_other_labelled_sharing_any_key"]]
        L.append(_md_table(a))
        L.append("")
        t = tcs[lvl]
        t = t[t["n_labelled"] >= 10][["key", "n_reactions", "n_labelled", "top_family", "purity"]]
        L.append(f"Purity of keys with at least 10 labelled reactions ({lvl}):\n")
        L.append(_md_table(t.head(30)))
        L.append("")

    L.append(f"## Unlabelled reactions over keys ({d} mode)\n")
    L.append(_md_table(pd.DataFrame([
        {"level": lvl, **summary["unlabelled"][lvl]} for lvl in LEVELS])))
    L.append("")

    L.append(f"## Forward barrier per key, largest {BARRIER_TOP_N} keys ({d} mode, kcal/mol)\n")
    for lvl in LEVELS:
        L.append(f"{lvl}:\n")
        t = tcs[lvl].head(BARRIER_TOP_N)[["key", "n_reactions", "barrier_mean", "barrier_std"]]
        L.append(_md_table(t, ".1f"))
        L.append("")
    L.append(f"All reactions: mean {summary['barrier_all']['mean']:.1f}, "
             f"std {summary['barrier_all']['std']:.1f}.\n")

    L.append("## Duplicate groups\n")
    L.append(_md_table(pd.DataFrame([
        {"level": lvl, **{k: v for k, v in summary["groups"][lvl].items() if not k.endswith("_ids")}}
        for lvl in LEVELS])))
    L.append("")

    L.append(f"## Candidate leave-one-type-out folds (keys with at least {FOLD_MIN_SIZE} reactions)\n")
    L.append("Each key with at least this many reactions would be one test fold; all smaller keys "
             "would always stay in training and are never tested.\n")
    L.append(_md_table(pd.DataFrame([
        {"level": lvl, "n_folds": summary["folds"][lvl]["n_folds"],
         "tested_share": summary["folds"][lvl]["tested_share"],
         "never_tested_share": summary["folds"][lvl]["never_tested_share"]} for lvl in LEVELS])))
    L.append("")
    for lvl in LEVELS:
        L.append(f"Folds, {lvl}:\n")
        L.append(_md_table(pd.DataFrame(summary["folds"][lvl]["folds"])))
        L.append("")
    path.write_text("\n".join(L))


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--default-mode", choices=MODES, default="kekule_min",
                    help="bond-order mode used for the main outputs (default: kekule_min)")
    ap.add_argument("--with-other-modes", action="store_true",
                    help="also write the keys of the non-default modes to reaction_types.csv")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.data, keep_default_na=False)
    keys = compute_types(df)
    fwd = df[df["direction"] == "forward"].merge(keys, on="row_id", how="left")
    for col in ("aromatic_reactant", "aromatic_product", "charged_reactant", "charged_product",
                "charge_change"):
        fwd[col] = fwd[col].astype(bool)
    n_total = len(fwd)
    d = args.default_mode
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rt = pd.DataFrame({
        "reaction_id": fwd["reaction_id"],
        "family": fwd["family"],
        "n_reactants": fwd["n_reactants"].astype(int),
        "n_products": fwd["n_products"].astype(int),
        "key_L1": fwd[f"{d}_L1"],
        "key_L2": fwd[f"{d}_L2"],
        "key_L3": fwd[f"{d}_L3"],
        "n_bond_changes": fwd[f"{d}_n_changes"].astype(int),
        "barrier": fwd["barrier"],
    })
    for other in MODES:
        if other != d and args.with_other_modes:
            for lvl in LEVELS:
                rt[f"key_{lvl}_{other}"] = fwd[f"{other}_{lvl}"]
    rt.drop(columns="barrier").to_csv(args.out_dir / "reaction_types.csv", index=False)

    summary: dict = {
        "data": str(args.data),
        "n_reactions": n_total,
        "n_labelled": int((rt["family"] != NO_FAMILY_LABEL).sum()),
        "default_mode": d,
        "default_mode_reason": MODE_REASONS[d],
        "levels": {},
    }
    tcs_by_mode = {}
    for mode in MODES:
        summary["levels"][mode] = {}
        tcs_by_mode[mode] = {}
        for lvl in LEVELS:
            tmp = rt[["family", "barrier"]].assign(k=fwd[f"{mode}_{lvl}"])
            tc = type_counts(tmp, "k")
            tcs_by_mode[mode][lvl] = tc
            summary["levels"][mode][lvl] = size_stats(tc, n_total)
    tcs = tcs_by_mode[d]
    for lvl in LEVELS:
        tcs[lvl][["key", "n_reactions", "share", "cumulative_share", "n_labelled", "top_family",
                  "top_family_n", "purity", "barrier_mean", "barrier_std"]].to_csv(
            args.out_dir / f"type_counts_{lvl}.csv", index=False)

    ar, ap_ = fwd["aromatic_reactant"], fwd["aromatic_product"]
    one_sided = ((ar & ~ap_) & (fwd["n_kekule_forms_reactant"] > 1)) | (
        (~ar & ap_) & (fwd["n_kekule_forms_product"] > 1))
    summary["mode_comparison"] = {
        "n_different_key": {
            f"{m1}_vs_{m2}": {lvl: int((fwd[f"{m1}_{lvl}"] != fwd[f"{m2}_{lvl}"]).sum())
                              for lvl in LEVELS}
            for m1, m2 in (("aromatic", "kekule"), ("aromatic", "kekule_min"),
                           ("kekule", "kekule_min"))
        },
        "n_with_aromatic_bond": int((ar | ap_).sum()),
        "n_aromatic_reactant_only": int((ar & ~ap_).sum()),
        "n_aromatic_product_only": int((~ar & ap_).sum()),
        "n_aromatic_both": int((ar & ap_).sum()),
        "n_one_sided_with_several_forms": int(one_sided.sum()),
        "aromatic_both_sides_order_differs": {
            m: {"n_reactions": int((fwd[f"n_spurious_{m}"] > 0).sum()),
                "n_bonds": int(fwd[f"n_spurious_{m}"].sum())}
            for m in ("kekule", "kekule_min")
        },
        "kekule_extra_changes": {
            "n_reactions": int((fwd["kekule_n_changes"] > fwd["kekule_min_n_changes"]).sum()),
            "n_bonds": int((fwd["kekule_n_changes"] - fwd["kekule_min_n_changes"]).sum()),
        },
    }
    cr, cp = fwd["charged_reactant"], fwd["charged_product"]
    summary["charges"] = {
        "n_any_charge": int((cr | cp).sum()),
        "n_charged_reactant": int(cr.sum()),
        "n_charged_product": int(cp.sum()),
        "n_charged_both": int((cr & cp).sum()),
        "n_charge_changes": int(fwd["charge_change"].sum()),
    }
    agree = {lvl: family_agreement(rt, f"key_{lvl}") for lvl in LEVELS}
    summary["family_agreement"] = agree
    unl = rt[rt["family"] == NO_FAMILY_LABEL]
    lab_keys = {lvl: set(rt.loc[rt["family"] != NO_FAMILY_LABEL, f"key_{lvl}"]) for lvl in LEVELS}
    summary["unlabelled"] = {}
    for lvl in LEVELS:
        vc = unl[f"key_{lvl}"].value_counts()
        in_lab = unl[f"key_{lvl}"].isin(lab_keys[lvl])
        summary["unlabelled"][lvl] = {
            "n": len(unl),
            "n_keys": len(vc),
            "n_keys_unlabelled_only": len(set(vc.index) - lab_keys[lvl]),
            "n_in_keys_with_a_labelled_reaction": int(in_lab.sum()),
            "share_in_keys_with_a_labelled_reaction": float(in_lab.mean()),
        }
    summary["barrier_all"] = {"mean": float(rt["barrier"].mean()), "std": float(rt["barrier"].std())}
    summary["groups"] = {lvl: group_consistency(df, keys, f"{d}_{lvl}") for lvl in LEVELS}
    summary["folds"] = {lvl: fold_proposal(tcs[lvl], n_total, FOLD_MIN_SIZE) for lvl in LEVELS}

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_summary_md(args.out_dir / "SUMMARY.md", summary, tcs, agree)
    print(f"wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

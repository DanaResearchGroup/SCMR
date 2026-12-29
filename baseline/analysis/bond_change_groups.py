"""Group reactions by the bonds that change, as a basis for a leave-one-reaction-type-out split.

Run from the repository root:

    python baseline/analysis/bond_change_groups.py
    python baseline/analysis/bond_change_groups.py --default-mode kekule

The bond changes and the keys are computed by ``common/data/bond_changes.py`` (see its
docstring for the definitions). Bond orders are read in three modes (``aromatic``, ``kekule``,
``kekule_min``; default ``kekule_min``) and three key levels are derived: L1 ``detailed``
(element pair and bond orders before/after), L2 ``typed`` (element pair and
formed/broken/up/down) and L3 ``counts`` (counts of broken, formed and order-changed bonds in the
classes heavy-heavy, heavy-H and H-H). Every key is direction-invariant.

Outputs are written to ``baseline/results/bond_change/``:

* ``reaction_types.csv``: one row per reaction (forward row) with its keys;
* ``type_counts_<level>.csv``: one row per key per level;
* ``summary.json`` and ``SUMMARY.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common" / "data"))
from bond_changes import (  # noqa: E402,F401  (re-exported for tests and interactive use)
    KEY_FUNCS,
    LEVEL_NAMES,
    LEVELS,
    MODES,
    bond_changes,
    bond_table,
    bond_tables,
    keys_from_changes,
    kekule_forms,
    parse_side,
    reaction_keys,
    side_info,
    spurious_kekule_changes,
)

RDLogger.DisableLog("rdApp.*")

DEFAULT_DATA = Path("common/data/processed/reactions.csv")
DEFAULT_OUT = Path("baseline/results/bond_change")
NO_FAMILY_LABEL = "unlabelled"  # set by common/data/prepare.py; not a family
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

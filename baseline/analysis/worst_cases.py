"""What the worst left-out folds and the worst test reactions have in common.

Run from the repository root (after the CGR and mean-baseline runs exist):

    python baseline/analysis/worst_cases.py

Reads the run folders (``baseline/runs``), the processed reactions
(``common/data/processed/reactions.csv``) and the split files (``common/splits``), and
writes to ``baseline/results/worst_cases/``:

* ``loto_folds.csv``, ``lofo_folds.csv``: one row per left-out fold with its errors (CGR, mean
  barrier, signed, by direction, in distribution) and simple properties of the fold (barrier
  shift from the training mean, bond changes, products, rings, charges, size, similarity of
  the type to the types left in training);
* ``loto_correlations.csv``: Spearman rank correlation of the LOTO fold MAE with each
  property, with n and a permutation p-value;
* ``direction_breakdown.csv``: per fold and direction, the reference and predicted barriers
  and the signed error;
* ``worst_rows.csv``: the 20 worst test rows of the LOTO and random regimes with traits, and
  ``worst_rows_traits.csv``: how often each trait occurs among them and among all test rows;
* ``run_budget.csv``: best epoch and late training/validation loss of every CGR run;
* ``SUMMARY.md``: generated summary of the above (no hand-written text).

Definitions:

* Errors are signed as predicted minus reference (positive = over-prediction), in kcal/mol, on
  test rows. A fold's CGR value is the mean over its seeds.
* In-distribution MAE of a fold: the MAE of the random-split CGR models on the rows of that
  fold's reactions that were in some random-split test set (each row averaged over the random
  runs that tested it); ``id_rows`` gives the number of rows.
* Training mean of a fold: the constant predicted by the mean-barrier model of that split
  (the mean of its training rows); the barrier shift is the fold's mean reference barrier
  minus the training mean.
* Bond-change counts are those of the fold's L3 key (``rxn_type_key``): the number of
  broken, formed and order-changed bonds. "H transfer" means the key has a heavy-atom-H or
  H-H change.
* Neighbouring types: two L3 keys are neighbours if their count vectors differ by one in one
  entry (direction-invariant: the comparison is also made with broken and formed swapped).
  ``n_neighbour_reactions`` counts the reactions of all other types within that distance (all
  of them are in the training or validation pool of a LOTO split).
* Reaction traits, from the atom-mapped SMILES of each row (the row's own direction):
  heavy atoms, number of product fragments, a formal charge on the product side, a formal
  charge on either side, change in the number of rings (SSSR), whether a bond that is
  formed or broken lies in a ring on the side where it exists, and whether the reactant or
  the product side has a carbene (an atom with two unpaired electrons in the SMILES; in RDB7
  every atom with unpaired electrons has two).
* Calibration slope: least-squares slope of predicted on reference barrier over all test rows
  of a regime (all runs pooled); below 1 means predictions are pulled towards the mean.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tables as mt  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DEFAULT_RUNS_DIR = Path("baseline/runs")
DEFAULT_DATA = Path("common/data/processed/reactions.csv")
DEFAULT_SPLITS_DIR = Path("common/splits")
DEFAULT_RESULTS_DIR = Path("baseline/results")
N_WORST = 20
N_PERM = 20000
PERM_SEED = 0
LOW_BARRIER = 5.0
HIGH_BARRIER = 120.0
DIRECTION_GAP = 3.0  # |forward MAE - reverse MAE| that marks a fold for the direction table
LATE_EPOCH = 40      # best epoch >= this counts as late (0-based, 50 epochs)


# --------------------------------------------------------------------------------------------
# Reaction traits
# --------------------------------------------------------------------------------------------
def _parse(smiles: str) -> Chem.Mol:
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    return mol


def _side(mol: Chem.Mol) -> dict:
    bonds = {}
    ring = set()
    for b in mol.GetBonds():
        pair = frozenset((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))
        bonds[pair] = b.GetBondTypeAsDouble()
        if b.IsInRing():
            ring.add(pair)
    return {
        "bonds": bonds, "ring": ring,
        "heavy": sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1),
        "n_frags": len(Chem.GetMolFrags(mol)),
        "charged": any(a.GetFormalCharge() != 0 for a in mol.GetAtoms()),
        "carbene": any(a.GetNumRadicalElectrons() >= 2 for a in mol.GetAtoms()),
        "n_rings": mol.GetRingInfo().NumRings(),
    }


def reaction_traits(rxn_smiles: str) -> dict:
    """Traits of one directed reaction (left side = reactant, right side = products)."""
    left, right = rxn_smiles.split(">>")
    r, p = _side(_parse(left)), _side(_parse(right))
    made_broken = set(r["bonds"]) ^ set(p["bonds"])
    ring_bond = any(pair in r["ring"] or pair in p["ring"] for pair in made_broken)
    return {
        "heavy_atoms": r["heavy"],
        "n_reactants_row": r["n_frags"],
        "n_products": p["n_frags"],
        "charged_products": p["charged"],
        "charged_any": r["charged"] or p["charged"],
        "ring_count_change": p["n_rings"] - r["n_rings"],
        "ring_bond_formed_or_broken": ring_bond,
        "carbene_reactant": r["carbene"],
        "carbene_product": p["carbene"],
    }


def plain_smiles(rxn_smiles: str) -> str:
    """Reaction SMILES without atom maps and explicit hydrogens (for reading only)."""
    sides = []
    for side in rxn_smiles.split(">>"):
        mol = _parse(side)
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
        sides.append(Chem.MolToSmiles(Chem.RemoveHs(mol)))
    return ">>".join(sides)


def row_traits(reactions: pd.DataFrame) -> pd.DataFrame:
    rows = [reaction_traits(s) for s in reactions["rxn_smiles"]]
    out = pd.DataFrame(rows, index=reactions.index)
    return pd.concat([reactions, out], axis=1)


# --------------------------------------------------------------------------------------------
# L3 keys
# --------------------------------------------------------------------------------------------
CLASSES = ("XX", "XH", "HH")
# What common/data/prepare.py stores as the key of a reaction without any bond change.
NO_CHANGE_KEY = "none"


def key_counts(key: str) -> dict[tuple[str, str], int]:
    """'XH:b1f1 XX:b0f0c2' -> {('XH','b'):1, ('XH','f'):1, ('XX','b'):0, ...}."""
    out = {(c, k): 0 for c in CLASSES for k in "bfc"}
    if str(key) == NO_CHANGE_KEY:  # a reaction without any bond change: all counts are zero
        return out
    for part in str(key).split():
        cls, rest = part.split(":")
        num = ""
        kind = None
        for ch in rest + "|":
            if ch in "bfc|":
                if kind is not None:
                    out[(cls, kind)] = int(num)
                kind, num = ch, ""
            else:
                num += ch
    return out


def key_distance(a: str, b: str) -> int:
    ca, cb = key_counts(a), key_counts(b)
    direct = sum(abs(ca[k] - cb[k]) for k in ca)
    swapped = sum(abs(ca[(c, k)] - cb[(c, {"b": "f", "f": "b", "c": "c"}[k])])
                  for c, k in ca)
    return min(direct, swapped)


def key_props(key: str) -> dict:
    c = key_counts(key)
    return {
        "h_transfer": any(c[(cls, k)] > 0 for cls in ("XH", "HH") for k in "bfc"),
        "n_bond_changes": sum(c.values()),
        "n_heavy_bond_changes": sum(c[("XX", k)] for k in "bfc"),
    }


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------
def load_runs(runs_dir: Path, reactions: pd.DataFrame) -> pd.DataFrame:
    runs, _ = mt.discover_runs(runs_dir)
    runs = mt.classify_runs(runs, [])
    preds = mt.load_predictions(runs, reactions, [])
    return runs, preds


def spearman_perm(x, y, n_perm=N_PERM, seed=PERM_SEED) -> tuple[float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4 or np.all(x == x[0]) or np.all(y == y[0]):
        return np.nan, np.nan, n
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    perms = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = float((np.sum(np.abs(perms) >= abs(rho) - 1e-12) + 1) / (n_perm + 1))
    return rho, p, n


# --------------------------------------------------------------------------------------------
# Per-fold table
# --------------------------------------------------------------------------------------------
def fold_table(regime: str, test: pd.DataFrame, traits: pd.DataFrame,
               id_err: pd.Series) -> pd.DataFrame:
    key = "rxn_type" if regime == "loto" else "family"
    cgr = test[(test["regime"] == regime) & (test["model"] == "cgr")].copy()
    mean = test[(test["regime"] == regime) & (test["model"] == "mean")].copy()
    cgr["err"] = cgr["predicted"] - cgr["true"]
    all_keys = traits.drop_duplicates("reaction_id")[["rxn_type", "rxn_type_key"]]
    type_sizes = all_keys.groupby(["rxn_type", "rxn_type_key"]).size().reset_index(name="n")
    rows = []
    for fold, g in cgr.groupby("fold"):
        rec = {key: fold}
        rids = g["reaction_id"].unique()
        tr = traits[traits["reaction_id"].isin(rids)]
        rec["n_reactions"] = len(rids)
        per_seed = g.groupby("seed")
        mae_seed = per_seed.apply(lambda d: d["err"].abs().mean(), include_groups=False)
        rec["n_seeds"] = len(mae_seed)
        rec["cgr_mae"] = float(mae_seed.mean())
        rec["cgr_mae_sd_seeds"] = float(mae_seed.std(ddof=1)) if len(mae_seed) > 1 else np.nan
        for d in ("forward", "reverse"):
            gd = g[g["direction"] == d]
            rec[f"cgr_mae_{d}"] = float(gd.groupby("seed")["err"].apply(
                lambda e: e.abs().mean()).mean())
            rec[f"signed_err_{d}"] = float(gd.groupby("seed")["err"].mean().mean())
        rec["signed_err"] = float(per_seed["err"].mean().mean())
        m = mean[mean["fold"] == fold]
        m_mae = m.groupby("seed").apply(lambda d: (d["predicted"] - d["true"]).abs().mean(),
                                        include_groups=False)
        rec["mean_baseline_mae"] = float(m_mae.mean())
        rec["train_mean"] = float(m["predicted"].mean())
        rec["true_mean"] = float(g.drop_duplicates("row_id")["true"].mean())
        rec["true_sd"] = float(g.drop_duplicates("row_id")["true"].std(ddof=1))
        rec["barrier_shift"] = rec["true_mean"] - rec["train_mean"]
        for d in ("forward", "reverse"):
            rec[f"true_mean_{d}"] = float(tr.loc[tr["direction"] == d, "barrier"].mean())
        rows_ids = g["row_id"].unique()
        ide = id_err.reindex(rows_ids).dropna()
        rec["id_rows"] = len(ide)
        rec["id_mae"] = float(ide.mean()) if len(ide) else np.nan
        rec["ood_over_id"] = rec["cgr_mae"] / rec["id_mae"] if len(ide) else np.nan
        fwd = tr[tr["direction"] == "forward"]
        rec["share_multi_product_fwd"] = float((fwd["n_products"] >= 2).mean())
        rec["share_charged_any"] = float(fwd["charged_any"].mean())
        rec["share_ring_bond"] = float(fwd["ring_bond_formed_or_broken"].mean())
        rec["share_ring_count_change"] = float((fwd["ring_count_change"] != 0).mean())
        rec["share_carbene"] = float((fwd["carbene_reactant"] | fwd["carbene_product"]).mean())
        rec["heavy_atoms_mean"] = float(fwd["heavy_atoms"].mean())
        rec["share_true_below_5"] = float((g.drop_duplicates("row_id")["true"]
                                           < LOW_BARRIER).mean())
        if regime == "loto":
            tkey = tr["rxn_type_key"].iloc[0]
            rec["rxn_type_key"] = tkey
            rec.update(key_props(tkey))
            others = type_sizes[type_sizes["rxn_type"] != fold]
            dist = others["rxn_type_key"].map(lambda k: key_distance(tkey, k))
            rec["n_neighbour_types"] = int((dist == 1).sum())
            rec["n_neighbour_reactions"] = int(others.loc[dist == 1, "n"].sum())
            rec["n_reactions_within_2"] = int(others.loc[dist <= 2, "n"].sum())
        else:
            rec["top_type"] = tr["rxn_type"].value_counts().index[0]
            rec["share_top_type"] = float(tr["rxn_type"].value_counts(normalize=True).iloc[0])
        rows.append(rec)
    df = pd.DataFrame(rows).sort_values(["cgr_mae", key], ascending=[False, True])
    first = [key] + (["rxn_type_key"] if regime == "loto" else [])
    return df[first + [c for c in df.columns if c not in first]].reset_index(drop=True)


CORR_FEATURES = [
    ("mean_baseline_mae", "mean-barrier MAE (distance of the fold from the training mean)"),
    ("abs_barrier_shift", "|fold mean barrier - training mean|"),
    ("true_sd", "s.d. of the reference barriers in the fold"),
    ("id_mae", "in-distribution (random-split) MAE of the same rows"),
    ("abs_signed_err", "|mean signed CGR error|"),
    ("h_transfer", "H transfer in the key (1 = yes)"),
    ("n_bond_changes", "number of bond changes in the key"),
    ("n_heavy_bond_changes", "number of heavy-atom bond changes in the key"),
    ("share_multi_product_fwd", "share of reactions with 2 or more products"),
    ("share_ring_bond", "share with a ring bond formed or broken"),
    ("share_charged_any", "share with a formal charge on either side"),
    ("share_carbene", "share with a carbene on either side"),
    ("heavy_atoms_mean", "mean heavy atoms"),
    ("n_reactions", "fold size (reactions)"),
    ("n_neighbour_reactions", "reactions of neighbouring types (distance 1)"),
    ("n_reactions_within_2", "reactions of types within distance 2"),
]


def correlations(loto: pd.DataFrame) -> pd.DataFrame:
    d = loto.copy()
    d["abs_barrier_shift"] = d["barrier_shift"].abs()
    d["abs_signed_err"] = d["signed_err"].abs()
    d["h_transfer"] = d["h_transfer"].astype(float)
    rows = []
    for col, desc in CORR_FEATURES:
        rho, p, n = spearman_perm(d[col], d["cgr_mae"])
        rows.append({"feature": col, "description": desc, "n_folds": n,
                     "spearman_rho": rho, "perm_p_two_sided": p})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Direction breakdown
# --------------------------------------------------------------------------------------------
def direction_breakdown(test: pd.DataFrame, folds: dict[str, pd.DataFrame],
                        traits: pd.DataFrame, extra: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    tr = traits.set_index("row_id")
    for regime, df in folds.items():
        key = "rxn_type" if regime == "loto" else "family"
        chosen = set(df.loc[(df["cgr_mae_forward"] - df["cgr_mae_reverse"]).abs()
                            >= DIRECTION_GAP, key]) | set(extra.get(regime, []))
        cgr = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        mean = test[(test["regime"] == regime) & (test["model"] == "mean")]
        for fold in sorted(chosen):
            g = cgr[cgr["fold"] == fold]
            train_mean = float(mean.loc[mean["fold"] == fold, "predicted"].mean())
            for d in ("forward", "reverse"):
                gd = g[g["direction"] == d]
                one = gd.drop_duplicates("row_id")
                t = tr.loc[one["row_id"]]
                rows.append({
                    "regime": regime, "fold": fold, "direction": d, "n_rows": len(one),
                    "true_mean": one["true"].mean(), "true_sd": one["true"].std(ddof=1),
                    "true_min": one["true"].min(), "true_max": one["true"].max(),
                    "share_true_below_5": (one["true"] < LOW_BARRIER).mean(),
                    "predicted_mean": gd["predicted"].mean(),
                    "signed_err": (gd["predicted"] - gd["true"]).mean(),
                    "mae": (gd["predicted"] - gd["true"]).abs().mean(),
                    "train_mean": train_mean,
                    "share_multi_product": (t["n_products"] >= 2).mean(),
                    "share_charged_products": t["charged_products"].mean(),
                    "dh_mean": (t["dh"]).mean(),
                })
    return pd.DataFrame(rows)


MIN_KEY_ROWS = 10


def change_key_breakdown(test: pd.DataFrame, dirs: pd.DataFrame,
                         traits: pd.DataFrame) -> pd.DataFrame:
    """For the folds of the direction table: errors per direction and detailed (L1) key."""
    tr = traits.set_index("row_id")
    rows = []
    for (regime, fold), _ in dirs.groupby(["regime", "fold"], sort=False):
        g = test[(test["regime"] == regime) & (test["model"] == "cgr") & (test["fold"] == fold)]
        g = g.assign(err=g["predicted"] - g["true"],
                     rxn_change_key=g["row_id"].map(tr["rxn_change_key"]),
                     n_left=g["row_id"].map(tr["n_reactants_row"]))
        for (d, k, nl), gk in g.groupby(["direction", "rxn_change_key", "n_left"]):
            n = gk["row_id"].nunique()
            if n < MIN_KEY_ROWS:
                continue
            rows.append({"regime": regime, "fold": fold, "direction": d, "rxn_change_key": k,
                         "n_reactant_fragments": nl, "n_rows": n,
                         "true_mean": gk.drop_duplicates("row_id")["true"].mean(),
                         "predicted_mean": gk["predicted"].mean(),
                         "signed_err": gk["err"].mean(), "mae": gk["err"].abs().mean(),
                         "example": plain_smiles(tr.loc[gk["row_id"].iloc[0], "rxn_smiles"])})
    return pd.DataFrame(rows)


def calibration(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime in mt.REGIME_ORDER:
        t = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        if t.empty:
            continue
        slope, icept = np.polyfit(t["true"].to_numpy(float), t["predicted"].to_numpy(float), 1)
        rows.append({"regime": regime, "n_rows": len(t), "slope": slope, "intercept": icept})
    return pd.DataFrame(rows)


def carbene_rows(test: pd.DataFrame, traits: pd.DataFrame) -> pd.DataFrame:
    tr = traits.set_index("row_id")
    rows = []
    for regime in mt.REGIME_ORDER:
        t = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        if t.empty:
            continue
        cls = np.where(t["row_id"].map(tr["carbene_reactant"]), "carbene on reactant side",
                       np.where(t["row_id"].map(tr["carbene_product"]),
                                "carbene on product side", "no carbene"))
        e = t["predicted"] - t["true"]
        for c in ("carbene on reactant side", "carbene on product side", "no carbene"):
            m = cls == c
            rows.append({"regime": regime, "rows": c, "n": int(m.sum()),
                         "true_mean": float(t.loc[m, "true"].mean()),
                         "mae": float(e[m].abs().mean()), "signed_err": float(e[m].mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Worst rows
# --------------------------------------------------------------------------------------------
def worst_rows(test: pd.DataFrame, traits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = traits.set_index("row_id")
    out, summary = [], []
    for regime in ("loto", "random"):
        t = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        g = t.groupby("row_id").agg(true=("true", "first"), predicted_mean=("predicted", "mean"),
                                    abs_error_mean=("abs_err", "mean"),
                                    n_runs=("run", "nunique")).reset_index()
        g["signed_error"] = g["predicted_mean"] - g["true"]
        g = g.join(tr[["reaction_id", "family", "rxn_type", "rxn_type_key", "direction",
                       "heavy_atoms", "n_products", "charged_products", "charged_any",
                       "ring_bond_formed_or_broken", "carbene_reactant", "carbene_product",
                       "rxn_smiles"]], on="row_id")
        err_of = g.set_index("row_id")["abs_error_mean"]
        g["partner_row"] = g["row_id"].str[:-1] + g["row_id"].str[-1].map({"f": "r", "r": "f"})
        g["partner_abs_error"] = g["partner_row"].map(err_of)
        p95 = float(g["abs_error_mean"].quantile(0.95))
        g["partner_also_bad"] = g["partner_abs_error"] >= p95
        g["true_below_5"] = g["true"] < LOW_BARRIER
        g["true_negative"] = g["true"] < 0
        g["true_above_120"] = g["true"] > HIGH_BARRIER
        g["multi_product"] = g["n_products"] >= 2
        g["is_reverse"] = g["direction"] == "reverse"
        g["over_predicted"] = g["signed_error"] > 0
        g = g.sort_values(["abs_error_mean", "row_id"], ascending=[False, True])
        top = g.head(N_WORST).copy()
        top.insert(0, "rank", np.arange(1, len(top) + 1))
        top.insert(0, "regime", regime)
        top["plain_smiles"] = top["rxn_smiles"].map(plain_smiles)
        out.append(top)
        for trait in ("is_reverse", "over_predicted", "true_below_5", "true_negative",
                      "true_above_120", "multi_product", "charged_products", "charged_any",
                      "ring_bond_formed_or_broken", "carbene_reactant", "carbene_product",
                      "partner_also_bad"):
            summary.append({"regime": regime, "trait": trait,
                            "count_in_worst": int(top[trait].sum()), "n_worst": len(top),
                            "share_all_test_rows": float(g[trait].mean()),
                            "n_all_test_rows": len(g)})
        summary.append({"regime": regime, "trait": "heavy_atoms_mean",
                        "count_in_worst": float(top["heavy_atoms"].mean()), "n_worst": len(top),
                        "share_all_test_rows": float(g["heavy_atoms"].mean()),
                        "n_all_test_rows": len(g)})
        summary.append({"regime": regime, "trait": "partner_error_p95_threshold",
                        "count_in_worst": np.nan, "n_worst": len(top),
                        "share_all_test_rows": p95, "n_all_test_rows": len(g)})
        types = top["rxn_type"].value_counts()
        summary.append({"regime": regime, "trait": "types_in_worst: " + ", ".join(
            f"{k} {v}" for k, v in types.items()), "count_in_worst": np.nan,
            "n_worst": len(top), "share_all_test_rows": np.nan, "n_all_test_rows": len(g)})
    cols = ["regime", "rank", "row_id", "reaction_id", "rxn_type", "rxn_type_key", "family",
            "direction", "true", "predicted_mean", "signed_error", "abs_error_mean", "n_runs",
            "partner_abs_error", "partner_also_bad", "heavy_atoms", "n_products",
            "charged_products", "charged_any", "ring_bond_formed_or_broken", "carbene_reactant",
            "carbene_product", "plain_smiles", "rxn_smiles"]
    return pd.concat(out, ignore_index=True)[cols], pd.DataFrame(summary)


# --------------------------------------------------------------------------------------------
# Training budget and seed variation
# --------------------------------------------------------------------------------------------
def run_budget(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    r = runs[runs["use"] & (runs["model"] == "cgr") & runs["has_learning_curve"]]
    for x in r.itertuples():
        lc = pd.read_csv(Path(x.path) / "learning_curve.csv")
        best = int(lc.loc[lc["val_loss"].idxmin(), "epoch"])
        last = lc.iloc[-1]
        e39 = lc.loc[lc["epoch"] == lc["epoch"].max() - 10].iloc[0]
        rows.append({"run": x.run, "regime": x.regime, "fold": x.fold, "seed": x.seed,
                     "n_epochs": len(lc), "best_epoch": best,
                     "train_loss_last": last["train_loss"],
                     "train_loss_ratio_last_over_minus10": last["train_loss"] / e39["train_loss"],
                     "val_loss_best": lc["val_loss"].min(),
                     "val_loss_ratio_best_over_minus10": lc["val_loss"].min() / e39["val_loss"]})
    return pd.DataFrame(rows).sort_values("run").reset_index(drop=True)


def seed_vs_fold(test: pd.DataFrame) -> list[dict]:
    out = []
    for regime in ("loto", "lofo"):
        c = test[(test["regime"] == regime) & (test["model"] == "cgr")]
        m = c.groupby(["fold", "seed"])["abs_err"].mean().unstack()
        within = float(np.sqrt((m.var(axis=1, ddof=1)).mean()))
        between = float(m.mean(axis=1).std(ddof=1))
        out.append({"regime": regime, "n_folds": len(m), "n_seeds": m.shape[1],
                    "sd_between_fold_means": between, "rms_sd_within_fold_over_seeds": within,
                    "max_sd_within_fold": float(m.std(axis=1, ddof=1).max()),
                    "fold_of_max_sd": str(m.std(axis=1, ddof=1).idxmax())})
    return out


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------
def f2(x, d=2):
    return mt.fmt(x, d)


def summary_markdown(loto, lofo, corr, dirs, worst, wsum, budget, svf, lofo_seeds, keys, calib,
                     carb) -> str:
    L = ["# Worst folds and worst reactions", "",
         "Generated by `python baseline/analysis/worst_cases.py`; do not edit. Definitions are "
         "in the script's docstring. kcal/mol; signed error = predicted - reference; CGR values "
         "are means over seeds. With 23 LOTO folds (and 4 LOFO folds) every correlation below "
         "is weak evidence: n is small, the folds differ in many ways at once, and the "
         "p-values are not corrected for the number of features tried.", ""]

    L += ["## LOTO folds", ""]
    rows = []
    for r in loto.to_dict("records"):
        rows.append([r["rxn_type"], f"`{r['rxn_type_key']}`", r["n_reactions"],
                     f2(r["cgr_mae"]), f2(r["cgr_mae_sd_seeds"]), f2(r["mean_baseline_mae"]),
                     f2(r["id_mae"]), f2(r["ood_over_id"]), f2(r["barrier_shift"], 1),
                     f2(r["signed_err_forward"], 1), f2(r["signed_err_reverse"], 1),
                     "yes" if r["h_transfer"] else "no", r["n_bond_changes"],
                     f2(r["share_multi_product_fwd"]), f2(r["share_ring_bond"]),
                     f2(r["share_charged_any"]), r["n_neighbour_reactions"]])
    L += [mt.md_table(["type", "key", "reactions", "CGR MAE", "s.d. seeds", "mean-barrier MAE",
                       "in-distr. MAE", "ratio to in-distr.", "barrier shift",
                       "signed err. fwd", "signed err. rev", "H transfer", "bond changes",
                       "share 2+ products", "share ring bond", "share charged",
                       "neighbour-type reactions"], rows), ""]
    L += ["Columns: in-distr. MAE = random-split CGR MAE of the same rows (rows of the type "
          "that were in a random-split test set); barrier shift = fold mean reference barrier "
          "minus the training mean; share columns refer to forward reactions; "
          "neighbour-type reactions = reactions of other types whose L3 key differs by one "
          "count.", ""]

    L += ["### Spearman correlation of the LOTO fold MAE with fold properties", ""]
    rows = [[r["description"], r["n_folds"], f2(r["spearman_rho"]), f2(r["perm_p_two_sided"], 3)]
            for r in corr.to_dict("records")]
    L += [mt.md_table(["property", "n folds", "rho", "permutation p (two-sided)"], rows), ""]
    hx = loto.groupby("h_transfer")["cgr_mae"]
    L += [f"H transfer in the key: {int(hx.size().get(True, 0))} types, mean CGR MAE "
          f"{f2(hx.mean().get(True))} (range {f2(hx.min().get(True))}–{f2(hx.max().get(True))}); "
          f"heavy-atom changes only: {int(hx.size().get(False, 0))} types, mean "
          f"{f2(hx.mean().get(False))} (range {f2(hx.min().get(False))}–"
          f"{f2(hx.max().get(False))}).", ""]
    top5 = loto.head(5)
    L += [f"Five worst types: {', '.join(top5['rxn_type'])}; H transfer in "
          f"{int(top5['h_transfer'].sum())} of 5; mean in-distribution MAE "
          f"{f2(top5['id_mae'].mean())} against {f2(loto['id_mae'].mean())} over all 23 types; "
          f"mean |signed error| {f2(top5['signed_err'].abs().mean())} against "
          f"{f2(loto['signed_err'].abs().mean())}.", ""]

    L += ["## LOFO folds", ""]
    rows = []
    for r in lofo.to_dict("records"):
        rows.append([r["family"], r["n_reactions"], f2(r["cgr_mae"]), f2(r["cgr_mae_sd_seeds"]),
                     f2(r["mean_baseline_mae"]), f2(r["id_mae"]), f2(r["barrier_shift"], 1),
                     f2(r["signed_err_forward"], 1), f2(r["signed_err_reverse"], 1),
                     f"{r['top_type']} ({f2(r['share_top_type'])})"])
    L += [mt.md_table(["family", "reactions", "CGR MAE", "s.d. seeds", "mean-barrier MAE",
                       "in-distr. MAE", "barrier shift", "signed err. fwd", "signed err. rev",
                       "most common type (share)"], rows), ""]
    L += ["Per seed, LOFO (CGR MAE / mean-barrier MAE):", ""]
    rows = [[r["family"], r["seed"], f2(r["cgr_mae"]), f2(r["mean_mae"]),
             f2(r["cgr_mae_forward"]), f2(r["cgr_mae_reverse"]), r["best_epoch"]]
            for r in lofo_seeds.to_dict("records")]
    L += [mt.md_table(["family", "seed", "CGR MAE", "mean-barrier MAE", "CGR fwd", "CGR rev",
                       "best epoch"], rows), ""]

    L += ["## Folds with a large forward/reverse gap", "",
          f"Folds with |forward MAE - reverse MAE| ≥ {DIRECTION_GAP:g} (plus T03, T11 and the LOFO "
          "family Singlet_Carbene_Intra_Disproportionation). Pooled over seeds. dh = reaction "
          "enthalpy of the row's direction.", ""]
    rows = [[r["regime"], r["fold"], r["direction"], r["n_rows"], f2(r["true_mean"], 1),
             f2(r["true_sd"], 1), f"{f2(r['true_min'], 1)} to {f2(r['true_max'], 1)}",
             f2(r["share_true_below_5"]), f2(r["predicted_mean"], 1), f2(r["signed_err"], 1),
             f2(r["mae"]), f2(r["train_mean"], 1), f2(r["share_multi_product"]),
             f2(r["dh_mean"], 1)]
            for r in dirs.to_dict("records")]
    L += [mt.md_table(["regime", "fold", "direction", "rows", "reference mean", "reference s.d.",
                       "reference range", "share < 5", "predicted mean", "signed error", "MAE",
                       "training mean", "share 2+ products", "dh mean"], rows), ""]

    L += [f"By detailed bond change (L1 key) and number of reactant fragments of the row, "
          f"groups with at least {MIN_KEY_ROWS} rows; example = first row of the group, "
          "without atom maps:", ""]
    rows = [[r["fold"], r["direction"], f"`{r['rxn_change_key']}`", r["n_reactant_fragments"],
             r["n_rows"], f2(r["true_mean"], 1), f2(r["predicted_mean"], 1),
             f2(r["signed_err"], 1), f2(r["mae"]), f"`{r['example']}`"]
            for r in keys.to_dict("records")]
    L += [mt.md_table(["fold", "direction", "L1 key", "reactant fragments", "rows",
                       "reference mean", "predicted mean", "signed error", "MAE", "example"],
                      rows), ""]

    L += ["## Rows with a carbene", "",
          "CGR test rows of all runs pooled, by whether the row's reactant or product side has "
          "a carbene:", ""]
    rows = [[r["regime"], r["rows"], r["n"], f2(r["true_mean"], 1), f2(r["mae"]),
             f2(r["signed_err"])] for r in carb.to_dict("records")]
    L += [mt.md_table(["regime", "rows", "n", "reference mean", "MAE", "signed error"], rows),
          ""]

    L += ["## Calibration slope", "",
          "Least-squares slope and intercept of predicted on reference barrier, CGR test rows "
          "of all runs pooled:", ""]
    rows = [[r["regime"], r["n_rows"], f2(r["slope"], 3), f2(r["intercept"], 1)]
            for r in calib.to_dict("records")]
    L += [mt.md_table(["regime", "rows", "slope", "intercept"], rows), ""]

    L += ["## Worst test rows", "",
          f"The {N_WORST} rows with the largest absolute error (averaged over the runs that "
          "test the row). Full list with SMILES: `worst_rows.csv`.", ""]
    rows = [[r["regime"], r["rank"], r["row_id"], r["rxn_type"], r["family"], r["direction"],
             f2(r["true"], 1), f2(r["predicted_mean"], 1), f2(r["signed_error"], 1),
             f2(r["partner_abs_error"], 1), r["heavy_atoms"], r["n_products"],
             "yes" if r["charged_products"] else "no"]
            for r in worst.to_dict("records")]
    L += [mt.md_table(["regime", "rank", "row", "type", "family", "direction", "reference",
                       "predicted", "signed error", "other direction abs. error",
                       "heavy atoms", "products", "charged products"], rows), ""]
    L += ["Traits among the worst rows against all test rows of the regime:", ""]
    rows = []
    for r in wsum.to_dict("records"):
        if r["trait"].startswith("types_in_worst"):
            rows.append([r["regime"], r["trait"], "", ""])
        elif r["trait"] == "heavy_atoms_mean":
            rows.append([r["regime"], "mean heavy atoms", f2(r["count_in_worst"], 1),
                         f2(r["share_all_test_rows"], 1)])
        elif r["trait"] == "partner_error_p95_threshold":
            rows.append([r["regime"], "threshold for 'partner also bad' (95th percentile of "
                         "row errors)", "", f2(r["share_all_test_rows"], 1)])
        else:
            rows.append([r["regime"], r["trait"], f"{int(r['count_in_worst'])} of "
                         f"{int(r['n_worst'])}", f2(r["share_all_test_rows"])])
    L += [mt.md_table(["regime", "trait", "worst rows", "all test rows (share or mean)"], rows),
          ""]

    L += ["## Qualifiers", ""]
    b = budget
    late = int((b["best_epoch"] >= LATE_EPOCH).sum())
    L += [f"Training budget (50 epochs, best-validation checkpoint): best epoch ≥ {LATE_EPOCH} "
          f"in {late} of {len(b)} CGR runs (median {int(b['best_epoch'].median())}, range "
          f"{int(b['best_epoch'].min())}–{int(b['best_epoch'].max())}; 0-based). Training "
          "loss at the last epoch is "
          f"{f2(b['train_loss_ratio_last_over_minus10'].median())} (median; range "
          f"{f2(b['train_loss_ratio_last_over_minus10'].min())}–"
          f"{f2(b['train_loss_ratio_last_over_minus10'].max())}) times the value 10 epochs "
          "earlier, i.e. still falling; the best validation loss is "
          f"{f2(b['val_loss_ratio_best_over_minus10'].median())} (median) times the validation "
          "loss 10 epochs before the end. Per run: `run_budget.csv`.", ""]
    for s in svf:
        L += [f"Seed versus fold variation, {s['regime'].upper()} ({s['n_folds']} folds × "
              f"{s['n_seeds']} seeds): s.d. of the fold means {f2(s['sd_between_fold_means'])}; "
              f"root-mean-square s.d. over seeds within a fold "
              f"{f2(s['rms_sd_within_fold_over_seeds'])} (largest {f2(s['max_sd_within_fold'])}, "
              f"{s['fold_of_max_sd']}).", ""]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR / "worst_cases")
    args = ap.parse_args(argv)

    reactions = pd.read_csv(args.data, dtype={"row_id": str, "reaction_id": str, "family": str,
                                              "rxn_type": str}, keep_default_na=False,
                            na_values=[""])
    traits = row_traits(reactions)
    runs, preds = load_runs(args.runs_dir, reactions)
    test = preds[preds["split"] == "test"].copy()
    test["fold"] = test["fold"].astype(object)

    rnd = test[(test["regime"] == "random") & (test["model"] == "cgr")]
    id_err = rnd.groupby("row_id")["abs_err"].mean()

    loto = fold_table("loto", test, traits, id_err)
    lofo = fold_table("lofo", test, traits, id_err)
    corr = correlations(loto)
    dirs = direction_breakdown(test, {"loto": loto, "lofo": lofo}, traits,
                               {"loto": ["T03", "T11"],
                                "lofo": ["Singlet_Carbene_Intra_Disproportionation"]})
    keys = change_key_breakdown(test, dirs, traits)
    calib = calibration(test)
    carb = carbene_rows(test, traits)
    worst, wsum = worst_rows(test, traits)
    budget = run_budget(runs)
    svf = seed_vs_fold(test)

    lc = test[(test["regime"] == "lofo")]
    rows = []
    for (fam, seed), g in lc.groupby(["fold", "seed"]):
        c, m = g[g["model"] == "cgr"], g[g["model"] == "mean"]
        run = c["run"].iloc[0]
        rows.append({"family": fam, "seed": seed,
                     "cgr_mae": c["abs_err"].mean(), "mean_mae": m["abs_err"].mean(),
                     "cgr_mae_forward": c.loc[c["direction"] == "forward", "abs_err"].mean(),
                     "cgr_mae_reverse": c.loc[c["direction"] == "reverse", "abs_err"].mean(),
                     "best_epoch": int(budget.loc[budget["run"] == run, "best_epoch"].iloc[0])})
    lofo_seeds = pd.DataFrame(rows)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    written = [
        mt.write_csv(loto, out / "loto_folds.csv"),
        mt.write_csv(lofo, out / "lofo_folds.csv"),
        mt.write_csv(corr, out / "loto_correlations.csv"),
        mt.write_csv(dirs, out / "direction_breakdown.csv"),
        mt.write_csv(keys, out / "direction_by_change_key.csv"),
        mt.write_csv(calib, out / "calibration.csv"),
        mt.write_csv(carb, out / "carbene_rows.csv"),
        mt.write_csv(worst, out / "worst_rows.csv"),
        mt.write_csv(wsum, out / "worst_rows_traits.csv"),
        mt.write_csv(budget, out / "run_budget.csv"),
        mt.write_csv(pd.DataFrame(svf), out / "seed_vs_fold.csv"),
        mt.write_csv(lofo_seeds, out / "lofo_per_seed.csv"),
    ]
    p = out / "SUMMARY.md"
    p.write_text(summary_markdown(loto, lofo, corr, dirs, worst, wsum, budget, svf, lofo_seeds,
                                  keys, calib, carb))
    written.append(p)
    for w in written:
        print(f"wrote {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

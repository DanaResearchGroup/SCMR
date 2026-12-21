"""Diagnostics of the scaffold-split gap without training: test-set composition, error breakdown,
unit definition, validation versus test, and pipeline checks.

Reads only existing files (processed reactions, frozen split files, existing run folders in
baseline/runs). Writes CSV and Markdown tables to baseline/diagnostics/results/.

Usage (from the repository root):

    python baseline/diagnostics/analyse_scaffold.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "baseline" / "splits"))
import make_splits as ms  # noqa: E402

RUNS = REPO / "baseline" / "runs"
SPLITS = REPO / "baseline" / "splits"
OUT = REPO / "baseline" / "diagnostics" / "results"
SEEDS = range(5)
PARTS = ("train", "val", "test")


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heavy_atoms(smiles: str) -> int:
    from rdkit import Chem

    p = Chem.SmilesParserParams()
    p.removeHs = False
    mol = Chem.MolFromSmiles(smiles.split(">>")[0], p)
    return sum(a.GetAtomicNum() > 1 for a in mol.GetAtoms())


def load_preds(run: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run / "predictions.csv", dtype={"rxn_type": str})


def tvd(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a[k] / na - b[k] / nb) for k in keys)


def main() -> int:
    ms.RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    data = ms.Data(REPO / ms.DEFAULT_REACTIONS)
    scaf = data.scaffold
    rx = pd.read_csv(REPO / ms.DEFAULT_REACTIONS, dtype={"rxn_type": str})
    fwd = rx[rx["direction"] == "forward"].set_index("reaction_id")
    n_heavy = {rid: heavy_atoms(s) for rid, s in fwd["rxn_smiles"].items()}
    md: list[str] = []

    # Units of both definitions.
    chained = ms.components(data.ids, [scaf, data.group])
    sc_only = ms.components(data.ids, [scaf])
    big_chain = max(chained, key=len)
    chain_scaffolds = Counter(scaf[r] for r in big_chain)
    unit_size_scaf = Counter(scaf.values())
    n = len(data.ids)
    half = min(0.05 * n, 0.10 * n) / 2
    rows = []
    for s, k in chain_scaffolds.most_common():
        rows.append({"scaffold": s or "(acyclic)", "reactions": k,
                     "big unit on its own (> half val size)": unit_size_scaf[s] > half})
    chain_df = pd.DataFrame(rows)
    chain_df.to_csv(OUT / "chained_unit_scaffolds.csv", index=False)
    md.append("## Scaffolds in the largest chained unit (scaffold or duplicate group)\n")
    md.append(f"Largest unit: {len(big_chain)} reactions, {len(chain_scaffolds)} scaffolds. "
              f"Scaffold-only units: {len(sc_only)}; chained units: {len(chained)}.\n")
    md.append(md_table(chain_df))

    # Split membership: frozen scaffold splits, frozen random splits, scaffold-only rebuild.
    def parts_of(path: Path) -> dict[str, str]:
        d = json.loads(path.read_text())
        return {r: p for p in PARTS for r in d[p]}

    sc_parts = {k: parts_of(SPLITS / f"scaffold_seed{k}.json") for k in SEEDS}
    rd_parts = {k: parts_of(SPLITS / f"random_seed{k}.json") for k in SEEDS}
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from make_scaffold_only_splits import split_scaffold_only

    so_parts = {}
    for k in SEEDS:
        res = split_scaffold_only(data, k, [0.85, 0.05, 0.10])
        so_parts[k] = {r: p for p in PARTS for r in res["parts"][p]}

    # ------------------------------------------------------------------------------------
    # 1. Composition of the test sets
    # ------------------------------------------------------------------------------------
    train_type_count_cache = {}
    comp_rows = []
    for label, allparts in (("scaffold (chained units, frozen)", sc_parts),
                            ("scaffold only (paper unit, rebuilt)", so_parts),
                            ("random (frozen)", rd_parts)):
        for k in SEEDS:
            pt = allparts[k]
            tr = [r for r, p in pt.items() if p == "train"]
            te = [r for r, p in pt.items() if p == "test"]
            ttr = Counter(data.rxn_type[r] for r in tr)
            tte = Counter(data.rxn_type[r] for r in te)
            train_type_count_cache[(label, k)] = ttr
            b_tr = rx[rx["reaction_id"].isin(tr)]["barrier"]
            b_te = rx[rx["reaction_id"].isin(te)]["barrier"]
            comp_rows.append({
                "split": label, "seed": k, "test reactions": len(te),
                "test scaffolds": len({scaf[r] for r in te}),
                "test acyclic %": 100 * np.mean([scaf[r] == "" for r in te]),
                "train acyclic %": 100 * np.mean([scaf[r] == "" for r in tr]),
                "largest test scaffold %": 100 * Counter(scaf[r] for r in te).most_common(1)[0][1] / len(te),
                "test heavy atoms": np.mean([n_heavy[r] for r in te]),
                "train heavy atoms": np.mean([n_heavy[r] for r in tr]),
                "test barrier mean": b_te.mean(), "test barrier sd": b_te.std(),
                "train barrier mean": b_tr.mean(), "train barrier sd": b_tr.std(),
                "type TVD test vs train": tvd(tte, ttr),
                "test rxns of types with <50 train rxns %": 100 * np.mean([ttr[data.rxn_type[r]] < 50 for r in te]),
            })
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(OUT / "test_composition.csv", index=False)
    md.append("\n## Composition of test sets versus training sets (per seed)\n")
    md.append("TVD: total variation distance between the reaction-type distributions of the test "
              "and training reactions (0 = identical, 1 = disjoint). Barriers over both "
              "directions (rows).\n")
    md.append(md_table(comp))
    agg = comp.groupby("split", sort=False).mean(numeric_only=True).drop(columns="seed").reset_index()
    md.append("\nMeans over seeds 0-4:\n")
    md.append(md_table(agg))

    # ------------------------------------------------------------------------------------
    # 2. Error breakdown of the existing runs
    # ------------------------------------------------------------------------------------
    sc_pred = pd.concat([load_preds(f"cgr_scaffold__scaffold_seed{k}__seed{k}") for k in SEEDS])
    rd_pred = pd.concat([load_preds(f"cgr_random__random_seed{k}__seed{k}") for k in SEEDS])
    for d in (sc_pred, rd_pred):
        d["abs_err"] = (d["predicted"] - d["true"]).abs()
        d["err"] = d["predicted"] - d["true"]
        d["scaffold"] = d["reaction_id"].map(scaf).replace("", "(acyclic)")
        d["ring"] = d["scaffold"] != "(acyclic)"
    sct = sc_pred[sc_pred["split"] == "test"]
    rdt = rd_pred[rd_pred["split"] == "test"]

    # In-distribution difficulty: per reaction, mean absolute error over the random runs in
    # which the reaction was a test reaction.
    id_err = rdt.groupby("row_id")["abs_err"].mean()
    rd_type_mae = rdt.groupby("rxn_type")["abs_err"].mean()
    id_err_rxn = rdt.groupby("reaction_id")["abs_err"].mean()  # both directions, per reaction
    rd_ring_mae = rdt.groupby("ring")["abs_err"].mean()

    per_seed = []
    for k in SEEDS:
        t = sct[sct["seed"] == k]
        cov = t["row_id"].isin(id_err.index)
        per_seed.append({
            "seed": k, "test MAE": t["abs_err"].mean(),
            "mean signed error": t["err"].mean(),
            "rows also in a random test set %": 100 * cov.mean(),
            "random-run MAE on those rows": id_err.loc[t.loc[cov, "row_id"]].mean(),
            "scaffold-run MAE on those rows": t.loc[cov, "abs_err"].mean(),
            "random-run per-type MAE reweighted to this test set": t["rxn_type"].map(rd_type_mae).mean(),
        })
    ps = pd.DataFrame(per_seed)
    ps.to_csv(OUT / "scaffold_error_vs_in_distribution.csv", index=False)
    md.append("\n## Scaffold test error versus in-distribution error of the same reactions\n")
    md.append("Random-run MAE on those rows: the same test rows, predicted by the random-split "
              "models in whose test set they fell (in-distribution difficulty). Reweighted: "
              "random-split MAE per reaction type, averaged with the type mix of the scaffold "
              "test set.\n")
    md.append(md_table(ps))
    md.append(f"\nRandom-split test MAE by reactant class (5 runs pooled): acyclic "
              f"{rd_ring_mae.get(False, np.nan):.2f}, ring {rd_ring_mae.get(True, np.nan):.2f} "
              f"kcal/mol.\n")

    # Per scaffold (pooled over the 5 scaffold runs).
    tot = sct["abs_err"].sum()
    g = sct.groupby("scaffold").agg(rows=("abs_err", "size"), seeds=("seed", "nunique"),
                                    mae=("abs_err", "mean"), sum_err=("abs_err", "sum"))
    g["share of total abs error %"] = 100 * g["sum_err"] / tot
    g["share of rows %"] = 100 * g["rows"] / len(sct)
    # MAE of the same scaffold's reactions in the random runs (in-distribution).
    g["random-run MAE same scaffold"] = rdt.groupby("scaffold")["abs_err"].mean().reindex(g.index)
    g = g.sort_values("sum_err", ascending=False).drop(columns="sum_err").reset_index()
    g.to_csv(OUT / "scaffold_error_per_scaffold.csv", index=False)
    md.append("\n## Error per scaffold (scaffold runs, test rows of seeds 0-4 pooled; top 15 by "
              "share of total absolute error)\n")
    md.append(md_table(g.head(15)))
    top10 = g.head(10)
    md.append(f"\nTop 10 scaffolds: {top10['share of rows %'].sum():.1f} % of the rows, "
              f"{top10['share of total abs error %'].sum():.1f} % of the absolute error. "
              f"Scaffolds in test over the 5 seeds: {len(g)}.\n")
    # Without the top scaffold(s)
    for m in (1, 3, 5):
        drop = set(g["scaffold"].head(m))
        md.append(f"- MAE without the top {m} scaffold(s): "
                  f"{sct.loc[~sct['scaffold'].isin(drop), 'abs_err'].mean():.2f}\n")

    # Per reaction type.
    gt = sct.groupby("rxn_type").agg(rows=("abs_err", "size"), mae=("abs_err", "mean"),
                                     sum_err=("abs_err", "sum"))
    gt["share of total abs error %"] = 100 * gt["sum_err"] / tot
    gt["share of rows %"] = 100 * gt["rows"] / len(sct)
    gt["random-run MAE same type"] = rd_type_mae.reindex(gt.index)
    gt["random test rows share %"] = 100 * rdt["rxn_type"].value_counts(normalize=True).reindex(gt.index)
    gt = gt.sort_values("sum_err", ascending=False).drop(columns="sum_err").reset_index()
    gt.to_csv(OUT / "scaffold_error_per_type.csv", index=False)
    md.append("\n## Error per reaction type (scaffold runs, pooled; top 12 by share of error)\n")
    md.append(md_table(gt.head(12)))

    # Per seed, per direction already in metrics; per split heavy-atom bins.
    sct = sct.assign(heavy=sct["reaction_id"].map(n_heavy))
    rdt = rdt.assign(heavy=rdt["reaction_id"].map(n_heavy))
    hb = pd.DataFrame({
        "scaffold test MAE": sct.groupby("heavy")["abs_err"].mean(),
        "scaffold test rows": sct.groupby("heavy").size(),
        "random test MAE": rdt.groupby("heavy")["abs_err"].mean(),
        "random test rows": rdt.groupby("heavy").size(),
    }).reset_index().rename(columns={"heavy": "heavy atoms"})
    hb.to_csv(OUT / "error_by_heavy_atoms.csv", index=False)
    md.append("\n## Test MAE by number of heavy atoms in the reactant (5 runs pooled)\n")
    md.append(md_table(hb, "{:.2f}"))

    # ------------------------------------------------------------------------------------
    # 3. Unit definition: chained versus scaffold only
    # ------------------------------------------------------------------------------------
    chain_small = {s for s in chain_scaffolds if unit_size_scaf[s] <= half}
    ud = []
    for k in SEEDS:
        a = {r for r, p in sc_parts[k].items() if p == "test"}
        b = {r for r, p in so_parts[k].items() if p == "test"}
        ud.append({
            "seed": k, "test chained": len(a), "test scaffold-only": len(b),
            "shared test reactions": len(a & b),
            "Jaccard": len(a & b) / len(a | b),
            "scaffold-only test reactions from scaffolds of the chained unit": sum(scaf[r] in chain_scaffolds for r in b),
            "chained test reactions from those scaffolds": sum(scaf[r] in chain_scaffolds for r in a),
            "random-run MAE on chained test reactions": id_err_rxn.reindex(sorted(a)).mean(),
            "random-run MAE on scaffold-only test reactions": id_err_rxn.reindex(sorted(b)).mean(),
        })
    ud = pd.DataFrame(ud)
    ud.to_csv(OUT / "unit_definition.csv", index=False)
    md.append("\n## Unit definition: test sets of the chained and scaffold-only units (same seeds)\n")
    md.append(f"Scaffolds of the chained unit that are small enough (≤ {half:.0f} reactions) to "
              f"be a small unit on their own: {len(chain_small)} "
              f"({sum(unit_size_scaf[s] for s in chain_small)} reactions). With scaffold-only "
              f"units, the big units are {sorted((len(u) for u in sc_only if len(u) > half), reverse=True)} "
              f"reactions (sum {sum(len(u) for u in sc_only if len(u) > half)}), always below the "
              f"training size ({0.85 * n:.0f}), so they always go to training in both "
              f"definitions.\n")
    md.append("\nRandom-run MAE: in-distribution error of the test reactions (mean over the "
              "random-split runs in whose test set a reaction fell; about 40 % of each test set "
              "is covered).\n")
    md.append(md_table(ud))

    # ------------------------------------------------------------------------------------
    # 4. Validation versus test, learning curves
    # ------------------------------------------------------------------------------------
    vt = []
    for regime in ("random", "scaffold"):
        for k in SEEDS:
            run = RUNS / f"cgr_{regime}__{regime}_seed{k}__seed{k}"
            m = json.loads((run / "metrics.json").read_text())
            meta = json.loads((run / "meta.json").read_text())
            lc = pd.read_csv(run / "learning_curve.csv")
            best = int(lc["val_loss"].idxmin())
            vt.append({
                "regime": regime, "seed": k,
                "val MAE": m["val"]["all"]["mae"], "test MAE": m["test"]["all"]["mae"],
                "test - val": m["test"]["all"]["mae"] - m["val"]["all"]["mae"],
                "best epoch": int(lc.loc[best, "epoch"]),
                "val RMSE at epoch 24": lc.loc[lc["epoch"] == 24, "val_rmse_kcal_mol"].iloc[0],
                "val RMSE best": lc.loc[best, "val_rmse_kcal_mol"],
                "val RMSE last": lc["val_rmse_kcal_mol"].iloc[-1],
                "train loss last (scaled MSE)": lc["train_loss"].iloc[-1],
                "val loss best (scaled MSE)": lc.loc[best, "val_loss"],
                "target std (train)": meta["target_scaler"]["std_kcal_mol"],
            })
    vt = pd.DataFrame(vt)
    vt.to_csv(OUT / "val_vs_test.csv", index=False)
    md.append("\n## Validation versus test error and learning curves\n")
    md.append(md_table(vt, "{:.3f}"))

    # ------------------------------------------------------------------------------------
    # 5. Pipeline checks
    # ------------------------------------------------------------------------------------
    checks = []
    neg = rx[rx["barrier"] < 0]
    checks.append(f"- Rows with a negative barrier: {len(neg)} (all reverse: "
                  f"{(neg['direction'] == 'reverse').all()}); min {rx['barrier'].min():.2f}.")
    # forward/reverse consistency of the data
    piv = rx.pivot(index="reaction_id", columns="direction", values="barrier")
    dh = fwd["dh"].reindex(piv.index)
    checks.append(f"- Data: max |(forward - reverse barrier) - dh| = "
                  f"{np.abs(piv['forward'] - piv['reverse'] - dh).max():.2e} kcal/mol "
                  f"(the reverse barrier is forward barrier minus dh by construction).")
    for name, d in (("scaffold", sct), ("random", rdt)):
        pv = d.pivot_table(index=["seed", "reaction_id"], columns="direction",
                           values=["predicted", "true"])
        pred_dh = pv[("predicted", "forward")] - pv[("predicted", "reverse")]
        true_dh = pv[("true", "forward")] - pv[("true", "reverse")]
        checks.append(f"- {name} test: MAE of predicted (forward - reverse) against true dh = "
                      f"{np.abs(pred_dh - true_dh).mean():.2f}; mean signed error forward "
                      f"{d.loc[d['direction'] == 'forward', 'err'].mean():+.2f}, reverse "
                      f"{d.loc[d['direction'] == 'reverse', 'err'].mean():+.2f}; MAE on rows "
                      f"with true barrier < 0: "
                      f"{d.loc[d['true'] < 0, 'abs_err'].mean():.2f} (n={int((d['true'] < 0).sum())}).")
    md.append("\n## Pipeline checks\n")
    md.extend(c + "\n" for c in checks)

    (OUT / "analyse_scaffold.md").write_text("# Scaffold gap: analysis of existing runs\n\n"
                                             "Generated by baseline/diagnostics/analyse_scaffold.py; "
                                             "do not edit.\n\n" + "\n".join(md) + "\n")
    print(f"wrote {OUT / 'analyse_scaffold.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Synthetic run folders for the analysis tests (baseline/analysis/make_figures.py).

Writes, under a root directory, a complete set of run folders that follow the run-folder
contract (meta.json, predictions.csv, metrics.json, learning_curve.csv), the fold tables and
count tables the analysis reads, a processed-reactions file and a split config. Nothing here is
real data: barriers, families, types and errors are invented so that every expected aggregate
is known exactly.

Usage (from the repository root):

    python baseline/tests/data/analysis_make_runs.py <root> [--variant full]

Design (300 reactions, 600 rows):

- Families: family_A = reactions 0-59, family_B = 100-139, family_C = 200-219 (too small to
  be tested); every other reaction is ``unlabelled``.
- Reaction types: T01 = 0-79, T02 = 80-149, T03 = 150-209, T04 = 210-259 (tested),
  T05 = 260-299 (not tested).
- Every run gives each test row an error of fixed size c, with alternating sign, so the run's
  test MAE is c exactly (c_forward and c_reverse may differ). Validation rows (reactions
  260-269) carry an error of 100 so that any leak of validation rows into test metrics shows.

Errors c (kcal/mol), k = split seed, s = fold seed:

- random_seed<k> (test reactions 20k .. 20k+29): forward 1 + 0.1k, reverse 2 + 0.1k
  -> MAE 1.5 + 0.1k, mean 1.7, sample std 0.158114.
- random_ungrouped_seed<k> (same test reactions): 1.2 + 0.1k -> mean 1.4.
- scaffold_seed<k> (test reactions 150+10k .. 179+10k): 4 + 0.1k -> mean 4.2.
- lofo_family_A_seed<s>: 3 + s; lofo_family_B_seed<s>: 6 + s.
- loto_T0<i>_seed<s>: 2i + s (i = 1..4).
- mean baseline: 10 (random, random_ungrouped), 11 (scaffold), 12 (family_A), 13 (family_B),
  14 (loto).
- sanity_overfit50 on random_seed0: train 0.1, val 5, test 6; sanity_shuffled: train 9,
  val 10.5, test 10.2.

Variants: ``full``; ``failed`` (full, but loto T02 seed 2 failed, plus a renamed
``__failed_`` directory, ``batch_logs`` and a running run); ``missing_seed`` (full without
the CGR scaffold seed 4 run); ``random_only`` (only random CGR and mean runs; no learning
curves for other regimes); ``tampered`` (full, with a wrong MAE in one metrics.json);
``no_reactions`` (full, without the reactions file).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[3] / "common" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from common import compute_metrics  # noqa: E402

N_RXN = 300
FAMILIES = {"family_A": range(0, 60), "family_B": range(100, 140), "family_C": range(200, 220)}
TYPES = {"T01": range(0, 80), "T02": range(80, 150), "T03": range(150, 210),
         "T04": range(210, 260), "T05": range(260, 300)}
TYPE_KEYS = {"T01": "XH:b1f1", "T02": "XX:b1f1", "T03": "XX:b0f1c1", "T04": "XH:b2f2",
             "T05": "XX:b1f1c2"}
TESTED_TYPES = ["T01", "T02", "T03", "T04"]
TESTED_FAMILIES = ["family_A", "family_B"]
VAL = range(260, 270)
SEEDS5 = [0, 1, 2, 3, 4]
SEEDS3 = [0, 1, 2]
VARIANTS = ("full", "failed", "missing_seed", "random_only", "tampered", "no_reactions")


def rid(i: int) -> str:
    return f"rxn{i:06d}"


def reactions() -> pd.DataFrame:
    fam_of = {i: f for f, r in FAMILIES.items() for i in r}
    type_of = {i: t for t, r in TYPES.items() for i in r}
    rows = []
    for i in range(N_RXN):
        fwd = 50.0 + (i % 37)
        dh = float((i % 11) - 5)
        for direction, barrier, d in (("forward", fwd, dh), ("reverse", fwd - dh, -dh)):
            rows.append({
                "row_id": f"{rid(i)}_{direction[0]}", "reaction_id": rid(i), "group_id": i,
                "direction": direction, "family": fam_of.get(i, "unlabelled"),
                "rxn_type": type_of[i], "rxn_type_key": TYPE_KEYS[type_of[i]],
                "rxn_smiles": f"[CH4:{i % 9 + 1}]>>[CH4:{i % 9 + 1}]", "barrier": barrier,
                "dh": d})
    return pd.DataFrame(rows)


def _rows(rx: pd.DataFrame, ids, split: str, c_f: float, c_r: float, seed: int) -> pd.DataFrame:
    sub = rx[rx["reaction_id"].isin([rid(i) for i in ids])].copy()
    sign = np.where(sub["group_id"] % 2 == 0, 1.0, -1.0)
    c = np.where(sub["direction"] == "forward", c_f, c_r)
    sub["true"] = sub["barrier"]
    sub["predicted"] = sub["barrier"] + sign * c
    sub["split"] = split
    sub["seed"] = seed
    return sub[["row_id", "reaction_id", "family", "rxn_type", "direction", "true", "predicted",
                "split", "seed"]]


def _metrics(pred: pd.DataFrame) -> dict:
    out = {}
    for split in ("test", "val", "train"):
        part = pred[pred["split"] == split]
        if part.empty:
            continue
        out[split] = {"all": compute_metrics(part["true"], part["predicted"])}
        for d in ("forward", "reverse"):
            sub = part[part["direction"] == d]
            out[split][d] = compute_metrics(sub["true"], sub["predicted"])
    return out


def write_run(runs_dir: Path, name: str, meta: dict, pred: pd.DataFrame | None,
              curve: bool) -> Path:
    d = runs_dir / name
    d.mkdir(parents=True)
    base = {"status": "completed", "git_commit": "0123abc", "git_dirty": False,
            "run_time_s": 12.5, "timing": {}, "versions": {"python": "3.12"},
            "test_family": None, "test_type": None, "test_type_key": None}
    (d / "meta.json").write_text(json.dumps({**base, **meta}, indent=2))
    if pred is not None:
        pred.to_csv(d / "predictions.csv", index=False)
        (d / "metrics.json").write_text(json.dumps(_metrics(pred), indent=2))
    if curve:
        ep = np.arange(5)
        pd.DataFrame({"epoch": ep, "train_loss": 1.0 / (ep + 1), "val_loss": 1.2 / (ep + 1) + 0.1,
                      "val_rmse_kcal_mol": 3.0 / (ep + 1) + 1.0, "epoch_time_s": 10.0}
                     ).to_csv(d / "learning_curve.csv", index=False)
    return d


def _split_runs(rx: pd.DataFrame) -> list[tuple]:
    """(regime, split name, fold, fold key, seed, test ids, cgr c_f, cgr c_r, mean c)."""
    out = []
    for k in SEEDS5:
        test = range(20 * k, 20 * k + 30)
        out.append(("random", f"random_seed{k}", None, None, k, test, 1 + 0.1 * k, 2 + 0.1 * k, 10))
        out.append(("random_ungrouped", f"random_ungrouped_seed{k}", None, None, k, test,
                    1.2 + 0.1 * k, 1.2 + 0.1 * k, 10))
        out.append(("scaffold", f"scaffold_seed{k}", None, None, k,
                    range(150 + 10 * k, 180 + 10 * k), 4 + 0.1 * k, 4 + 0.1 * k, 11))
    for s in SEEDS3:
        for fam, base, mean_c in (("family_A", 3, 12), ("family_B", 6, 13)):
            out.append(("lofo", f"lofo_{fam}_seed{s}", fam, None, s, FAMILIES[fam],
                        base + s, base + s, mean_c))
        for i, t in enumerate(TESTED_TYPES, start=1):
            out.append(("loto", f"loto_{t}_seed{s}", t, TYPE_KEYS[t], s, TYPES[t],
                        2 * i + s, 2 * i + s, 14))
    return out


def _fold_tables(results: Path, rx: pd.DataFrame) -> None:
    results.mkdir(parents=True, exist_ok=True)
    fwd = rx[rx["direction"] == "forward"]
    fc = fwd["family"].value_counts()
    fam = pd.DataFrame({"family": fc.index, "n_reactions": fc.values})
    fam["share"] = (fam["n_reactions"] / N_RXN).round(6)
    fam.to_csv(results / "family_counts.csv", index=False)
    lofo = fam[["family", "n_reactions"]].copy()
    lofo["tested"] = lofo["family"].isin(TESTED_FAMILIES)
    lofo["reason"] = np.where(lofo["tested"], "at least lofo_min_family_size (30)",
                              "below lofo_min_family_size (30)")
    lofo.loc[lofo["family"] == "unlabelled", "reason"] = "no RMG family label"
    lofo.to_csv(results / "lofo_folds.csv", index=False)
    rows = []
    for t, r in TYPES.items():
        sub = fwd[fwd["rxn_type"] == t]
        lab = sub[sub["family"] != "unlabelled"]["family"].value_counts()
        rows.append({"rxn_type": t, "rxn_type_key": TYPE_KEYS[t], "n_reactions": len(r),
                     "share": round(len(r) / N_RXN, 6), "n_labelled": int(lab.sum()),
                     "top_family": lab.index[0] if len(lab) else "",
                     "top_family_n": int(lab.iloc[0]) if len(lab) else 0})
    tc = pd.DataFrame(rows)
    tc.to_csv(results / "reaction_type_counts.csv", index=False)
    loto = tc[["rxn_type", "rxn_type_key", "n_reactions"]].copy()
    loto["tested"] = loto["rxn_type"].isin(TESTED_TYPES)
    loto["reason"] = np.where(loto["tested"], "at least 50 reactions", "below 50 reactions")
    loto.to_csv(results / "loto_folds.csv", index=False)


def make(root: str | Path, variant: str = "full") -> dict[str, Path]:
    """Write the synthetic set under ``root``; return the paths the analysis needs."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    root = Path(root)
    runs = root / "runs"
    results = root / "results"
    runs.mkdir(parents=True, exist_ok=True)
    rx = reactions()
    data = root / "reactions.csv"
    if variant != "no_reactions":
        rx.to_csv(data, index=False)
    cfg = root / "split_config.yaml"
    cfg.write_text("random_seeds: [0, 1, 2, 3, 4]\nscaffold_seeds: [0, 1, 2, 3, 4]\n"
                   "lofo_seeds: [0, 1, 2]\nloto_seeds: [0, 1, 2]\nlofo_min_family_size: 30\n")
    _fold_tables(results, rx)

    for regime, split, fold, key, seed, test_ids, c_f, c_r, mean_c in _split_runs(rx):
        if variant == "random_only" and regime != "random":
            continue
        meta = {"seed": seed, "split_name": split, "split_regime": regime,
                "test_family": fold if regime == "lofo" else None,
                "test_type": fold if regime == "loto" else None,
                "test_type_key": key}
        val = _rows(rx, VAL, "val", 100.0, 100.0, seed)
        cgr = pd.concat([val, _rows(rx, test_ids, "test", c_f, c_r, seed)], ignore_index=True)
        name = f"cgr_{regime}__{split}__seed{seed}"
        if variant == "missing_seed" and regime == "scaffold" and seed == 4:
            pass
        elif variant == "failed" and regime == "loto" and fold == "T02" and seed == 2:
            write_run(runs, name, {**meta, "status": "failed", "error": "RuntimeError: boom"},
                      None, curve=False)
            write_run(runs, name + "__failed_20261220T000000Z",
                      {**meta, "status": "failed"}, None, curve=False)
        else:
            write_run(runs, name, meta, cgr, curve=True)
        mean = pd.concat([val, _rows(rx, test_ids, "test", mean_c, mean_c, seed)],
                         ignore_index=True)
        write_run(runs, f"mean__{split}", meta, mean, curve=False)

    if variant != "random_only":
        meta = {"seed": 0, "split_name": "random_seed0", "split_regime": "random"}
        test0 = range(0, 30)
        train = range(110, 160)
        for name, (c_tr, c_va, c_te) in (("sanity_overfit50", (0.1, 5.0, 6.0)),
                                         ("sanity_shuffled", (9.0, 10.5, 10.2))):
            pred = pd.concat([_rows(rx, train, "train", c_tr, c_tr, 0),
                              _rows(rx, VAL, "val", c_va, c_va, 0),
                              _rows(rx, test0, "test", c_te, c_te, 0)], ignore_index=True)
            write_run(runs, f"{name}__random_seed0__seed0", meta, pred, curve=True)

    if variant == "failed":
        (runs / "batch_logs").mkdir()
        (runs / "batch_log.tsv").write_text("time\trun\tstatus\n")
        write_run(runs, "cgr_random__random_seed9__seed9",
                  {"seed": 9, "split_name": "random_seed9", "split_regime": "random",
                   "status": "running"}, None, curve=False)
    if variant == "tampered":
        p = runs / "cgr_random__random_seed0__seed0" / "metrics.json"
        m = json.loads(p.read_text())
        m["test"]["all"]["mae"] = 9.99
        p.write_text(json.dumps(m))
    return {"root": root, "runs": runs, "results": results, "data": data, "split_config": cfg}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("--variant", default="full", choices=VARIANTS)
    args = ap.parse_args(argv)
    paths = make(args.root, args.variant)
    print(f"wrote synthetic runs to {paths['runs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

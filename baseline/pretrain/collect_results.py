"""Collect the pretraining runs next to the matching runs without pretraining.

Usage (from the repository root):

    python baseline/pretrain/collect_results.py

Reads baseline/pretrain/runs/ and, as reference, baseline/runs/cgr_scaffold__* and
baseline/runs/cgr_loto__*_seed0__seed0 (read only). Every metric is recomputed from predictions.csv
with compute_metrics of baseline/src/common.py. Any subset of runs may be present; missing, failed and
incomplete ones are listed. Output in baseline/pretrain/results/:

  scaffold_runs.csv          (a) per split, variant and direction: metrics and paired difference
  scaffold_summary.csv       (a) mean, s.d. over splits and the verdict per variant
  stages.csv                 (b) every stage: test and validation MAE at its own level of theory
  loto_per_type.csv          (c) per type, without pretraining and strict
  loto_summary.csv           (c) MAE pooled over reactions and averaged over types
  no_training_references.csv (d) raw and linearly fitted wB97X-D3 barriers against coupled cluster
  missing_runs.csv           (e) expected runs that are not usable, and why
  TABLES.md                  all of the above as tables (generated, no interpretation)

Conventions as in baseline/analysis/make_tables.py: MAE in kcal/mol on test rows, both directions
unless stated; "a ± b" is mean ± sample standard deviation (ddof = 1); "pooled over reactions" puts the
test rows of all types into one set; "averaged over types" weights every type equally.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
for _p in ("src", "analysis"):
    sys.path.insert(0, str(REPO / "baseline" / _p))
import make_tables as mt  # noqa: E402
from common import SPLIT_PARTS, compute_metrics, load_reactions, load_split  # noqa: E402

PT_RUNS = REPO / "baseline" / "pretrain" / "runs"
REF_RUNS = REPO / "baseline" / "runs"
TARGET_SPLITS = REPO / "baseline" / "splits"
PROCESSED = REPO / "baseline" / "data" / "processed"
OUT = REPO / "baseline" / "pretrain" / "results"

SCAFFOLD_SEEDS = range(5)
FULLLR_SEEDS = (0, 1)
CRITERION = mt.PAPER["criterion_max_mae"]  # 5.57
MATERIAL = 0.5  # kcal/mol, threshold fixed in the design section of README.md
VARIANTS = {"none": "no pretraining", "strict": "strict", "alldft": "alldft",
            "fulllr": "strict, stage 3 with default learning rates"}
LEVELS = {"b97d3": "B97-D3", "wb97xd3": "ωB97X-D3", "cc": "CCSD(T)-F12a", "cc_fulllr": "CCSD(T)-F12a"}


# --------------------------------------------------------------------------------------------
# Expected runs
# --------------------------------------------------------------------------------------------
def loto_targets(splits_dir: Path) -> list[str]:
    return sorted(p.stem for p in splits_dir.glob("loto_T*_seed0.json"))


def expected_runs(splits_dir: Path) -> pd.DataFrame:
    """One row per run of the design's table (and per reference run)."""
    rows = []

    def add(name, where, variant, level, target, set_name):
        rows.append({"run": name, "where": where, "set": set_name, "variant": variant, "level": level,
                     "target": target})

    scaffold = [(f"scaffold_seed{k}", k) for k in SCAFFOLD_SEEDS]
    for kind, targets in (("scaffold", scaffold), ("loto", [(t, 0) for t in loto_targets(splits_dir)])):
        for t, k in targets:
            add(f"cgr_{kind}__{t}__seed{k}", "ref", "none", "cc", t, "reference")
            for level in ("b97d3", "wb97xd3", "cc"):
                add(f"pt_strict_{level}__{t}__seed{k}", "pt", "strict", level, t, f"strict, {kind}")
    for level in ("b97d3", "wb97xd3"):
        add(f"pt_alldft_{level}__seed0", "pt", "alldft", level, "", "alldft, scaffold")
    for t, k in scaffold:
        add(f"pt_alldft_cc__{t}__seed{k}", "pt", "alldft", "cc", t, "alldft, scaffold")
    for k in FULLLR_SEEDS:
        add(f"pt_strict_cc_fulllr__scaffold_seed{k}__seed{k}", "pt", "fulllr", "cc_fulllr",
            f"scaffold_seed{k}", "learning-rate check")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Reading runs
# --------------------------------------------------------------------------------------------
def read_run(run_dir: Path) -> tuple[dict[str, Any] | None, str]:
    """(run, problem): run is None when it cannot be used."""
    if not run_dir.is_dir():
        return None, "missing"
    try:
        meta = json.loads((run_dir / "meta.json").read_text())
    except FileNotFoundError:
        return None, "no meta.json"
    except ValueError:
        return None, "unreadable meta.json"
    if meta.get("status") != "completed":
        error = f": {meta['error']}" if meta.get("error") else ""
        return None, f"status {meta.get('status') or 'unknown'}{error}"
    try:
        pred = pd.read_csv(run_dir / "predictions.csv", dtype=mt.PREDICTION_DTYPES)
    except (OSError, ValueError) as exc:
        return None, f"completed but predictions.csv is not readable ({type(exc).__name__})"
    best_epoch = epochs = np.nan
    try:
        lc = pd.read_csv(run_dir / "learning_curve.csv")
        epochs = int(lc["epoch"].max()) + 1
        best_epoch = int(lc.loc[lc["val_loss"].idxmin(), "epoch"])
    except (OSError, ValueError, KeyError):
        pass
    return {"pred": pred, "meta": meta, "best_epoch": best_epoch, "epochs": epochs,
            "run_time_s": meta.get("run_time_s")}, ""


def mae(run: dict[str, Any] | None, part: str = "test", direction: str = "all") -> float:
    if run is None:
        return np.nan
    m = part_metrics(run, part, direction)["mae"]
    return np.nan if m is None else m


def part_metrics(run: dict[str, Any], part: str, direction: str) -> dict[str, Any]:
    p = run["pred"]
    p = p[p["split"] == part]
    if direction != "all":
        p = p[p["direction"] == direction]
    return compute_metrics(p["true"], p["predicted"])


def same_test_rows(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Same test rows with the same reference values (rounded as written)."""
    x, y = (r["pred"].loc[r["pred"]["split"] == "test"].set_index("row_id")["true"].sort_index()
            for r in (a, b))
    return x.index.equals(y.index) and bool(np.allclose(x, y, atol=1e-5))


def load_all(expected: pd.DataFrame, pt_runs: Path, ref_runs: Path
             ) -> tuple[dict[str, dict], pd.DataFrame, list[str]]:
    """(usable runs by name, table of unusable expected runs, notes)."""
    runs, problems, notes = {}, [], []
    for r in expected.itertuples():
        run, problem = read_run((ref_runs if r.where == "ref" else pt_runs) / r.run)
        if run is None:
            problems.append({"set": r.set, "run": r.run, "problem": problem})
        else:
            runs[r.run] = run
    known = set(expected["run"])
    if pt_runs.is_dir():
        extra = sorted(d.name for d in pt_runs.iterdir()
                       if d.is_dir() and d.name != "batch_logs" and d.name not in known)
        notes += [f"not an expected run, ignored: {n}" for n in extra]
    epochs = {n: r["epochs"] for n, r in runs.items() if r["epochs"] != 50}
    notes += [f"{n}: {e} epochs instead of 50" for n, e in epochs.items()]
    ref_of = {r.target: r.run for r in expected.itertuples() if r.where == "ref"}
    for r in expected.itertuples():
        if r.where == "pt" and r.level in ("cc", "cc_fulllr") and r.run in runs:
            ref = ref_of.get(r.target)
            if ref in runs and not same_test_rows(runs[r.run], runs[ref]):
                notes.append(f"{r.run}: test rows or reference values differ from {ref}; not used")
                problems.append({"set": r.set, "run": r.run, "problem": "test rows differ from the reference run"})
                del runs[r.run]
    return runs, pd.DataFrame(problems, columns=["set", "run", "problem"]), notes


# --------------------------------------------------------------------------------------------
# (a) scaffold
# --------------------------------------------------------------------------------------------
def scaffold_run_name(variant: str, k: int) -> str:
    t = f"scaffold_seed{k}__seed{k}"
    return {"none": f"cgr_scaffold__{t}", "strict": f"pt_strict_cc__{t}",
            "alldft": f"pt_alldft_cc__{t}", "fulllr": f"pt_strict_cc_fulllr__{t}"}[variant]


def scaffold_tables(runs: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for k in SCAFFOLD_SEEDS:
        ref = runs.get(scaffold_run_name("none", k))
        for v in VARIANTS:
            run = runs.get(scaffold_run_name(v, k))
            for d in mt.DIRECTIONS:
                m = part_metrics(run, "test", d) if run else {}
                rows.append({"split": f"scaffold_seed{k}", "seed": k, "variant": v, "direction": d,
                             "n": m.get("n"), "mae": m.get("mae"), "rmse": m.get("rmse"),
                             "within_1": m.get("within_1"),
                             "difference_to_none": mae(run, "test", d) - mae(ref, "test", d)})
    per_split = pd.DataFrame(rows)
    per_split["mae"] = per_split["mae"].astype(float)

    summary = []
    n_all = len(SCAFFOLD_SEEDS)
    for v in VARIANTS:
        s = per_split[(per_split["variant"] == v) & (per_split["direction"] == "all")]
        mean, sd = mt._mean_std(s["mae"])
        d_mean, d_sd = mt._mean_std(s["difference_to_none"])
        n, n_pairs = int(s["mae"].notna().sum()), int(s["difference_to_none"].notna().sum())
        n_lower = int((s["difference_to_none"] < 0).sum())
        rec = {"variant": v, "n_splits": n, "mae_mean": mean, "mae_sd": sd, "n_pairs": n_pairs,
               "difference_mean": d_mean, "difference_sd": d_sd, "n_splits_lower": n_lower}
        rec["at_most_criterion"] = (("yes" if mean <= CRITERION else "no") if n == n_all
                                    else f"not available ({n} of {n_all} splits)")
        if v == "none":
            rec["helps_materially"] = ""
        elif n_pairs < n_all:
            rec["helps_materially"] = f"not available ({n_pairs} of {n_all} pairs)"
        else:
            rec["helps_materially"] = "yes" if d_mean < -MATERIAL and n_lower == n_all else "no"
        summary.append(rec)
    return per_split, pd.DataFrame(summary)


def scaffold_reading(summary: pd.DataFrame) -> str:
    """The case of the design's reading rule that applies."""
    ok = summary.set_index("variant")["at_most_criterion"]
    if ok["strict"] == "yes":
        return f"strict at most {CRITERION}: pretraining explains the gap."
    if ok["strict"] == "no" and ok["alldft"] == "yes":
        return (f"strict above {CRITERION} and alldft at most {CRITERION}: the published level is reached only "
                "when the DFT barriers of the test reactions are part of pretraining.")
    if ok["strict"] == "no" and ok["alldft"] == "no":
        return f"both above {CRITERION}: the gap is not explained by pretraining as implemented here."
    return "not available yet (needs all five splits of both variants)."


# --------------------------------------------------------------------------------------------
# (b) stages
# --------------------------------------------------------------------------------------------
def stage_table(expected: pd.DataFrame, runs: dict[str, dict]) -> pd.DataFrame:
    cols = ["run", "set", "variant", "level", "target", "n_test", "test_mae", "test_mae_forward",
            "test_mae_reverse", "val_mae", "best_epoch", "epochs", "run_time_s", "init_from"]
    rows = []
    for r in expected[expected["where"] == "pt"].itertuples():
        run = runs.get(r.run)
        if run is None:
            continue
        rows.append({
            "run": r.run, "set": r.set, "variant": r.variant, "level": r.level, "target": r.target,
            "n_test": part_metrics(run, "test", "all")["n"], "test_mae": mae(run),
            "test_mae_forward": mae(run, "test", "forward"), "test_mae_reverse": mae(run, "test", "reverse"),
            "val_mae": mae(run, "val"), "best_epoch": run["best_epoch"], "epochs": run["epochs"],
            "run_time_s": run["run_time_s"],
            "init_from": (run["meta"].get("init_from") or {}).get("run_name")})
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------------------------
# (c) leave one type out
# --------------------------------------------------------------------------------------------
def loto_tables(runs: dict[str, dict], targets: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pooled = [], {"none": [], "strict": []}
    for t in targets:
        ref, strict = runs.get(f"cgr_loto__{t}__seed0"), runs.get(f"pt_strict_cc__{t}__seed0")
        some = ref or strict
        rows.append({
            "target": t, "rxn_type": t.split("_")[1],
            "rxn_type_key": some["meta"].get("test_type_key") if some else None,
            "n_test_rows": part_metrics(some, "test", "all")["n"] if some else np.nan,
            **{f"mae_{v}{'' if d == 'all' else '_' + d}": mae(run, "test", d)
               for v, run in (("none", ref), ("strict", strict)) for d in mt.DIRECTIONS},
            "difference": mae(strict) - mae(ref)})
        if ref and strict:  # both or neither, so the pooled numbers are paired
            for v, run in (("none", ref), ("strict", strict)):
                pooled[v].append(run["pred"][run["pred"]["split"] == "test"])
    per_type = pd.DataFrame(rows)
    n_types = len(pooled["none"])
    summary = []
    if n_types:
        both = per_type[per_type["difference"].notna()]
        for d in mt.DIRECTIONS:
            suffix = "" if d == "all" else f"_{d}"
            rec = {"direction": d, "n_types": n_types, "n_types_expected": len(targets)}
            for v in ("none", "strict"):
                p = pd.concat(pooled[v])
                p = p if d == "all" else p[p["direction"] == d]
                rec[f"pooled_{v}"] = compute_metrics(p["true"], p["predicted"])["mae"]
                rec[f"averaged_{v}"] = float(both[f"mae_{v}{suffix}"].mean())
            rec["pooled_difference"] = rec["pooled_strict"] - rec["pooled_none"]
            rec["averaged_difference"] = rec["averaged_strict"] - rec["averaged_none"]
            rec["n_types_lower"] = int((both[f"mae_strict{suffix}"] < both[f"mae_none{suffix}"]).sum())
            rec["narrows_error"] = (("yes" if rec["pooled_difference"] < -MATERIAL else "no")
                                    if n_types == len(targets)
                                    else f"not available ({n_types} of {len(targets)} types)")
            summary.append(rec)
    return per_type, pd.DataFrame(summary, columns=[
        "direction", "n_types", "n_types_expected", "pooled_none", "pooled_strict", "pooled_difference",
        "averaged_none", "averaged_strict", "averaged_difference", "n_types_lower", "narrows_error"])


# --------------------------------------------------------------------------------------------
# (d) references without training
# --------------------------------------------------------------------------------------------
def reference_table(splits_dir: Path, targets: list[str], processed: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(per target, pooled over LOTO targets, note). The fit is ordinary least squares of the
    coupled-cluster on the wB97X-D3 barrier over the training rows (both directions) of the split."""
    cols = ["target", "regime", "n_train_rows", "n_test_rows", "mae_raw", "mae_linear_fit", "slope", "intercept"]
    paths = [processed / "reactions.csv", processed / "reactions_wb97xd3.csv"]
    empty = pd.DataFrame(columns=cols)
    if not all(p.is_file() for p in paths):
        return empty, pd.DataFrame(), "processed tables not found; run prepare.py and prepare_dft.py"
    cc, dft = (load_reactions(p).set_index("row_id") for p in paths)
    df = pd.DataFrame({"reaction_id": cc["reaction_id"], "cc": cc["barrier"], "dft": dft["barrier"].reindex(cc.index)})
    if df["dft"].isna().any() or len(dft) != len(cc):
        raise ValueError("the two processed tables hold different rows")
    rows, pool = [], []
    for t in targets:
        path = splits_dir / f"{t}.json"
        if not path.is_file():
            continue
        split = load_split(path)
        part = {p: df[df["reaction_id"].isin(set(split[p]))] for p in SPLIT_PARTS}
        slope, intercept = np.polyfit(part["train"]["dft"], part["train"]["cc"], 1)
        test = part["test"].assign(fit=lambda x: slope * x["dft"] + intercept)
        rows.append({"target": t, "regime": split["regime"], "n_train_rows": len(part["train"]),
                     "n_test_rows": len(test), "mae_raw": compute_metrics(test["cc"], test["dft"])["mae"],
                     "mae_linear_fit": compute_metrics(test["cc"], test["fit"])["mae"],
                     "slope": slope, "intercept": intercept})
        if split["regime"] == "loto":
            pool.append(test)
    table = pd.DataFrame(rows, columns=cols)
    agg = []
    for regime, g in table.groupby("regime", sort=False):
        rec = {"regime": regime, "n_splits": len(g)}
        for c in ("mae_raw", "mae_linear_fit"):
            rec[f"{c}_mean"], rec[f"{c}_sd"] = mt._mean_std(g[c])
        if regime == "loto":
            p = pd.concat(pool)
            rec["mae_raw_pooled"] = compute_metrics(p["cc"], p["dft"])["mae"]
            rec["mae_linear_fit_pooled"] = compute_metrics(p["cc"], p["fit"])["mae"]
        agg.append(rec)
    return table, pd.DataFrame(agg), ""


# --------------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------------
def signed(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:+.2f}"


def cell(x) -> str:
    return "" if x is None or pd.isna(x) else str(int(x)) if isinstance(x, (float, np.floating)) else str(x)


def tables_md(t: dict[str, Any]) -> str:
    out = ["# Tables of the DFT pretraining check", "",
           "Generated by `baseline/pretrain/collect_results.py`; do not edit. Design and reading rules: "
           "`baseline/pretrain/README.md`. MAE in kcal/mol on test rows, both directions unless stated; "
           "a ± b is mean ± sample s.d. (ddof = 1); differences are with minus without pretraining, "
           "negative = lower error with pretraining; n/a = run not available.", ""]
    n_exp, n_ok = t["n_expected"], t["n_usable"]
    out += [f"Usable runs: {n_ok} of {n_exp} expected (section e).", "",
            "## (a) Scaffold splits: test MAE against coupled cluster", ""]
    ps = t["scaffold_runs"]
    rows = []
    for d in mt.DIRECTIONS:
        for split, g in ps[ps["direction"] == d].groupby("split"):
            g = g.set_index("variant")
            rows.append([split, d, *(mt.fmt(g.loc[v, "mae"]) for v in VARIANTS),
                         *(signed(g.loc[v, "difference_to_none"]) for v in VARIANTS if v != "none"),
                         signed(g.loc["fulllr", "mae"] - g.loc["strict", "mae"])])
    out += [mt.md_table(["split", "rows", "none", "strict", "alldft", "strict, default lr",
                         "strict - none", "alldft - none", "strict, default lr - none",
                         "strict, default lr - strict"], rows), ""]
    rows = [[VARIANTS[r.variant], r.n_splits, mt.fmt_pm(r.mae_mean, r.mae_sd), r.at_most_criterion,
             "" if r.variant == "none" else
             ("n/a" if pd.isna(r.difference_mean) else f"{signed(r.difference_mean)} ± {mt.fmt(r.difference_sd)}"),
             "" if r.variant == "none" else f"{r.n_splits_lower} of {r.n_pairs}", r.helps_materially]
            for r in t["scaffold_summary"].itertuples()]
    out += [mt.md_table(["variant", "splits", "MAE", f"mean at most {CRITERION}", "paired difference",
                         "splits lower", f"helps materially (more than {MATERIAL} lower, all splits lower)"], rows),
            "", f"Reading rule of the design: {t['scaffold_reading']}", ""]

    out += ["## (b) Stages: MAE of every stage at its own level of theory", "",
            "Test rows are those of the stage's own split: for B97-D3 the held-out B97-D3 reactions, which are "
            "not the test reactions of the target split; the shared alldft stages have no test rows. "
            "Best epoch is 0-based.", ""]
    st = t["stages"]
    if st.empty:
        out += ["No completed stage.", ""]
    else:
        rows = [[r.run, LEVELS[r.level], r.n_test, mt.fmt(r.test_mae), mt.fmt(r.test_mae_forward),
                 mt.fmt(r.test_mae_reverse), mt.fmt(r.val_mae), cell(r.best_epoch), cell(r.epochs),
                 mt.fmt(r.run_time_s, 0)] for r in st.itertuples()]
        out += [mt.md_table(["run", "level", "test rows", "test MAE", "forward", "reverse", "val MAE",
                             "best epoch", "epochs", "run time (s)"], rows), ""]

    out += ["## (c) Leave one type out, seed 0", ""]
    rows = [[r.rxn_type, f"`{r.rxn_type_key}`" if r.rxn_type_key else "", cell(r.n_test_rows),
             mt.fmt(r.mae_none), mt.fmt(r.mae_strict), signed(r.difference)] for r in t["loto_per_type"].itertuples()]
    out += [mt.md_table(["type", "key", "test rows", "none", "strict", "strict - none"], rows), ""]
    ls = t["loto_summary"]
    if ls.empty:
        out += ["Pooled values: not available yet (no type with both runs).", ""]
    else:
        rows = [[r.direction, f"{r.n_types} of {r.n_types_expected}", mt.fmt(r.pooled_none), mt.fmt(r.pooled_strict),
                 signed(r.pooled_difference), mt.fmt(r.averaged_none), mt.fmt(r.averaged_strict),
                 signed(r.averaged_difference), r.n_types_lower] for r in ls.itertuples()]
        verdict = ls.loc[ls["direction"] == "all", "narrows_error"].iloc[0]
        out += ["Types with both runs only.", "",
                mt.md_table(["rows", "types", "pooled: none", "pooled: strict", "difference", "averaged: none",
                             "averaged: strict", "difference", "types lower"], rows), "",
                f"Strict pretraining narrows the error on unseen types (pooled MAE lower by more than {MATERIAL}): "
                f"{verdict}.", ""]

    out += ["## (d) References that need no training", "",
            "ωB97X-D3 barrier against the coupled-cluster barrier on the test rows: raw, and after an ordinary "
            "least-squares fit on the training rows of the split (both directions).", ""]
    if t["references"].empty:
        out += [f"Not available: {t['references_note'] or 'no split files found'}.", ""]
    else:
        rows = [[r.target, r.n_test_rows, mt.fmt(r.mae_raw), mt.fmt(r.mae_linear_fit), f"{r.slope:.3f}",
                 mt.fmt(r.intercept)] for r in t["references"].itertuples()]
        out += [mt.md_table(["target split", "test rows", "raw", "linear fit", "slope", "intercept"], rows), ""]
        for r in t["references_summary"].to_dict("records"):
            line = (f"- {r['regime']}, {r['n_splits']} splits: raw {mt.fmt_pm(r['mae_raw_mean'], r['mae_raw_sd'])}, "
                    f"linear fit {mt.fmt_pm(r['mae_linear_fit_mean'], r['mae_linear_fit_sd'])}")
            if r["regime"] == "loto":
                line += (f" (averaged over types); pooled over reactions: raw {mt.fmt(r['mae_raw_pooled'])}, "
                         f"linear fit {mt.fmt(r['mae_linear_fit_pooled'])}")
            out.append(line)
        out.append("")

    out += ["## (e) Missing, failed and incomplete runs", ""]
    miss = t["missing"]
    if miss.empty:
        out += ["None.", ""]
    else:
        out += [mt.md_table(["set", "run", "problem"], miss.astype(str).values.tolist()), ""]
    if t["notes"]:
        out += ["Notes:", "", *(f"- {n}" for n in t["notes"]), ""]
    return "\n".join(out)


def collect(pt_runs: Path, ref_runs: Path, splits_dir: Path, processed: Path, out_dir: Path) -> dict[str, Any]:
    expected = expected_runs(splits_dir)
    runs, missing, notes = load_all(expected, pt_runs, ref_runs)
    loto = loto_targets(splits_dir)
    t: dict[str, Any] = {"n_expected": len(expected), "n_usable": len(runs), "missing": missing, "notes": notes}
    t["scaffold_runs"], t["scaffold_summary"] = scaffold_tables(runs)
    t["scaffold_reading"] = scaffold_reading(t["scaffold_summary"])
    t["stages"] = stage_table(expected, runs)
    t["loto_per_type"], t["loto_summary"] = loto_tables(runs, loto)
    t["references"], t["references_summary"], t["references_note"] = reference_table(
        splits_dir, [f"scaffold_seed{k}" for k in SCAFFOLD_SEEDS] + loto, processed)
    for key, name in (("scaffold_runs", "scaffold_runs"), ("scaffold_summary", "scaffold_summary"),
                      ("stages", "stages"), ("loto_per_type", "loto_per_type"), ("loto_summary", "loto_summary"),
                      ("references", "no_training_references"), ("missing", "missing_runs")):
        mt.write_csv(t[key], out_dir / f"{name}.csv")
    (out_dir / "TABLES.md").write_text(tables_md(t))
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=PT_RUNS)
    ap.add_argument("--reference-runs-dir", type=Path, default=REF_RUNS)
    ap.add_argument("--splits-dir", type=Path, default=TARGET_SPLITS)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args(argv)
    t = collect(args.runs_dir, args.reference_runs_dir, args.splits_dir, args.processed_dir, args.out_dir)
    print(f"{t['n_usable']} of {t['n_expected']} expected runs usable, {len(t['missing'])} listed as missing or "
          f"unusable; wrote {args.out_dir}/TABLES.md and 7 CSV files")
    for n in t["notes"]:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

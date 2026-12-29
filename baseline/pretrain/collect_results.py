"""Collect the pretraining runs next to the matching runs without pretraining.

Usage (from the repository root):

    python baseline/pretrain/collect_results.py

Reads baseline/pretrain/runs/ and, as reference, baseline/runs/cgr_scaffold__* and
baseline/runs/cgr_loto__* (read only). Every metric is recomputed from predictions.csv
with compute_metrics of common/src/common.py. Any subset of runs may be present; missing, failed and
incomplete ones are listed. Output in baseline/pretrain/results/:

  scaffold_runs.csv          (a) per split, variant and direction: metrics and paired difference
  scaffold_summary.csv       (a) mean, s.d. over splits and the verdict per variant
  stages.csv                 (b) every stage: test and validation MAE at its own level of theory
  loto_runs.csv              (c) per type, seed and direction, without pretraining and strict
  loto_per_type.csv          (c) per type: mean and s.d. over seeds
  loto_summary.csv           (c) MAE pooled over reactions and averaged over types, per seed and mean
  match_groups.csv           (d) test MAE of reactions with and without a B97-D3 match
  no_training_references.csv (e) raw and linearly fitted wB97X-D3 barriers against coupled cluster
  missing_runs.csv           (f) expected runs that are not usable, and why
  TABLES.md                  all of the above as tables (generated, no interpretation)

Conventions as in baseline/analysis/make_tables.py: MAE in kcal/mol on test rows, both directions
unless stated; "a ± b" is mean ± sample standard deviation (ddof = 1); "pooled over reactions" puts the
test rows of all types into one set; "averaged over types" weights every type equally. Leave one type out has three seeds: pooling and
averaging are done within a seed, then mean and s.d. are taken over seeds. Only (type, seed) pairs with
both runs enter the summaries and the paired differences.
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
for _p in (REPO / "common" / "src", REPO / "baseline" / "analysis"):
    sys.path.insert(0, str(_p))
import make_tables as mt  # noqa: E402
from common import SPLIT_PARTS, compute_metrics, load_reactions, load_split  # noqa: E402

PT_RUNS = REPO / "baseline" / "pretrain" / "runs"
REF_RUNS = REPO / "baseline" / "runs"
TARGET_SPLITS = REPO / "common" / "splits"
PROCESSED = REPO / "common" / "data" / "processed"
OUT = REPO / "baseline" / "pretrain" / "results"

SCAFFOLD_SEEDS = range(5)
LOTO_SEEDS = (0, 1, 2)
FULLLR_SEEDS = (0, 1)
CRITERION = mt.PAPER["criterion_max_mae"]  # 5.57
MATERIAL = 0.5  # kcal/mol, threshold fixed in the design section of README.md
VARIANTS = {"none": "no pretraining", "strict": "strict", "alldft": "alldft",
            "fulllr": "strict, stage 3 with default learning rates"}
LEVELS = {"b97d3": "B97-D3", "wb97xd3": "ωB97X-D3", "cc": "CCSD(T)-F12a", "cc_fulllr": "CCSD(T)-F12a"}


# --------------------------------------------------------------------------------------------
# Expected runs
# --------------------------------------------------------------------------------------------
def loto_targets(splits_dir: Path) -> list[tuple[str, int]]:
    """(split name, seed) of every leave-one-type-out split."""
    return [(p.stem, k) for k in LOTO_SEEDS for p in sorted(splits_dir.glob(f"loto_T*_seed{k}.json"))]


def expected_runs(splits_dir: Path) -> pd.DataFrame:
    """One row per run of the design's table (and per reference run)."""
    rows = []

    def add(name, where, variant, level, target, set_name):
        rows.append({"run": name, "where": where, "set": set_name, "variant": variant, "level": level,
                     "target": target})

    scaffold = [(f"scaffold_seed{k}", k) for k in SCAFFOLD_SEEDS]
    for kind, targets in (("scaffold", scaffold), ("loto", loto_targets(splits_dir))):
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
        for d in ("forward", "reverse"):
            x = per_split[(per_split["variant"] == v) & (per_split["direction"] == d)]
            rec[f"mae_{d}_mean"], rec[f"mae_{d}_sd"] = mt._mean_std(x["mae"])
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
def test_rows(run: dict[str, Any]) -> pd.DataFrame:
    return run["pred"][run["pred"]["split"] == "test"]


def loto_pair(runs: dict[str, dict], target: str, k: int) -> tuple[dict | None, dict | None]:
    return runs.get(f"cgr_loto__{target}__seed{k}"), runs.get(f"pt_strict_cc__{target}__seed{k}")


def loto_runs_table(runs: dict[str, dict], targets: list[tuple[str, int]]) -> pd.DataFrame:
    rows = []
    for t, k in targets:
        ref, strict = loto_pair(runs, t, k)
        some = ref or strict
        for d in mt.DIRECTIONS:
            rows.append({"target": t, "rxn_type": t.split("_")[1], "seed": k,
                         "rxn_type_key": some["meta"].get("test_type_key") if some else None, "direction": d,
                         "n_test_rows": part_metrics(some, "test", d)["n"] if some else np.nan,
                         "mae_none": mae(ref, "test", d), "mae_strict": mae(strict, "test", d),
                         "difference": mae(strict, "test", d) - mae(ref, "test", d)})
    return pd.DataFrame(rows, columns=["target", "rxn_type", "seed", "rxn_type_key", "direction", "n_test_rows",
                                       "mae_none", "mae_strict", "difference"])


def loto_per_type(loto_runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and s.d. over the seeds present; the difference uses the seeds with both runs."""
    rows = []
    for t, g in loto_runs[loto_runs["direction"] == "all"].groupby("rxn_type", sort=True):
        rec = {"rxn_type": t, "rxn_type_key": next((x for x in g["rxn_type_key"] if x), None),
               "n_test_rows": g["n_test_rows"].max()}
        for c in ("mae_none", "mae_strict", "difference"):
            rec[f"{c}_mean"], rec[f"{c}_sd"] = mt._mean_std(g[c])
            rec[f"n_seeds_{c.removeprefix('mae_')}"] = int(g[c].notna().sum())
        rows.append(rec)
    return pd.DataFrame(rows, columns=["rxn_type", "rxn_type_key", "n_test_rows", "mae_none_mean", "mae_none_sd",
                                       "n_seeds_none", "mae_strict_mean", "mae_strict_sd", "n_seeds_strict",
                                       "difference_mean", "difference_sd", "n_seeds_difference"])


LOTO_VALUES = [f"{how}_{x}" for how in ("pooled", "averaged") for x in ("none", "strict", "difference")]


def loto_summary_table(runs: dict[str, dict], targets: list[tuple[str, int]]) -> pd.DataFrame:
    """One row per seed and direction (types with both runs), then mean and s.d. over the seeds."""
    rows = []
    for k in LOTO_SEEDS:
        pairs = [loto_pair(runs, t, s) for t, s in targets if s == k]
        both = [p for p in pairs if p[0] and p[1]]
        if not both:
            continue
        for d in mt.DIRECTIONS:
            rec = {"seed": str(k), "direction": d, "n_types": len(both), "n_types_expected": len(pairs)}
            for i, v in enumerate(("none", "strict")):
                pooled = mt._subset(pd.concat([test_rows(p[i]) for p in both]), d)
                rec[f"pooled_{v}"] = compute_metrics(pooled["true"], pooled["predicted"])["mae"]
                rec[f"averaged_{v}"] = float(np.mean([mae(p[i], "test", d) for p in both]))
            for how in ("pooled", "averaged"):
                rec[f"{how}_difference"] = rec[f"{how}_strict"] - rec[f"{how}_none"]
            rec["n_types_lower"] = sum(mae(b, "test", d) < mae(a, "test", d) for a, b in both)
            rows.append(rec)
    per_seed = pd.DataFrame(rows, columns=["seed", "direction", "n_types", "n_types_expected", *LOTO_VALUES,
                                           "n_types_lower"])
    out = []
    for d in mt.DIRECTIONS:
        g = per_seed[per_seed["direction"] == d]
        if len(g):
            stats = {c: mt._mean_std(g[c]) for c in LOTO_VALUES}
            out += [{"seed": what, "direction": d, "n_types": g["n_types"].sum(),
                     "n_types_expected": len(targets), **{c: v[i] for c, v in stats.items()}}
                    for i, what in enumerate(("mean", "sd"))]
    return pd.concat([per_seed, pd.DataFrame(out)], ignore_index=True) if out else per_seed


def loto_verdict(summary: pd.DataFrame) -> str:
    """The design's rule on the mean over the seeds present of the pooled paired difference."""
    s = summary[summary["direction"] == "all"].set_index("seed")
    if s.empty:
        return "not available yet (no chain with both runs)"
    seeds = [x for x in s.index if x not in ("mean", "sd")]
    m = s.loc["mean"]
    n_full = sum(s.loc[x, "n_types"] == s.loc[x, "n_types_expected"] for x in seeds)
    verdict = "yes" if m["pooled_difference"] < -MATERIAL else "no"
    if m["n_types"] < m["n_types_expected"]:
        verdict += ", provisional"
    return (f"{verdict} (mean difference {signed(m['pooled_difference'])} over {len(seeds)} of {len(LOTO_SEEDS)} "
            f"seeds, {n_full} of them with all types; {int(m['n_types'])} of {int(m['n_types_expected'])} chains)")


# --------------------------------------------------------------------------------------------
# (d) test reactions with and without a B97-D3 match
# --------------------------------------------------------------------------------------------
GROUPS = {True: "with match", False: "without match"}


def matched_cc_reactions(processed: Path) -> tuple[set[str] | None, str]:
    """Coupled-cluster reaction IDs named in cc_match of the B97-D3 table; (None, note) without it."""
    path = processed / "reactions_b97d3.csv"
    if not path.is_file():
        return None, f"{path.name} not found; run prepare_dft.py"
    col = pd.read_csv(path, usecols=["cc_match"], dtype=str, keep_default_na=False)["cc_match"]
    return {r for m in col.unique() if m for r in m.split(";")}, ""


def match_table(runs: dict[str, dict], targets: list[tuple[str, int]], matched: set[str]) -> pd.DataFrame:
    """MAE per group: scaffold per split, LOTO per seed (pooled over the types with both runs), and
    mean and s.d. over splits or seeds. Differences are paired."""
    rows = []

    def add(set_name, replicate, frames):
        """frames: variant -> test rows (None = run not available)."""
        for flag, group in GROUPS.items():
            rec = {"set": set_name, "replicate": replicate, "group": group}
            for v, f in frames.items():
                if f is None:
                    continue
                f = f[f["reaction_id"].isin(matched) == flag]
                rec["n_rows"] = len(f)
                m = compute_metrics(f["true"], f["predicted"])["mae"]
                rec[v] = np.nan if m is None else m
            for v in ("strict", "alldft"):
                rec[f"{v}_difference"] = rec.get(v, np.nan) - rec.get("none", np.nan)
            rows.append(rec)

    for k in SCAFFOLD_SEEDS:
        found = {v: runs.get(scaffold_run_name(v, k)) for v in ("none", "strict", "alldft")}
        if any(found.values()):
            add("scaffold", f"seed {k}", {v: test_rows(x) if x else None for v, x in found.items()})
    for k in LOTO_SEEDS:
        both = [p for p in (loto_pair(runs, t, s) for t, s in targets if s == k) if p[0] and p[1]]
        if both:
            add("loto", f"seed {k}", {v: pd.concat([test_rows(p[i]) for p in both])
                                      for i, v in enumerate(("none", "strict"))})
    values = ["none", "strict", "alldft", "strict_difference", "alldft_difference"]
    df = pd.DataFrame(rows, columns=["set", "replicate", "group", "n_rows", *values])
    df[values] = df[values].astype(float)
    out = []
    for (set_name, group), g in df.groupby(["set", "group"], sort=False):
        stats = {c: mt._mean_std(g[c]) for c in values}
        out += [{"set": set_name, "replicate": what, "group": group, **{c: v[i] for c, v in stats.items()}}
                for i, what in enumerate(("mean", "sd"))]
    return pd.concat([df, pd.DataFrame(out)], ignore_index=True) if out else df


# --------------------------------------------------------------------------------------------
# (e) references without training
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


def signed_pm(mean, sd) -> str:
    return "n/a" if mean is None or pd.isna(mean) else f"{signed(mean)} ± {mt.fmt(sd)}"


def cell(x) -> str:
    return "" if x is None or pd.isna(x) else str(int(x)) if isinstance(x, (float, np.floating)) else str(x)


def tables_md(t: dict[str, Any]) -> str:
    out = ["# Tables of the DFT pretraining check", "",
           "Generated by `baseline/pretrain/collect_results.py`; do not edit. Design and reading rules: "
           "`baseline/pretrain/README.md`. MAE in kcal/mol on test rows, both directions unless stated; "
           "a ± b is mean ± sample s.d. (ddof = 1); differences are with minus without pretraining, "
           "negative = lower error with pretraining; n/a = run not available.", ""]
    n_exp, n_ok = t["n_expected"], t["n_usable"]
    out += [f"Usable runs: {n_ok} of {n_exp} expected (section f).", "",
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
             "" if r.variant == "none" else f"{r.n_splits_lower} of {r.n_pairs}",
             mt.fmt_pm(r.mae_forward_mean, r.mae_forward_sd), mt.fmt_pm(r.mae_reverse_mean, r.mae_reverse_sd),
             r.helps_materially]
            for r in t["scaffold_summary"].itertuples()]
    out += [mt.md_table(["variant", "splits", "MAE", f"mean at most {CRITERION}", "paired difference",
                         "splits lower", "MAE forward", "MAE reverse", f"helps materially (more than {MATERIAL} lower, all splits lower)"], rows),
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

    lr = t["loto_runs"]
    n_chains = int(lr.loc[lr["direction"] == "all", "difference"].notna().sum())
    out += ["## (c) Leave one type out", "",
            f"Chains with both runs (without pretraining and strict stage 3): {n_chains} of {t['n_loto']}. "
            "Per type: mean ± s.d. over the seeds present of each model; the difference uses only seeds with both "
            "runs, so with missing seeds it need not equal the difference of the two means.", ""]
    rows = [[r.rxn_type, f"`{r.rxn_type_key}`" if r.rxn_type_key else "", cell(r.n_test_rows),
             mt.fmt_pm(r.mae_none_mean, r.mae_none_sd), mt.fmt_pm(r.mae_strict_mean, r.mae_strict_sd),
             signed_pm(r.difference_mean, r.difference_sd),
             f"{r.n_seeds_none} / {r.n_seeds_strict} / {r.n_seeds_difference}"]
            for r in t["loto_per_type"].itertuples()]
    out += [mt.md_table(["type", "key", "test rows", "none", "strict", "strict - none",
                         "seeds (none / strict / both)"], rows), ""]
    ls = t["loto_summary"]
    if ls.empty:
        out += ["Pooled values: not available yet (no chain with both runs).", ""]
    else:
        rows = []
        for d in mt.DIRECTIONS:
            g = ls[ls["direction"] == d].set_index("seed")
            for seed in g.index.drop("sd"):
                x, sd = g.loc[seed], g.loc["sd"]
                def show(c, f=mt.fmt, f_pm=mt.fmt_pm):
                    return f_pm(x[c], sd[c]) if seed == "mean" else f(x[c])
                rows.append([seed if seed != "mean" else "mean ± s.d.", d,
                             f"{int(x['n_types'])} of {int(x['n_types_expected'])}",
                             show("pooled_none"), show("pooled_strict"), show("pooled_difference", signed, signed_pm),
                             show("averaged_none"), show("averaged_strict"),
                             show("averaged_difference", signed, signed_pm), cell(x["n_types_lower"])])
        out += ["Only types with both runs in a seed enter that seed's row (chains = types, summed over seeds in "
                "the mean rows). While types are missing, seeds may cover different types.", "",
                mt.md_table(["seed", "rows", "chains", "pooled: none", "pooled: strict", "difference",
                             "averaged: none", "averaged: strict", "difference", "types lower"], rows), ""]
    out += [f"Strict pretraining narrows the error on unseen types (mean over seeds of the pooled MAE lower by more "
            f"than {MATERIAL}, paired): {t['loto_verdict']}.", ""]

    out += ["## (d) Test reactions with and without a B97-D3 match", "",
            "A coupled-cluster reaction has a match when a B97-D3 reaction has the same connectivity key, forward or "
            "reversed (`cc_match`). LOTO: pooled over the types with both runs. Differences are paired.", ""]
    mg = t["match_groups"]
    if t["match_note"] or mg.empty:
        out += [f"Not available: {t['match_note'] or 'no usable run'}.", ""]
    for set_name, title in (("scaffold", "Scaffold splits"), ("loto", "Leave one type out")):
        g = mg[mg["set"] == set_name]
        if g.empty:
            if not t["match_note"] and len(mg):
                out += [f"{title}: not available yet.", ""]
            continue
        cols = ["none", "strict", "strict_difference"]
        cols += ["alldft", "alldft_difference"] if set_name == "scaffold" else []
        rows = []
        for group in GROUPS.values():
            x = g[g["group"] == group].set_index("replicate")
            for rep in x.index.drop("sd"):
                row = [rep if rep != "mean" else "mean ± s.d.", group, cell(x.loc[rep, "n_rows"])]
                for c in cols:
                    f, f_pm = (signed, signed_pm) if c.endswith("difference") else (mt.fmt, mt.fmt_pm)
                    row.append(f_pm(x.loc[rep, c], x.loc["sd", c]) if rep == "mean" else f(x.loc[rep, c]))
                rows.append(row)
        heads = [c.replace("_difference", " - none") for c in cols]
        out += [f"{title}:", "", mt.md_table(["split" if set_name == "scaffold" else "seed", "test reactions",
                                             "test rows", *heads], rows), ""]

    out += ["## (e) References that need no training", "",
            "ωB97X-D3 barrier against the coupled-cluster barrier on the test rows: raw, and after an ordinary "
            "least-squares fit on the training rows of the split (both directions). Leave one type out: seed 0 "
            "(the test rows are the same for every seed).", ""]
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

    out += ["## (f) Missing, failed and incomplete runs", ""]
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
    t["n_loto"] = len(loto)
    t["loto_runs"] = loto_runs_table(runs, loto)
    t["loto_per_type"] = loto_per_type(t["loto_runs"])
    t["loto_summary"] = loto_summary_table(runs, loto)
    t["loto_verdict"] = loto_verdict(t["loto_summary"])
    matched, t["match_note"] = matched_cc_reactions(processed)
    t["match_groups"] = match_table(runs, loto if matched is not None else [], matched or set())
    if matched is None:
        t["match_groups"] = t["match_groups"].iloc[:0]
    t["references"], t["references_summary"], t["references_note"] = reference_table(
        splits_dir, [f"scaffold_seed{k}" for k in SCAFFOLD_SEEDS] + [n for n, k in loto if k == 0], processed)
    files = (("scaffold_runs", "scaffold_runs"), ("scaffold_summary", "scaffold_summary"),
                      ("stages", "stages"), ("loto_runs", "loto_runs"),
             ("loto_per_type", "loto_per_type"), ("loto_summary", "loto_summary"),
             ("match_groups", "match_groups"),
                      ("references", "no_training_references"), ("missing", "missing_runs"))
    t["n_files"] = len(files)
    for key, name in files:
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
          f"unusable; wrote {args.out_dir}/TABLES.md and {t['n_files']} CSV files")
    for n in t["notes"]:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

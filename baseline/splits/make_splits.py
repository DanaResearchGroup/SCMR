"""Make (or check) the train/val/test splits of the processed RDB7 reactions.

Run from the repository root:

    python baseline/splits/make_splits.py            # write all split files
    python baseline/splits/make_splits.py --check    # re-verify every split file

Input:  baseline/data/processed/reactions.csv (from baseline/data/prepare.py)
        baseline/splits/split_config.yaml
Output: baseline/splits/<name>.json, baseline/results/lofo_folds.csv

Regimes
  random            duplicate groups shuffled with the seed, then train/val/test
                    filled to the ratios.
  random_ungrouped  the same with single reactions as the unit (duplicate groups
                    ignored); only to measure duplicate leakage.
  scaffold          Bemis-Murcko scaffold of the forward reactant; the unit is the
                    connected component of (same scaffold) or (same duplicate
                    group); assignment as in Chemprop v1 ``scaffold_balanced``.
  lofo              leave one RMG family out: test = that family, other-family
                    reactions in a duplicate group with a test reaction are
                    excluded, val drawn from the remaining groups.

All lists hold reaction IDs; the forward and reverse rows of a reaction follow
its ID. Split files are made once: existing files are not overwritten unless
--force is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

DEFAULT_REACTIONS = Path("baseline/data/processed/reactions.csv")
DEFAULT_CONFIG = Path("baseline/splits/split_config.yaml")
DEFAULT_OUT_DIR = Path("baseline/splits")
DEFAULT_RESULTS_DIR = Path("baseline/results")
REGIMES = ("random", "random_ungrouped", "scaffold", "lofo")
# Label given by baseline/data/prepare.py to reactions without an RMG family. It is not a
# family: such reactions are never a LOFO test fold (they stay in the training pool).
NO_FAMILY_LABEL = "unlabelled"
PARTS = ("train", "val", "test")

CONFIG_DEFAULTS = {
    "ratios": [0.85, 0.05, 0.10],
    "random_seeds": [0, 1, 2, 3, 4],
    "scaffold_seeds": [0, 1, 2, 3, 4],
    "lofo_seeds": [0, 1, 2],
    "lofo_min_family_size": 100,
    "lofo_test_families": None,
    "lofo_val_scheme": "random_fraction",
    "lofo_val_fraction": 0.10,
    "lofo_val_family": None,
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(path: Path) -> dict:
    cfg = dict(CONFIG_DEFAULTS)
    if path is not None and Path(path).exists():
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    unknown = set(cfg) - set(CONFIG_DEFAULTS)
    if unknown:
        raise SystemExit(f"make_splits.py: unknown config keys: {', '.join(sorted(unknown))}")
    if len(cfg["ratios"]) != 3 or abs(sum(cfg["ratios"]) - 1.0) > 1e-6:
        raise SystemExit("make_splits.py: ratios must be three numbers that sum to 1")
    if cfg["lofo_val_scheme"] not in ("random_fraction", "family"):
        raise SystemExit("make_splits.py: lofo_val_scheme must be random_fraction or family")
    if cfg["lofo_val_scheme"] == "family" and not cfg["lofo_val_family"]:
        raise SystemExit("make_splits.py: lofo_val_scheme 'family' needs lofo_val_family")
    return cfg


class Data:
    """One entry per reaction (taken from the forward row)."""

    def __init__(self, reactions_path: Path):
        df = pd.read_csv(reactions_path, dtype={"reaction_id": str, "family": str, "row_id": str},
                         keep_default_na=False)
        required = {"reaction_id", "group_id", "direction", "family", "rxn_smiles"}
        if not required <= set(df.columns):
            raise SystemExit(f"make_splits.py: {reactions_path} lacks columns "
                             f"{sorted(required - set(df.columns))}")
        fwd = df[df["direction"] == "forward"].drop_duplicates("reaction_id")
        if set(fwd["reaction_id"]) != set(df["reaction_id"]):
            raise SystemExit("make_splits.py: some reactions have no forward row")
        fwd = fwd.sort_values("reaction_id").reset_index(drop=True)
        self.path = Path(reactions_path)
        self.sha256 = sha256_file(reactions_path)
        self.ids: list[str] = fwd["reaction_id"].tolist()
        self.group = dict(zip(fwd["reaction_id"], fwd["group_id"].astype(int)))
        self.family = dict(zip(fwd["reaction_id"], fwd["family"]))
        self.smiles = dict(zip(fwd["reaction_id"], fwd["rxn_smiles"]))
        self._scaffold: dict[str, str] | None = None

    def groups(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = defaultdict(list)
        for rid in self.ids:
            out[self.group[rid]].append(rid)
        return out

    @property
    def scaffold(self) -> dict[str, str]:
        if self._scaffold is None:
            self._scaffold = {rid: reactant_scaffold(self.smiles[rid]) for rid in self.ids}
        return self._scaffold


_PARAMS = Chem.SmilesParserParams()
_PARAMS.removeHs = False


def reactant_scaffold(rxn_smiles: str) -> str:
    """Bemis-Murcko scaffold of the unmapped reactant (explicit H removed).

    Multi-fragment reactants: non-empty fragment scaffolds, sorted, joined by '.'.
    An acyclic reactant gives the empty string.
    """
    mol = Chem.MolFromSmiles(rxn_smiles.split(">>")[0], _PARAMS)
    if mol is None:
        raise ValueError(f"cannot parse reactant of {rxn_smiles}")
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    mol = Chem.RemoveHs(mol)
    scaffolds = []
    for frag in Chem.GetMolFrags(mol, asMols=True):
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=frag, includeChirality=False)
        if s:
            scaffolds.append(s)
    return ".".join(sorted(scaffolds))


def safe_name(family: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", family).strip("_") or "family"


# ---------------------------------------------------------------------------
# Assignment helpers
# ---------------------------------------------------------------------------
def fill(units: list[list[str]], ratios, n_total: int) -> dict[str, list[str]]:
    """Chemprop v1 filling rule: train while it fits, then val while it fits, else test."""
    train_size, val_size = ratios[0] * n_total, ratios[1] * n_total
    parts = {p: [] for p in PARTS}
    for unit in units:
        if len(parts["train"]) + len(unit) <= train_size:
            parts["train"] += unit
        elif len(parts["val"]) + len(unit) <= val_size:
            parts["val"] += unit
        else:
            parts["test"] += unit
    return parts


def achieved(parts: dict, n_total: int) -> list[float]:
    return [round(len(parts[p]) / n_total, 6) if n_total else 0.0 for p in PARTS]


def components(ids: list[str], keys: list[dict]) -> list[list[str]]:
    """Connected components of reactions linked by equal values of any key mapping."""
    parent = {rid: rid for rid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for key in keys:
        first: dict = {}
        for rid in ids:
            k = key[rid]
            if k in first:
                a, b = find(rid), find(first[k])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[k] = rid
    comp: dict[str, list[str]] = defaultdict(list)
    for rid in ids:
        comp[find(rid)].append(rid)
    return sorted((sorted(c) for c in comp.values()), key=lambda c: c[0])


def straddle_counts(data: Data, parts: dict) -> dict:
    where = {rid: p for p in PARTS for rid in parts[p]}
    by_group: dict[int, set] = defaultdict(set)
    for rid, p in where.items():
        by_group[data.group[rid]].add(p)
    train_groups = {g for g, ps in by_group.items() if "train" in ps}
    return {
        "n_groups_straddling": sum(len(ps) > 1 for ps in by_group.values()),
        "n_test_reactions_sharing_group_with_train": sum(
            data.group[r] in train_groups for r in parts["test"]),
        "n_val_reactions_sharing_group_with_train": sum(
            data.group[r] in train_groups for r in parts["val"]),
    }


# ---------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------
def split_random(data: Data, seed: int, ratios, grouped: bool) -> dict:
    if grouped:
        units = sorted((sorted(g) for g in data.groups().values()), key=lambda u: u[0])
    else:
        units = [[rid] for rid in data.ids]
    random.Random(seed).shuffle(units)
    parts = fill(units, ratios, len(data.ids))
    stats = {"n_units": len(units), "achieved_ratios": achieved(parts, len(data.ids))}
    if not grouped:
        stats.update(straddle_counts(data, parts))
    return {"parts": parts, "excluded": [], "stats": stats,
            "val_scheme": "random" if grouped else "random_ungrouped"}


def split_scaffold(data: Data, seed: int, ratios) -> dict:
    n = len(data.ids)
    units = components(data.ids, [data.scaffold, data.group])
    val_size, test_size = ratios[1] * n, ratios[2] * n
    big = [u for u in units if len(u) > val_size / 2 or len(u) > test_size / 2]
    small = [u for u in units if not (len(u) > val_size / 2 or len(u) > test_size / 2)]
    rng = random.Random(seed)
    rng.shuffle(big)
    rng.shuffle(small)
    parts = fill(big + small, ratios, n)
    largest = max(units, key=len) if units else []  # first of the largest (units are sorted)
    largest_scaffolds = Counter(data.scaffold[r] for r in largest)
    return {
        "parts": parts, "excluded": [], "val_scheme": "scaffold_balanced",
        "stats": {
            "n_units": len(units),
            "n_big_units": len(big),
            "n_scaffolds": len(set(data.scaffold.values())),
            "largest_unit_size": len(largest),
            "largest_unit_scaffold": largest_scaffolds.most_common(1)[0][0] if largest else None,
            "largest_unit_n_scaffolds": len(largest_scaffolds),
            "n_acyclic_reactions": sum(s == "" for s in data.scaffold.values()),
            "achieved_ratios": achieved(parts, n),
        },
    }


def split_lofo(data: Data, seed: int, test_family: str, params: dict) -> dict:
    test = sorted(r for r in data.ids if data.family[r] == test_family)
    test_groups = {data.group[r] for r in test}
    excluded = sorted(r for r in data.ids
                      if data.group[r] in test_groups and data.family[r] != test_family)
    pool_groups = sorted((sorted(rs) for g, rs in data.groups().items() if g not in test_groups),
                         key=lambda u: u[0])
    n_pool = sum(len(u) for u in pool_groups)

    scheme = params["val_scheme"]
    note = None
    if scheme == "family" and params["val_family"] == test_family:
        scheme = "random_fraction"
        note = (f"lofo_val_family '{test_family}' is the test family; "
                "fell back to random_fraction")
    train: list[str] = []
    val: list[str] = []
    if scheme == "family":
        vf = params["val_family"]
        for unit in pool_groups:
            (val if any(data.family[r] == vf for r in unit) else train).extend(unit)
    else:
        units = list(pool_groups)
        random.Random(seed).shuffle(units)
        target = params["val_fraction"] * n_pool
        for unit in units:
            if len(val) + len(unit) <= target:
                val.extend(unit)
            else:
                train.extend(unit)
    parts = {"train": train, "val": val, "test": test}
    stats = {
        "n_test_family": len(test),
        "n_excluded": len(excluded),
        "excluded_families": dict(sorted(Counter(data.family[r] for r in excluded).items())),
        "achieved_ratios": achieved(parts, len(data.ids)),
        "val_fraction_of_pool": round(len(val) / n_pool, 6) if n_pool else 0.0,
    }
    if scheme == "family":
        stats["n_val_other_family"] = sum(data.family[r] != params["val_family"] for r in val)
    if note:
        stats["val_scheme_note"] = note
    return {"parts": parts, "excluded": excluded, "stats": stats, "val_scheme": scheme}


# ---------------------------------------------------------------------------
# Building the split dictionaries
# ---------------------------------------------------------------------------
def build_split(data: Data, regime: str, seed: int, params: dict,
                test_family: str | None = None, name: str | None = None) -> dict:
    if regime in ("random", "random_ungrouped"):
        res = split_random(data, seed, params["ratios"], grouped=(regime == "random"))
    elif regime == "scaffold":
        res = split_scaffold(data, seed, params["ratios"])
    elif regime == "lofo":
        res = split_lofo(data, seed, test_family, params)
    else:
        raise ValueError(f"unknown regime {regime}")
    parts = {p: sorted(res["parts"][p]) for p in PARTS}
    excluded = sorted(res["excluded"])
    if name is None:
        name = (f"lofo_{safe_name(test_family)}_seed{seed}" if regime == "lofo"
                else f"{regime}_seed{seed}")
    return {
        "name": name,
        "regime": regime,
        "seed": seed,
        "test_family": test_family,
        "val_scheme": res["val_scheme"],
        "ratios": params.get("ratios") if regime != "lofo" else None,
        "train": parts["train"],
        "val": parts["val"],
        "test": parts["test"],
        "excluded": excluded,
        "n": {"train": len(parts["train"]), "val": len(parts["val"]),
              "test": len(parts["test"]), "excluded": len(excluded)},
        "reactions_sha256": data.sha256,
        "params": params,
        "stats": res["stats"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def lofo_folds(data: Data, cfg: dict) -> pd.DataFrame:
    counts = Counter(data.family.values())
    wanted = cfg["lofo_test_families"]
    if wanted is not None:
        unknown = sorted(set(wanted) - set(counts))
        if unknown:
            raise SystemExit(f"make_splits.py: lofo_test_families not in the data: {unknown}")
        if NO_FAMILY_LABEL in wanted:
            raise SystemExit(f"make_splits.py: '{NO_FAMILY_LABEL}' is not a family and cannot be a test fold")
    rows = []
    for fam, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if fam == NO_FAMILY_LABEL:
            tested, reason = False, "no RMG family label; always in the training pool"
        elif n < cfg["lofo_min_family_size"]:
            tested, reason = False, f"below lofo_min_family_size ({cfg['lofo_min_family_size']})"
        elif wanted is not None and fam not in wanted:
            tested, reason = False, "not in lofo_test_families"
        else:
            tested, reason = True, f"at least lofo_min_family_size ({cfg['lofo_min_family_size']})"
        rows.append({"family": fam, "n_reactions": n, "tested": tested, "reason": reason})
    df = pd.DataFrame(rows, columns=["family", "n_reactions", "tested", "reason"])
    tested = df.loc[df["tested"], "family"].tolist()
    names = Counter(safe_name(f) for f in tested)
    clash = [f for f in tested if names[safe_name(f)] > 1]
    if clash:
        raise SystemExit(f"make_splits.py: family names collide after making them filename-safe: {clash}")
    return df


def build_all(data: Data, cfg: dict, regimes=REGIMES) -> tuple[list[dict], pd.DataFrame]:
    ratios = [float(x) for x in cfg["ratios"]]
    splits = []
    if "random" in regimes:
        splits += [build_split(data, "random", s, {"ratios": ratios}) for s in cfg["random_seeds"]]
    if "random_ungrouped" in regimes:
        splits += [build_split(data, "random_ungrouped", s, {"ratios": ratios})
                   for s in cfg["random_seeds"]]
    if "scaffold" in regimes:
        splits += [build_split(data, "scaffold", s, {"ratios": ratios}) for s in cfg["scaffold_seeds"]]
    folds = lofo_folds(data, cfg)
    if "lofo" in regimes:
        params = {
            "min_family_size": int(cfg["lofo_min_family_size"]),
            "val_scheme": cfg["lofo_val_scheme"],
            "val_fraction": float(cfg["lofo_val_fraction"]),
            "val_family": cfg["lofo_val_family"],
        }
        for fam in folds.loc[folds["tested"], "family"]:
            splits += [build_split(data, "lofo", s, params, test_family=fam) for s in cfg["lofo_seeds"]]
    return splits, folds


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def content_without_time(split: dict) -> dict:
    return {k: v for k, v in split.items() if k != "created_utc"}


def check_split(split: dict, data: Data, regenerate: bool = True) -> list[str]:
    """Return a list of problems (empty when the split is valid)."""
    name = split.get("name", "?")
    problems = []
    required = ["name", "regime", "seed", "test_family", "val_scheme", "ratios", "train", "val",
                "test", "excluded", "n", "reactions_sha256", "created_utc"]
    missing = [k for k in required if k not in split]
    if missing:
        return [f"{name}: missing keys {missing}"]
    if split["reactions_sha256"] != data.sha256:
        problems.append(f"{name}: reactions_sha256 does not match {data.path} "
                        "(the processed data changed since the split was made)")
    sets = {}
    for part in (*PARTS, "excluded"):
        lst = split[part]
        if lst != sorted(lst) or len(set(lst)) != len(lst):
            problems.append(f"{name}: '{part}' is not sorted or has repeated IDs")
        sets[part] = set(lst)
        if split["n"].get(part) != len(lst):
            problems.append(f"{name}: n['{part}'] = {split['n'].get(part)} but the list has {len(lst)}")
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            both = sets[a] & sets[b]
            if both:
                problems.append(f"{name}: {len(both)} IDs in both '{a}' and '{b}'")
    union = set().union(*sets.values())
    all_ids = set(data.ids)
    if union != all_ids:
        problems.append(f"{name}: {len(all_ids - union)} reactions unassigned, "
                        f"{len(union - all_ids)} unknown IDs")
    parts = {p: [r for r in split[p] if r in data.group] for p in PARTS}
    straddle = straddle_counts(data, parts)
    if split["regime"] == "random_ungrouped":
        for k, v in straddle.items():
            if split.get("stats", {}).get(k) != v:
                problems.append(f"{name}: recorded {k} is {split.get('stats', {}).get(k)}, found {v}")
    elif straddle["n_groups_straddling"]:
        problems.append(f"{name}: {straddle['n_groups_straddling']} duplicate groups straddle "
                        "train/val/test")
    if split["regime"] == "lofo":
        fam = split["test_family"]
        fam_ids = {r for r in data.ids if data.family[r] == fam}
        if sets["test"] != fam_ids:
            problems.append(f"{name}: test set is not exactly the reactions of family '{fam}'")
        leaked = fam_ids & (sets["train"] | sets["val"])
        if leaked:
            problems.append(f"{name}: {len(leaked)} '{fam}' reactions in train or val")
        if any(data.family.get(r) == fam for r in sets["excluded"]):
            problems.append(f"{name}: test-family reactions in 'excluded'")
    elif sets["excluded"]:
        problems.append(f"{name}: regime {split['regime']} should not exclude reactions")
    if regenerate and not problems:
        again = build_split(data, split["regime"], split["seed"], split["params"],
                            test_family=split["test_family"], name=split["name"])
        if content_without_time(again) != content_without_time(split):
            problems.append(f"{name}: regenerating with the same seed gives a different split")
    return problems


def write_json(path: Path, split: dict) -> None:
    """One top-level key per line; lists kept on one line (compact but diff-friendly)."""
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in split.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")


def run_check(out_dir: Path, data: Data) -> int:
    files = sorted(out_dir.glob("*.json"))
    if not files:
        print(f"no split files in {out_dir}")
        return 1
    n_bad = 0
    for f in files:
        split = json.loads(f.read_text())
        problems = check_split(split, data)
        if split.get("name") != f.stem:
            problems.append(f"{f.name}: file name does not match name '{split.get('name')}'")
        if problems:
            n_bad += 1
            for p in problems:
                print(f"FAIL {p}")
        else:
            print(f"ok   {f.name}")
    print(f"{len(files) - n_bad} of {len(files)} split files pass")
    return 1 if n_bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reactions", type=Path, default=DEFAULT_REACTIONS)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    ap.add_argument("--check", action="store_true", help="re-verify every split file in --out-dir")
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = ap.parse_args(argv)
    RDLogger.DisableLog("rdApp.*")

    if not args.reactions.exists():
        print(f"make_splits.py: {args.reactions} not found; run baseline/data/prepare.py first",
              file=sys.stderr)
        return 1
    data = Data(args.reactions)
    if args.check:
        return run_check(args.out_dir, data)

    cfg = load_config(args.config)
    splits, folds = build_all(data, cfg, args.regimes)
    targets = [args.out_dir / f"{s['name']}.json" for s in splits]
    existing = [t for t in targets if t.exists()]
    if existing and not args.force:
        print(f"make_splits.py: {len(existing)} split files already exist (e.g. {existing[0]}); "
              "splits are made once. Use --force to overwrite.", file=sys.stderr)
        return 1
    bad = 0
    for s in splits:
        for p in check_split(s, data):
            bad += 1
            print(f"FAIL {p}", file=sys.stderr)
    if bad:
        print("make_splits.py: checks failed; nothing written", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for s, t in zip(splits, targets):
        write_json(t, s)
        if json.loads(t.read_text()) != s:
            print(f"make_splits.py: {t} does not read back identically", file=sys.stderr)
            return 1
    args.results_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.results_dir / "lofo_folds.csv", index=False, lineterminator="\n")
    for s in splits:
        n = s["n"]
        print(f"{s['name']:<45} train {n['train']:>6} val {n['val']:>5} test {n['test']:>5} "
              f"excluded {n['excluded']:>4}")
    print(f"wrote {len(splits)} split files to {args.out_dir} and "
          f"{args.results_dir / 'lofo_folds.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

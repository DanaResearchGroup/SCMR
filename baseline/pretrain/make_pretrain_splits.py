"""Split files for the DFT pretraining stages.

Run from the repository root, after baseline/pretrain/prepare_dft.py:

    python baseline/pretrain/make_pretrain_splits.py \
        --targets 'baseline/splits/scaffold_seed*.json' 'baseline/splits/loto_T*_seed0.json'
    python baseline/pretrain/make_pretrain_splits.py --alldft

(both can be given in one call; quote the globs.) Output in baseline/pretrain/splits/:

  b97_strict__<target name>.json   stage 1 (B97-D3) of the strict variant for one target split
  b97_alldft.json, wb97_alldft.json   95 % train / 5 % val by duplicate group, seed 0, empty test

Stage 2 of the strict variant uses the target split file itself with the wB97X-D3 table.

Hold-out rules of b97_strict (design section of baseline/pretrain/README.md). A target split S
lists coupled-cluster reactions; "matches" means equal connectivity keys, forward or reversed.
A B97-D3 reaction goes to
  test   if it matches a test or excluded reaction of S, or (scaffold) its reactant scaffold is the
         scaffold of a test reaction of S, or (loto) its reaction-type key is the held-out one;
  val    otherwise, if it matches a validation reaction of S or (scaffold) has the scaffold of one;
  train  otherwise.
A duplicate group that ends up in several parts moves as a whole to the most held-out one
(test before val before train). Regime ``random`` uses the structure matches only; other regimes are
refused.

Every strict split is verified before it is written (verify_strict): connectivity keys and scaffolds
are recomputed from the SMILES of both tables instead of read from the extra columns, and any
B97-D3 training reaction that matches, or shares a held-out scaffold or type with, a held-out reaction
raises HoldoutError. The splits are also checked with check_split of baseline/src/common.py.
Existing files are not overwritten unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_dft as pdft  # noqa: E402  (also puts baseline/src, data and splits on the path)
import make_splits as ms  # noqa: E402
from common import check_split, load_reactions, load_split, repo_rel, sha256_file, utc_now, write_json  # noqa: E402

SPLITS_DIR = pdft.REPO / "baseline" / "pretrain" / "splits"
STRICT_REGIMES = ("scaffold", "loto", "random")
PARTS = ("train", "val", "test")
HELD_OUT_RANK = {"train": 0, "val": 1, "test": 2}
ALLDFT_VAL_FRACTION = 0.05
ALLDFT_SEED = 0
ALLDFT_TABLES = {"b97_alldft": pdft.B97_TABLE, "wb97_alldft": pdft.WB97_TABLE}


class HoldoutError(AssertionError):
    """A B97-D3 training reaction that should have been held out."""


@dataclass
class CCInfo:
    """Per-reaction properties of the coupled-cluster table (keyed by reaction_id)."""

    scaffold: dict[str, str]
    conn_key: dict[str, str]
    sha256: str | None = None

    @classmethod
    def from_file(cls, path: Path) -> "CCInfo":
        # ms.Data.scaffold is what the scaffold target splits were built with.
        data = ms.Data(path)
        keys = {rid: pdft.connectivity_key(data.smiles[rid]) for rid in data.ids}
        return cls(scaffold=data.scaffold, conn_key=keys, sha256=data.sha256)


def check_target(target: dict[str, Any]) -> None:
    if target["regime"] not in STRICT_REGIMES:
        raise ValueError(f"target split '{target['name']}': no hold-out rules for regime "
                         f"'{target['regime']}' (supported: {', '.join(STRICT_REGIMES)})")
    if target["regime"] == "loto" and not target.get("test_type_key"):
        raise ValueError(f"target split '{target['name']}': regime loto without test_type_key")


# ---------------------------------------------------------------------------
# Hold-out rules
# ---------------------------------------------------------------------------
def assign_strict(b97: pd.DataFrame, target: dict[str, Any], cc_scaffold: dict[str, str]
                  ) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Apply the rules. ``b97`` has one row per reaction with reaction_id, group_id, rxn_type_key,
    scaffold and cc_match (';'-joined). Returns (parts, counts).

    Counts per rule are numbers of reactions the rule applies to (a reaction can fall under two
    test rules); ``*_only_*`` counts reactions that no other test rule holds out.
    """
    check_target(target)
    regime = target["regime"]
    held = set(target["test"]) | set(target.get("excluded") or [])
    val = set(target["val"])
    test_scaffolds = {cc_scaffold[r] for r in target["test"]} if regime == "scaffold" else set()
    val_scaffolds = {cc_scaffold[r] for r in val} if regime == "scaffold" else set()

    part: dict[str, str] = {}
    counts: dict[str, int] = defaultdict(int)
    for rid, scaffold, type_key, match in zip(b97["reaction_id"], b97["scaffold"],
                                              b97["rxn_type_key"], b97["cc_match"]):
        matched = set(match.split(";")) if match else set()
        by_match = bool(matched & held)
        by_scaffold = regime == "scaffold" and scaffold in test_scaffolds
        by_type = regime == "loto" and type_key == target["test_type_key"]
        counts["test_by_match"] += by_match
        if regime == "scaffold":
            counts["test_by_scaffold"] += by_scaffold
            counts["test_by_scaffold_only"] += by_scaffold and not by_match
        if regime == "loto":
            counts["test_by_type"] += by_type
            counts["test_by_type_only"] += by_type and not by_match
        if by_match or by_scaffold or by_type:
            part[rid] = "test"
            continue
        v_match = bool(matched & val)
        v_scaffold = regime == "scaffold" and scaffold in val_scaffolds
        counts["val_by_match"] += v_match
        if regime == "scaffold":
            counts["val_by_scaffold"] += v_scaffold
            counts["val_by_scaffold_only"] += v_scaffold and not v_match
        part[rid] = "val" if v_match or v_scaffold else "train"

    # A duplicate group moves as a whole to its most held-out part.
    members: dict[int, list[str]] = defaultdict(list)
    for rid, g in zip(b97["reaction_id"], b97["group_id"]):
        members[g].append(rid)
    counts["groups_straddling"] = counts["moved_to_test_by_group"] = counts["moved_to_val_by_group"] = 0
    for rids in members.values():
        strictest = max((part[r] for r in rids), key=HELD_OUT_RANK.get)
        moved = [r for r in rids if part[r] != strictest]
        if moved:
            counts["groups_straddling"] += 1
            counts[f"moved_to_{strictest}_by_group"] += len(moved)
            for r in moved:
                part[r] = strictest
    parts = {p: sorted(r for r, q in part.items() if q == p) for p in PARTS}
    return parts, {k: int(v) for k, v in counts.items()}


def verify_strict(parts: dict[str, list[str]], target: dict[str, Any], b97_conn: dict[str, str],
                  b97_scaffold: dict[str, str], b97_type_key: dict[str, str], cc: CCInfo) -> dict[str, int]:
    """Check a strict split against its target; raise HoldoutError on any violation.

    Works on the connectivity keys and not on cc_match. Returns what was checked."""
    train = parts["train"]
    held = set(target["test"]) | set(target.get("excluded") or [])
    forbidden: dict[str, str] = {}
    for rid in held | set(target["val"]):
        forbidden[cc.conn_key[rid]] = forbidden[pdft.reverse_key(cc.conn_key[rid])] = rid
    bad = [(r, forbidden[b97_conn[r]]) for r in train if b97_conn[r] in forbidden]
    if bad:
        raise HoldoutError(f"{target['name']}: {len(bad)} B97-D3 training reactions match a held-out "
                           f"reaction, e.g. {bad[:3]}")
    test_keys = {k for r in held for k in (cc.conn_key[r], pdft.reverse_key(cc.conn_key[r]))}
    bad = [r for r in parts["val"] if b97_conn[r] in test_keys]
    if bad:
        raise HoldoutError(f"{target['name']}: {len(bad)} B97-D3 validation reactions match a test "
                           f"or excluded reaction, e.g. {bad[:3]}")
    summary = {"n_train_checked": len(train), "n_forbidden_connectivity_keys": len(forbidden)}
    if target["regime"] == "scaffold":
        scaffolds = {cc.scaffold[r] for r in [*target["test"], *target["val"]]}
        bad = [r for r in train if b97_scaffold[r] in scaffolds]
        if bad:
            raise HoldoutError(f"{target['name']}: {len(bad)} B97-D3 training reactions have a "
                               f"held-out scaffold, e.g. {bad[:3]}")
        summary["n_forbidden_scaffolds"] = len(scaffolds)
    if target["regime"] == "loto":
        bad = [r for p in ("train", "val") for r in parts[p]
               if b97_type_key[r] == target["test_type_key"]]
        if bad:
            raise HoldoutError(f"{target['name']}: {len(bad)} B97-D3 training or validation reactions "
                               f"have the held-out type key, e.g. {bad[:3]}")
    return summary


# ---------------------------------------------------------------------------
# Split dictionaries
# ---------------------------------------------------------------------------
def split_dict(name: str, regime: str, seed: int, parts: dict[str, list[str]], **extra) -> dict[str, Any]:
    return {"name": name, "regime": regime, "seed": seed,
            "test_family": extra.pop("test_family", None), "test_type": extra.pop("test_type", None),
            "test_type_key": extra.pop("test_type_key", None),
            **{p: parts[p] for p in PARTS}, "n": {p: len(parts[p]) for p in PARTS},
            **extra, "created_utc": utc_now()}


def alldft_parts(groups: dict[str, int]) -> dict[str, list[str]]:
    """95/5 train/val by duplicate group (groups shuffled with the seed; validation filled first
    while a group still fits), empty test."""
    members: dict[int, list[str]] = defaultdict(list)
    for rid in sorted(groups):
        members[groups[rid]].append(rid)
    units = sorted(members.values(), key=lambda u: u[0])
    random.Random(ALLDFT_SEED).shuffle(units)
    limit = ALLDFT_VAL_FRACTION * len(groups)
    train: list[str] = []
    val: list[str] = []
    for unit in units:
        (val if len(val) + len(unit) <= limit else train).extend(unit)
    return {"train": sorted(train), "val": sorted(val), "test": []}


def make_alldft(processed_dir: Path) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    out = []
    for name, table in ALLDFT_TABLES.items():
        path = processed_dir / table
        df = load_reactions(path)
        groups = dict(zip(df["reaction_id"], df["group_id"]))
        out.append((split_dict(name, "random", ALLDFT_SEED, alldft_parts(groups),
                               val_scheme="random by duplicate group",
                               val_fraction=ALLDFT_VAL_FRACTION, reactions_file=repo_rel(path),
                               reactions_sha256=sha256_file(path)), df))
    return out


def make_strict(target_paths: list[Path], processed_dir: Path) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    targets = [load_split(p) for p in target_paths]
    for t in targets:  # before the slow part
        check_target(t)
    b97_path, cc_path = processed_dir / pdft.B97_TABLE, processed_dir / pdft.CC_TABLE
    cc = CCInfo.from_file(cc_path)
    b97 = pdft.load_b97_table(b97_path)
    b97_all = load_reactions(b97_path)
    b97_sha = sha256_file(b97_path)
    ids = b97["reaction_id"].tolist()
    # Recomputed from the SMILES: the verification must not rest on the stored columns.
    conn = {r: pdft.connectivity_key(s) for r, s in zip(ids, b97["rxn_smiles"])}
    scaffold = {r: ms.reactant_scaffold(s) for r, s in zip(ids, b97["rxn_smiles"])}
    if conn != dict(zip(ids, b97["conn_key"])) or scaffold != dict(zip(ids, b97["scaffold"])):
        raise ValueError(f"{b97_path}: stored conn_key or scaffold differs from the recomputed one; "
                         "rerun prepare_dft.py")
    type_key = dict(zip(ids, b97["rxn_type_key"]))
    out = []
    for path, target in zip(target_paths, targets):
        if target.get("reactions_sha256") not in (None, cc.sha256):
            raise ValueError(f"{path}: made from another version of {repo_rel(cc_path)}")
        parts, counts = assign_strict(b97, target, cc.scaffold)
        checked = verify_strict(parts, target, conn, scaffold, type_key, cc)
        matched = dict(zip(ids, b97["cc_match"]))
        out.append((split_dict(
            f"b97_strict__{target['name']}", target["regime"], int(target["seed"]), parts,
            test_type=target.get("test_type"), test_type_key=target.get("test_type_key"),
            target_split={"name": target["name"], "file": repo_rel(path), "sha256": sha256_file(path)},
            reactions_file=repo_rel(b97_path), reactions_sha256=b97_sha, cc_reactions_sha256=cc.sha256,
            rule_counts=counts, n_train_without_cc_match=sum(matched[r] == "" for r in parts["train"]),
            verified=checked), b97_all))
    return out


def describe(split: dict[str, Any]) -> str:
    n = split["n"]
    line = f"{split['name']:<34} train {n['train']:>6} val {n['val']:>5} test {n['test']:>5}"
    if "rule_counts" in split:
        line += " | " + ", ".join(f"{k} {v}" for k, v in split["rule_counts"].items())
    return line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--targets", nargs="+", default=[], help="target split files or glob patterns")
    ap.add_argument("--alldft", action="store_true", help="also write the two alldft splits")
    ap.add_argument("--processed-dir", type=Path, default=pdft.PROCESSED_DIR)
    ap.add_argument("--out-dir", type=Path, default=SPLITS_DIR)
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    args = ap.parse_args(argv)
    if not args.targets and not args.alldft:
        ap.error("nothing to do: give --targets and/or --alldft")
    RDLogger.DisableLog("rdApp.*")
    from run_batch import expand_splits  # glob expansion with an error on an empty match

    paths = expand_splits(args.targets) if args.targets else []
    names = [f"b97_strict__{load_split(p)['name']}" for p in paths]
    names += list(ALLDFT_TABLES) if args.alldft else []
    existing = [n for n in names if (args.out_dir / f"{n}.json").exists()]
    if existing and not args.force:
        print(f"make_pretrain_splits.py: {len(existing)} split files already exist (e.g. "
              f"{existing[0]}.json); nothing written. Use --force to overwrite.", file=sys.stderr)
        return 1

    made = make_strict(paths, args.processed_dir) if paths else []
    if args.alldft:
        made += make_alldft(args.processed_dir)
    for split, df in made:  # all checks pass before the first file is written
        check_split(df, split)
        if sum(split["n"].values()) != df["reaction_id"].nunique():
            raise AssertionError(f"{split['name']}: some reactions are in no part")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, _ in made:
        write_json(args.out_dir / f"{split['name']}.json", split)
        print(describe(split))
    print(f"wrote {len(made)} split files to {repo_rel(args.out_dir)} (all hold-out checks passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

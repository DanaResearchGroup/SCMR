"""Build the tiny test fixture (tiny_reactions.csv, tiny_split.json) from Chemprop's test data.

The source file is Chemprop v2.3.1 ``tests/data/regression/rxn/rxn.csv`` (MIT licence), copied
unchanged to ``source/chemprop_v2.3.1_rxn.csv``. It holds 100 atom-mapped reactions with explicit
hydrogens and one target column ``ea``. Everything else in the fixture (family labels, group IDs,
reaction enthalpies, reverse rows, the split) is invented here so that the code can be tested
before the real data exist. See README.md in this folder.

Run from the repository root:
    python baseline/tests/data/make_tiny_fixture.py
The output is deterministic (fixed seed).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source" / "chemprop_v2.3.1_rxn.csv"
FAMILIES = ["fake_family_A", "fake_family_B", "fake_family_C", "fake_family_D"]
SEED = 12345


def main() -> None:
    rng = np.random.default_rng(SEED)
    src = pd.read_csv(SOURCE)
    n = len(src)

    reaction_ids = [f"rxn{i:06d}" for i in range(n)]
    families = [FAMILIES[i % len(FAMILIES)] for i in range(n)]

    # Group IDs: unique per reaction, except five invented duplicate groups of two reactions each
    # (reactions 0/1, 10/11, 20/21, 30/31, 40/41) so that group-aware code paths are exercised.
    group_ids = list(range(n))
    for start in (0, 10, 20, 30, 40):
        group_ids[start + 1] = group_ids[start]

    forward_barrier = src["ea"].to_numpy(dtype=float)
    # Invented forward reaction enthalpy, kept such that the reverse barrier stays >= 0.5 kcal/mol.
    dh = rng.uniform(-20.0, 20.0, size=n)
    dh = np.minimum(dh, forward_barrier - 0.5)

    rows = []
    for i in range(n):
        reactants, products = src.loc[i, "smiles"].split(">>")
        common = dict(reaction_id=reaction_ids[i], group_id=group_ids[i], family=families[i])
        rows.append(
            dict(
                row_id=f"{reaction_ids[i]}_f",
                direction="forward",
                rxn_smiles=f"{reactants}>>{products}",
                barrier=round(forward_barrier[i], 6),
                dh=round(dh[i], 6),
                **common,
            )
        )
        rows.append(
            dict(
                row_id=f"{reaction_ids[i]}_r",
                direction="reverse",
                rxn_smiles=f"{products}>>{reactants}",
                barrier=round(forward_barrier[i] - dh[i], 6),
                dh=round(-dh[i], 6),
                **common,
            )
        )
    df = pd.DataFrame(rows)[
        ["row_id", "reaction_id", "group_id", "direction", "family", "rxn_smiles", "barrier", "dh"]
    ]
    df.to_csv(HERE / "tiny_reactions.csv", index=False)

    # Grouped random split 80/10/10 over groups.
    groups = sorted(set(group_ids))
    perm = rng.permutation(len(groups))
    n_groups = len(groups)
    n_test = round(0.1 * n_groups)
    n_val = round(0.1 * n_groups)
    test_groups = {groups[j] for j in perm[:n_test]}
    val_groups = {groups[j] for j in perm[n_test : n_test + n_val]}
    split = {"train": [], "val": [], "test": []}
    for rid, gid in zip(reaction_ids, group_ids):
        part = "test" if gid in test_groups else "val" if gid in val_groups else "train"
        split[part].append(rid)
    out = {
        "name": "tiny_random_seed0",
        "regime": "random",
        "seed": 0,
        "test_family": None,
        **split,
        "note": "Test fixture split (grouped random 80/10/10 over invented group IDs).",
    }
    (HERE / "tiny_split.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(df)} rows; split sizes", {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()

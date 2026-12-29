"""Inputs of the two-graph and fingerprint models: no dependence on the atom mapping."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from train import build_chemprop_args, load_config, make_reaction_dataset, split_reaction_smiles, strip_atom_maps
from train_fp import difference_fingerprints

REPO = Path(__file__).resolve().parents[2]
REP = REPO / "representations" / "configs"
CGR = REPO / "baseline" / "configs"

# Dehydration of ethanol (H transfer and C-O scission): one reactant molecule, two products.
RXN = ("[C:1]([C:2]([O:3][H:9])([H:7])[H:8])([H:4])([H:5])[H:6]>>"
       "[C:1]([H:4])([H:5])=[C:2]([H:7])[H:8].[O:3]([H:6])[H:9]")


def remap_products(rxn: str) -> str:
    """Same reaction drawn with another (wrong) atom mapping: swap map numbers on the product side.

    Swapping 4 with 7 and 5 with 8 exchanges the hydrogens of the two carbon atoms, so the
    molecules are unchanged but the bond changes read from the mapping are different.
    """
    reac, prod = rxn.split(">>")
    swap = {"4": "7", "7": "4", "5": "8", "8": "5"}
    prod = re.sub(r":(\d+)\]", lambda m: f":{swap.get(m.group(1), m.group(1))}]", prod)
    return f"{reac}>>{prod}"


def _graphs(dset):
    """Atom and bond feature arrays of every graph of every component of the first datapoint."""
    parts = getattr(dset, "datasets", [dset])
    return [(d[0].mg.V, d[0].mg.E, d[0].mg.edge_index) for d in parts]


def _dataset(rxn: str, config: Path):
    cfg = load_config(config)
    args = build_chemprop_args(cfg, seed=0)
    part = pd.DataFrame({"rxn_smiles": [rxn]})
    return make_reaction_dataset(part, np.array([1.0]), args, cfg["model"]["representation"])


def test_strip_atom_maps():
    assert strip_atom_maps("[C:1]([H:2])=[N+:13]=[N-:4]") == "[C]([H])=[N+]=[N-]"
    assert strip_atom_maps("[CH3:12][OH:3]") == "[CH3][OH]"


def test_split_reaction_smiles():
    reac, prod = split_reaction_smiles(RXN)
    assert ":" not in reac and ":" not in prod
    assert reac.count("[H]") == 6 and prod.count("[H]") == 6
    assert "." in prod and "." not in reac
    for bad in ("CCO", "CC>>", ">>CC", "C>>C>>C"):
        with pytest.raises(ValueError):
            split_reaction_smiles(bad)


def test_two_graph_dataset_has_one_graph_per_side_with_all_atoms():
    dset = _dataset(RXN, REP / "two_graph_random.yaml")
    assert dset.n_components == 2
    (v_r, e_r, _), (v_p, e_p, _) = _graphs(dset)
    assert v_r.shape[0] == 9 and v_p.shape[0] == 9  # explicit hydrogens are nodes
    assert e_r.shape[0] == 2 * 8 and e_p.shape[0] == 2 * 7  # directed edges; one bond fewer
    assert float(dset[0][0].y[0]) == 1.0


def test_two_graph_input_ignores_the_atom_mapping_and_cgr_does_not():
    other = remap_products(RXN)
    assert other != RXN
    a, b = _dataset(RXN, REP / "two_graph_random.yaml"), _dataset(other, REP / "two_graph_random.yaml")
    for (va, ea, ia), (vb, eb, ib) in zip(_graphs(a), _graphs(b)):
        assert np.array_equal(va, vb) and np.array_equal(ea, eb) and np.array_equal(ia, ib)
    (va, ea, _), = _graphs(_dataset(RXN, CGR / "cgr_random.yaml"))
    (vb, eb, _), = _graphs(_dataset(other, CGR / "cgr_random.yaml"))
    assert va.shape != vb.shape or ea.shape != eb.shape or not (np.array_equal(va, vb) and np.array_equal(ea, eb))


def test_reverse_reaction_swaps_the_two_graphs():
    reac, prod = RXN.split(">>")
    fwd = _graphs(_dataset(RXN, REP / "two_graph_random.yaml"))
    rev = _graphs(_dataset(f"{prod}>>{reac}", REP / "two_graph_random.yaml"))
    for (va, ea, _), (vb, eb, _) in zip(fwd, rev[::-1]):
        assert np.array_equal(va, vb) and np.array_equal(ea, eb)


def test_difference_fingerprint_properties():
    reac, prod = RXN.split(">>")
    x = difference_fingerprints([RXN, remap_products(RXN), f"{prod}>>{reac}", f"{reac}>>{reac}"],
                                radius=3, n_bits=2048)
    assert x.shape == (4, 2048) and x.dtype == np.float32
    assert np.array_equal(x[0], x[1])       # independent of the atom mapping
    assert np.array_equal(x[2], -x[0])      # reverse reaction: negated vector
    assert not x[3].any()                   # nothing changes: zero vector
    assert x[0].any()

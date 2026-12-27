"""The mapped-difference model: atoms aligned by atom map, output depends on the mapping."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mapped_difference import MappedDifferenceMPNN, build_mapped_difference_model
from train import build_chemprop_args, load_config, make_reaction_dataset

REPO = Path(__file__).resolve().parents[2]
REP = REPO / "representations" / "configs"

# Ring opening of a methyl-oxatriazole (first reaction of RDB7): C1 (methyl) and C2 (ring
# carbon) are different atoms on both sides.
RXN = ("[C:1]([c:2]1[n:3][o:4][n:5][n:6]1)([H:7])([H:8])[H:9]>>"
       "[C:1]([C:2]([N:3]=[O:4])=[N+:6]=[N-:5])([H:7])([H:8])[H:9]")


def renumber(smiles: str, mapping: dict[int, int]) -> str:
    return re.sub(r":(\d+)\]", lambda m: f":{mapping.get(int(m.group(1)), int(m.group(1)))}]", smiles)


def reaction_vectors(rxns: list[str], stem: str) -> torch.Tensor:
    """Reaction vectors (input of the feed-forward network) of a freshly initialised model."""
    from chemprop.cli.train import build_model, normalize_inputs
    from chemprop.data import build_dataloader

    cfg = load_config(REP / f"{stem}_random.yaml")
    args = build_chemprop_args(cfg, seed=0)
    representation = cfg["model"]["representation"]
    dset = make_reaction_dataset(pd.DataFrame({"rxn_smiles": rxns}), np.zeros(len(rxns)), args, representation)
    transforms = normalize_inputs(dset, dset, args)
    torch.manual_seed(0)
    build = build_mapped_difference_model if representation == "mapped_difference" else build_model
    model = build(args, dset, None, transforms)
    model.eval()
    batch = next(iter(build_dataloader(dset, len(rxns), shuffle=False)))
    with torch.no_grad():
        return model.fingerprint(batch[0], batch[1], batch[2])


def test_atoms_are_aligned_by_map_number():
    cfg = load_config(REP / "mapped_difference_random.yaml")
    args = build_chemprop_args(cfg, seed=0)
    assert args.reorder_atoms is True
    dset = make_reaction_dataset(pd.DataFrame({"rxn_smiles": [RXN]}), np.zeros(1), args, "mapped_difference")
    mol_r, mol_p = (d.data[0].mol for d in dset.datasets)
    maps_r = [a.GetAtomMapNum() for a in mol_r.GetAtoms()]
    assert maps_r == list(range(1, 10)) == [a.GetAtomMapNum() for a in mol_p.GetAtoms()]
    assert [a.GetSymbol() for a in mol_r.GetAtoms()] == [a.GetSymbol() for a in mol_p.GetAtoms()]


def test_unbalanced_or_unmapped_input_is_rejected():
    cfg = load_config(REP / "mapped_difference_random.yaml")
    args = build_chemprop_args(cfg, seed=0)
    reac, prod = RXN.split(">>")
    for bad in (f"{reac}>>{renumber(prod, {1: 3, 3: 1})}",          # carbon mapped to nitrogen
                f"{reac}>>{prod.replace('[H:9]', '[H]')}"):          # unmapped atom
        with pytest.raises(ValueError, match="not aligned"):
            make_reaction_dataset(pd.DataFrame({"rxn_smiles": [bad]}), np.zeros(1), args, "mapped_difference")


def test_model_structure():
    v = reaction_vectors([RXN], "mapped_difference")
    assert v.shape == (1, 300)
    assert reaction_vectors([RXN], "two_graph").shape == (1, 600)


def test_output_depends_on_the_mapping_only_for_the_mapped_model():
    reac, prod = RXN.split(">>")
    wrong = f"{reac}>>{renumber(prod, {1: 2, 2: 1})}"        # methyl and ring carbon exchanged
    relabelled = renumber(RXN, {1: 2, 2: 1, 7: 9, 9: 7})     # same mapping, other numbers
    m = reaction_vectors([RXN, wrong, relabelled], "mapped_difference")
    assert not torch.allclose(m[0], m[1], atol=1e-6)
    assert torch.allclose(m[0], m[2], atol=1e-6)
    t = reaction_vectors([RXN, wrong, relabelled], "two_graph")
    assert torch.allclose(t[0], t[1], atol=1e-6) and torch.allclose(t[0], t[2], atol=1e-6)


def test_identity_reaction_gives_the_bias_only_vector_and_reverse_differs():
    reac, prod = RXN.split(">>")
    v = reaction_vectors([RXN, f"{prod}>>{reac}", f"{reac}>>{reac}", f"{prod}>>{prod}"], "mapped_difference")
    assert not torch.allclose(v[0], v[1], atol=1e-6)   # direction matters
    assert torch.allclose(v[2], v[3], atol=1e-6)       # no change: same vector for any molecule


def test_shared_encoder_is_required():
    from chemprop.nn import BondMessagePassing, MulticomponentMessagePassing, NormAggregation, RegressionFFN

    blocks = [BondMessagePassing(), BondMessagePassing()]
    with pytest.raises(ValueError, match="shared"):
        MappedDifferenceMPNN(MulticomponentMessagePassing(blocks, 2, shared=False), NormAggregation(),
                             RegressionFFN(input_dim=300))

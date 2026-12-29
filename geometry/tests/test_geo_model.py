"""Coordinate-based model: symmetries, atom alignment, batching and configs."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geometry_model import GeometryReactionModel, GeometryStore, ragged_index
from train_3d import load_config, select_structures

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
INPUTS = {"geo_rdkit": ("rdkit", False), "geo_dft": ("dft", False), "geo_dft_ts": ("dft", True)}
REGIMES = ("random", "scaffold", "lofo", "loto")


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q  # may include a reflection


def structures(rng, sizes=(5, 8, 3), n_struct=3):
    start = np.concatenate([[0], np.cumsum(sizes)])
    n = start[-1]
    z = rng.choice([1, 6, 7, 8], size=n)
    grid = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)]) * 1.3
    xyz = [np.concatenate([grid[rng.permutation(27)[:s]] for s in sizes])
           + rng.normal(scale=0.1, size=(n, 3)) for _ in range(n_struct)]
    frag = [np.zeros(n, int) for _ in range(n_struct)]
    if len(sizes) > 1:
        frag[1][start[1] + 4:start[2]] = 1  # the product of reaction 1 is two molecules
    return z, start, xyz, frag


def model(use_ts, seed=0):
    torch.manual_seed(seed)
    return GeometryReactionModel(16, 2, 8, 5.0, use_ts, 16, 10.0).double().eval()


def evaluate(net, z, start, xyz, frag, idx=None):
    store = GeometryStore(z, start, list(zip(xyz, frag)), 5.0)
    for e in store.edges:
        e["vec"] = e["vec"].double()
    with torch.no_grad():
        return net(store.batch(torch.arange(store.n) if idx is None else torch.tensor(idx))).numpy()


def test_ragged_index():
    out = ragged_index(torch.tensor([10, 0, 5]), torch.tensor([2, 0, 3]))
    assert out.tolist() == [10, 11, 5, 6, 7]


@pytest.mark.parametrize("use_ts", [False, True])
def test_invariant_to_rigid_motion_of_every_molecule(use_ts):
    rng = np.random.default_rng(0)
    z, start, xyz, frag = structures(rng, n_struct=3 if use_ts else 2)
    net = model(use_ts)
    ref = evaluate(net, z, start, xyz, frag)
    moved = []
    for x, f in zip(xyz, frag):
        x = x.copy()
        for a, b in zip(start[:-1], start[1:]):
            for k in np.unique(f[a:b]):
                sel = np.arange(a, b)[f[a:b] == k]
                x[sel] = x[sel] @ rotation(rng) + rng.normal(size=3) * 5
        moved.append(x)
    np.testing.assert_allclose(evaluate(net, z, start, moved, frag), ref, atol=1e-5)
    # ... but not to a change of shape
    bent = [x.copy() for x in xyz]
    bent[-1][0] += 0.3
    assert abs(evaluate(net, z, start, bent, frag) - ref)[0].max() > 1e-6


@pytest.mark.parametrize("use_ts", [False, True])
def test_reverse_is_forward_of_the_swapped_reaction(use_ts):
    z, start, xyz, frag = structures(np.random.default_rng(1), n_struct=3 if use_ts else 2)
    net = model(use_ts)
    ref = evaluate(net, z, start, xyz, frag)
    out = evaluate(net, z, start, [xyz[1], xyz[0], *xyz[2:]], [frag[1], frag[0], *frag[2:]])
    np.testing.assert_allclose(out, ref[:, ::-1], atol=1e-10)
    assert abs(ref[:, 0] - ref[:, 1]).min() > 1e-6


def test_uses_the_atom_mapping():
    """Renumbering all structures together changes nothing; renumbering one side does."""
    z, start, xyz, frag = structures(np.random.default_rng(2), sizes=(6,), n_struct=3)
    z[:] = [6, 6, 6, 1, 1, 8]
    frag = [np.zeros(6, int)] * 3
    net = model(True)
    ref = evaluate(net, z, start, xyz, frag)
    perm = np.array([2, 0, 1, 4, 3, 5])
    np.testing.assert_allclose(evaluate(net, z[perm], start, [x[perm] for x in xyz], frag), ref,
                               atol=1e-10)
    one = evaluate(net, z, start, [xyz[0], xyz[1][perm], xyz[2]], frag)
    assert abs(one - ref).max() > 1e-7


def test_batching_and_order_do_not_matter():
    data = structures(np.random.default_rng(3))
    net = model(True)
    ref = evaluate(net, *data)
    np.testing.assert_allclose(evaluate(net, *data, idx=[2, 0]), ref[[2, 0]], atol=1e-10)


def test_molecules_of_one_side_do_not_interact():
    """The product logs of separate molecules overlap in space; no edge may join them."""
    z, start, xyz, frag = structures(np.random.default_rng(4))
    store = GeometryStore(z, start, list(zip(xyz, frag)), 5.0)
    b = store.batch(torch.tensor([1]))
    n = len(b.rxn)
    in_p = (b.edge_i >= n) & (b.edge_i < 2 * n)
    f = torch.as_tensor(frag[1][start[1]:start[2]])
    assert in_p.any() and (f[b.edge_i[in_p] - n] == f[b.edge_j[in_p] - n]).all()


def test_wrong_number_of_structures_is_rejected():
    data = structures(np.random.default_rng(5))
    with pytest.raises(ValueError, match="structures per reaction"):
        evaluate(model(False), *data)


def test_overlapping_atoms_are_rejected():
    z, start, xyz, frag = structures(np.random.default_rng(6))
    xyz[0][1] = xyz[0][0]
    with pytest.raises(ValueError, match="top of each other"):
        GeometryStore(z, start, list(zip(xyz, frag)), 5.0)


def test_configs_differ_only_in_the_input():
    cfg = {(n, r): load_config(CONFIGS / f"{n}_{r}.yaml") for n in INPUTS for r in REGIMES}
    common = []
    for (n, r), c in cfg.items():
        src, ts = INPUTS[n]
        assert c.pop("geometry") == {"reactant_product": src, "transition_state": ts}
        assert c.pop("regime") == r
        c.pop("description")
        common.append(c)
    assert all(c == common[0] for c in common)
    assert common[0]["sanity"] == {"train_subset_n": None, "predict_train": False,
                                   "val_every": 1}


def test_unknown_or_missing_keys_are_rejected(tmp_path):
    raw = yaml.safe_load((CONFIGS / "geo_dft_random.yaml").read_text())
    raw["network"]["width"] = raw["network"].pop("dim")
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="dim"):
        load_config(tmp_path / "bad.yaml")


def test_control_never_sees_dft_coordinates():
    n = np.zeros((2, 3))
    geo = {"r_dft": n + 1, "p_dft": n + 2, "ts_dft": n + 3, "r_rdkit": n + 4, "p_rdkit": n + 5,
           "frag_r": np.zeros(2), "frag_p": np.zeros(2)}
    seen = {name: [float(x[0, 0]) for x, _ in select_structures(
        geo, {"reactant_product": s, "transition_state": t})] for name, (s, t) in INPUTS.items()}
    assert seen == {"geo_rdkit": [4, 5], "geo_dft": [1, 2], "geo_dft_ts": [1, 2, 3]}

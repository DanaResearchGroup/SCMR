"""Reading the Q-Chem logs, atom order of separate products, RDKit control geometries."""

import io
import tarfile

import numpy as np
import pytest

import prepare_geometries as pg

HEAD = """
             Standard Nuclear Orientation (Angstroms)
    I     Atom           X                Y                Z
 ----------------------------------------------------------------
"""


def block(symbols, xyz):
    rows = "".join(f"{i:5d}      {s}  {x:16.10f} {y:16.10f} {z:16.10f}\n"
                   for i, (s, (x, y, z)) in enumerate(zip(symbols, xyz), 1))
    return HEAD + rows + " " + "-" * 64 + "\n Nuclear Repulsion Energy = 1.0 hartrees\n"


def embedded(smiles):
    mol = pg.parse_side(smiles)
    return mol, np.array([a.GetAtomicNum() for a in mol.GetAtoms()]), pg.embed_side(mol)[0]


SYMBOL = {v: k for k, v in pg.ATOMIC_NUMBER.items()}
# methanol + ethene, map numbers mixed over the two molecules
PRODUCTS = ("[C:1]([O:3][H:5])([H:6])([H:7])[H:8].[C:2]([H:9])([H:10])=[C:4]([H:11])[H:12]")
REACTANT = ("[C:1]([H:6])([H:7])([H:8])[O:3][C:2]([H:9])([H:10])[C:4]([H:5])([H:11])[H:12]")


def test_last_geometry_takes_the_last_block():
    text = block("CO", np.zeros((2, 3))) + block("CO", [[0, 0, 0], [0, 0, 1.2]])
    z, xyz = pg.last_geometry(text)
    assert z.tolist() == [6, 8] and xyz[1, 2] == 1.2


def test_cut_off_or_missing_geometry_is_an_error():
    with pytest.raises(pg.GeometryError, match="cut off"):
        pg.last_geometry(HEAD + "    1      C   0.0 0.0 0.0\n")
    with pytest.raises(pg.GeometryError, match="no geometry"):
        pg.last_geometry("nothing here")


def test_archive_reader_skips_other_files(tmp_path):
    path = tmp_path / "a.tar.gz"
    text = block("CO", [[0, 0, 0], [0, 0, 1.2]]).encode()
    with tarfile.open(path, "w:gz") as tar:
        for name in ("qm_logs/._rxn000007/r000007.log", "qm_logs/rxn000007/._r000007.log",
                     "qm_logs/rxn000007/r000007.log", "qm_logs/rxn000007/p000007_1.log"):
            info = tarfile.TarInfo(name)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))
    out = pg.read_archive(path)
    assert set(out) == {7} and set(out[7]) == {"r", "p1"}


def test_separate_products_are_put_in_map_order():
    rng = np.random.default_rng(0)
    p_mol, z, truth = embedded(PRODUCTS)
    _, _, r = embedded(REACTANT)
    frag = pg.fragment_index(p_mol)
    parts = []
    for k in (1, 0):  # logs in another order than the SMILES, atoms shuffled
        atoms = rng.permutation(np.flatnonzero(frag == k))
        parts.append((z[atoms], truth[atoms]))
    out = pg.match_products(p_mol, r, parts)
    assert np.isfinite(out).all()
    # every bonded pair of the SMILES has its true length, so each atom sits on its own site
    # (up to exchange of equivalent hydrogens)
    for i, j in pg.smiles_bonds(p_mol):
        assert abs(np.linalg.norm(out[i] - out[j]) - np.linalg.norm(truth[i] - truth[j])) < 0.03
    heavy = z > 1
    np.testing.assert_allclose(np.sort(out[heavy], 0), np.sort(truth[heavy], 0))


def test_bond_orders_choose_between_matches():
    """The skeleton of C-C=C with equal H counts removed is symmetric; the short bond decides."""
    xyz = np.array([[0.0, 0, 0], [1.50, 0, 0], [2.17, 1.15, 0]])  # long bond 0-1, short bond 1-2
    found = np.array([[0, 1, 2], [2, 1, 0]])
    pick = pg._best_match(found, xyz, {(0, 1): 2.0, (1, 2): 1.0}, np.zeros((3, 3)))
    assert pick.tolist() == [2, 1, 0]


def test_changed_product_is_rejected():
    p_mol, z, truth = embedded(PRODUCTS)
    _, _, r = embedded(REACTANT)
    frag = pg.fragment_index(p_mol)
    x = truth.copy()
    x[9] = x[3] + [0.0, 0.0, 1.09]  # a hydrogen of carbon 2 moved to carbon 4
    parts = [(z[frag == k], x[frag == k]) for k in (0, 1)]
    with pytest.raises(pg.GeometryError, match="differ from the SMILES"):
        pg.match_products(p_mol, r, parts)


def test_single_structure_out_of_order_is_rejected():
    mol, z, xyz = embedded(REACTANT)
    pg.check_order(mol, z, xyz, "reactant")
    swap = np.arange(len(z))
    swap[[4, 5]] = [5, 4]  # hydrogens on different carbons: elements agree, bonds do not
    with pytest.raises(pg.GeometryError, match="missing"):
        pg.check_order(mol, z, xyz[swap], "reactant")


def test_build_gives_all_arrays_in_map_order():
    r_mol, z, r = embedded(REACTANT)
    p_mol, _, p = embedded(PRODUCTS)
    f = pg.fragment_index(p_mol)
    logs = {"r": (z, r), "ts": (z, r + 0.1), "p0": (z[f == 0], p[f == 0]), "p1": (z[f == 1], p[f == 1])}
    task = ["rxn000000", f"{REACTANT}>>{PRODUCTS}", logs, pg.embed_smiles(REACTANT),
            pg.embed_smiles(PRODUCTS)]
    out = pg.build(task)
    assert "dropped" not in out
    assert out["frag_r"].tolist() == [0] * 12 and set(out["frag_p"]) == {0, 1}
    for key in ("r_dft", "p_dft", "ts_dft", "r_rdkit", "p_rdkit"):
        assert out[key].shape == (12, 3) and np.isfinite(out[key]).all()
    logs.pop("ts")
    assert pg.build(task)["dropped"] == "a log is missing"
    logs["ts"] = (z, r)
    task[4] = "RDKit cannot embed the molecule"
    assert pg.build(task)["dropped"] == task[4]


def test_rdkit_geometry_is_reproducible():
    mol = pg.parse_side(REACTANT)
    a, how = pg.embed_side(mol)
    np.testing.assert_array_equal(a, pg.embed_side(mol)[0])
    assert how == "mmff"

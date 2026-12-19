"""Generate the small raw-like fixture used by the data-preparation and split tests.

Writes ``prep_raw.csv`` next to this script. Run from the repository root:

    python baseline/tests/data/prep_make_fixture.py

The fixture imitates the layout of the RDB7 ``ccsdtf12_dz.csv`` file (columns
``idx, rsmi, psmi, ea, dh, rmg_family``). The reactions are built with RDKit so
that the atom maps are consistent: a radical is taken, explicit hydrogens are
added, every atom gets a map number, and the product is created by editing bonds
on a copy of the same molecule (so map numbers are preserved). The family labels
are illustrative and the barrier and enthalpy values are synthetic; they are not
taken from RDB7.

Rows deliberately included (see ``build_rows``):
  * clean reactions in three families above a small size threshold
    (intra_H_migration, R_Addition_MultipleBond, Intra_R_Add_Endocyclic) and one
    small family (Intra_Disproportionation);
  * acyclic, alicyclic and aromatic reactants; two-product reactions;
  * an exact duplicate (same reaction, different map numbering, other barrier);
  * an exact duplicate carrying a different family label;
  * a reverse pair (one reaction written in both directions);
  * an E/Z pair that only differs in stereochemistry;
  * degenerate (identity) hydrogen shifts;
  * a broken SMILES, a heavy atom without map number, a hydrogen without map
    number, an unbalanced reaction, a NaN barrier and a missing family label;
  * one reaction whose reverse barrier is negative and one whose reverse barrier
    is between 0 and 0.5 kcal/mol.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from rdkit import Chem

OUT = Path(__file__).resolve().parent / "prep_raw.csv"
VALENCE = {1: 1, 6: 4, 7: 3, 8: 2}


def mapped(smiles: str) -> Chem.Mol:
    """Return the molecule with explicit H; heavy atom i gets map number i + 1."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    return mol


def finish(rw: Chem.RWMol) -> Chem.Mol:
    """Recompute radical electrons from the bonds and sanitise."""
    for atom in rw.GetAtoms():
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        valence = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        atom.SetNumRadicalElectrons(max(VALENCE[atom.GetAtomicNum()] - int(round(valence)), 0))
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def h_shift(smiles: str, acceptor: int, donor: int) -> tuple[Chem.Mol, Chem.Mol]:
    """Move one hydrogen from heavy atom ``donor`` to heavy atom ``acceptor``."""
    mol = mapped(smiles)
    rw = Chem.RWMol(mol)
    h = next(n.GetIdx() for n in rw.GetAtomWithIdx(donor).GetNeighbors() if n.GetAtomicNum() == 1)
    rw.RemoveBond(donor, h)
    rw.AddBond(acceptor, h, Chem.BondType.SINGLE)
    return mol, finish(rw)


def beta_scission(smiles: str, radical: int, b: int, c: int) -> tuple[Chem.Mol, Chem.Mol]:
    """Break bond b-c and turn radical-b into a double bond."""
    mol = mapped(smiles)
    rw = Chem.RWMol(mol)
    rw.RemoveBond(b, c)
    rw.GetBondBetweenAtoms(radical, b).SetBondType(Chem.BondType.DOUBLE)
    return mol, finish(rw)


def smi(mol: Chem.Mol) -> str:
    return Chem.MolToSmiles(mol)


def renumber(mol: Chem.Mol, offset: int = 100) -> Chem.Mol:
    """Same molecule with all map numbers shifted (a differently numbered copy)."""
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(atom.GetAtomMapNum() + offset)
    return mol


def build_rows() -> list[dict]:
    rng = random.Random(7)

    def values() -> tuple[float, float]:
        return round(rng.uniform(8.0, 60.0), 3), round(rng.uniform(-25.0, 25.0), 3)

    rows: list[dict] = []

    def add(r, p, family, ea=None, dh=None):
        e, d = values()
        rows.append({
            "rsmi": r if isinstance(r, str) else smi(r),
            "psmi": p if isinstance(p, str) else smi(p),
            "ea": e if ea is None else ea,
            "dh": d if dh is None else dh,
            "rmg_family": family,
        })

    # intra_H_migration: (smiles, acceptor, donor)
    hmig = [
        ("[CH2]CCC", 0, 3),        # degenerate: identity after unmapping
        ("[CH2]CCCC", 0, 3),
        ("[CH2]CCCC", 0, 4),       # degenerate: identity after unmapping
        ("[CH2]CCO", 0, 3),
        ("[O]CCC", 0, 3),
        ("[O]CCCC", 0, 4),
        ("[CH2]CC1CCCC1", 0, 3),
        ("[CH2]Cc1ccccc1", 0, 3),
        ("[CH2]CCC1CCCCC1", 0, 4),
        ("[O]CC1CCCC1", 0, 3),
        ("[CH2]C/C=C/CC", 0, 5),   # E isomer
        ("[CH2]C/C=C\\CC", 0, 5),  # Z isomer: same reaction if stereo is ignored
        ("[CH2]CCN", 0, 3),
        ("[NH]CCC", 0, 3),
    ]
    hmig_mols = []
    for s, a, d in hmig:
        r, p = h_shift(s, a, d)
        hmig_mols.append((r, p))
        add(r, p, "intra_H_migration")

    # R_Addition_MultipleBond (written as the beta-scission direction, two products)
    scission = [
        ("CC[O]", 2, 1, 0),
        ("CCC[O]", 3, 2, 1),
        ("CC(C)[O]", 3, 1, 0),
        ("[CH2]CC", 0, 1, 2),
        ("[CH2]CCC", 0, 1, 2),
        ("[CH2]C(C)C", 0, 1, 2),
        ("[CH2]CC1CCCC1", 0, 1, 2),
        ("[O]C(C)c1ccccc1", 0, 1, 2),
        ("[CH2]COC", 0, 1, 2),
    ]
    sc_mols = []
    for s, a, b, c in scission:
        r, p = beta_scission(s, a, b, c)
        sc_mols.append((r, p))
        add(r, p, "R_Addition_MultipleBond")

    # Intra_R_Add_Endocyclic (ring-opening direction)
    ring_open = [
        ("[CH2]C1CC1", 0, 1, 2),
        ("[CH2]C1CCC1", 0, 1, 2),
        ("[O]C1CC1", 0, 1, 2),
        ("[O]C1CCCC1", 0, 1, 2),
        ("[CH2]C1CCOC1", 0, 1, 2),
        ("[CH2]C1COC1", 0, 1, 2),
    ]
    ro_mols = []
    for s, a, b, c in ring_open:
        r, p = beta_scission(s, a, b, c)
        ro_mols.append((r, p))
        add(r, p, "Intra_R_Add_Endocyclic")

    # Small family (below the test threshold)
    r, p = h_shift("[CH2]CCCCC", 0, 4)
    add(r, p, "Intra_Disproportionation")

    # Exact duplicate: H shift in [CH2]CCCC (row 1) renumbered, other barrier
    r, p = hmig_mols[1]
    add(renumber(r), renumber(p), "intra_H_migration", ea=rows[1]["ea"] + 1.3, dh=rows[1]["dh"])
    # Exact duplicate with a different family label: scission of CCC[O]
    r, p = sc_mols[1]
    add(renumber(r, 50), renumber(p, 50), "Intra_Disproportionation")
    # Reverse pair: ring closure of the first ring-opening reaction
    fwd = rows[14 + 9]  # first Intra_R_Add_Endocyclic row
    add(fwd["psmi"], fwd["rsmi"], "Intra_R_Add_Endocyclic",
        ea=round(fwd["ea"] - fwd["dh"], 3), dh=-fwd["dh"])

    # Reverse barrier checks: negative and between 0 and 0.5 kcal/mol
    r, p = h_shift("[CH2]CCCCCC", 0, 4)
    add(r, p, "intra_H_migration", ea=10.0, dh=12.0)
    r, p = beta_scission("[CH2]CCCC", 0, 1, 2)
    add(r, p, "R_Addition_MultipleBond", ea=20.0, dh=19.7)

    # Faulty rows -------------------------------------------------------------
    good_r, good_p = h_shift("[CH2]CCCCO", 0, 4)
    # broken SMILES (unclosed bracket)
    add(smi(good_r)[:-3], good_p, "intra_H_migration")
    # heavy atom without map number (in the reactant)
    r = Chem.Mol(good_r)
    r.GetAtomWithIdx(2).SetAtomMapNum(0)
    add(r, good_p, "intra_H_migration")
    # hydrogen without map number (same H unmapped on both sides)
    r, p = Chem.Mol(good_r), Chem.Mol(good_p)
    hmap = next(a.GetAtomMapNum() for a in r.GetAtoms() if a.GetAtomicNum() == 1)
    for m in (r, p):
        for a in m.GetAtoms():
            if a.GetAtomMapNum() == hmap:
                a.SetAtomMapNum(0)
    add(r, p, "intra_H_migration")
    # unbalanced: one hydrogen missing in the product
    rw = Chem.RWMol(good_p)
    rw.RemoveAtom(next(a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1))
    add(good_r, finish(rw), "intra_H_migration")
    # NaN barrier
    add(good_r, good_p, "intra_H_migration", ea=float("nan"))
    # missing family label
    add(good_r, good_p, "")

    for i, row in enumerate(rows):
        row["idx"] = i
    return rows


def main() -> None:
    rows = build_rows()
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["idx", "rsmi", "psmi", "ea", "dh", "rmg_family"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()

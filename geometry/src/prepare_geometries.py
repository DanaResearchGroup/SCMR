"""Extract the RDB7 geometries in atom-map order and build RDKit control geometries.

Usage (from the repository root, after the shared data step prepare.py):

    python baseline/data/download.py --files wb97xd3.tar.gz --raw-dir geometry/data/raw \\
        --checksums geometry/data/checksums.json                    # 1.4 GB
    python geometry/src/prepare_geometries.py [--jobs 4]

Input: the Q-Chem logs of RDB7 (Zenodo 6618262, wb97xd3.tar.gz; one folder per reaction with the
reactant, the transition state and one log per product molecule, optimised at
wB97X-D3/def2-TZVP). Only the last "Standard Nuclear Orientation" block of each log is used.
Energies are never read: they are the quantity the models predict.

Output (git-ignored): geometry/data/processed/geometries.npz with, for every kept reaction,
atoms in atom-map order (atom k of every array is the atom with map number k + 1):
    reaction_id [n], start [n + 1] (atoms of reaction i are start[i]:start[i + 1]),
    z [N] atomic numbers, frag_r / frag_p [N] molecule index of the atom on each side,
    r_dft, p_dft, ts_dft, r_rdkit, p_rdkit [N, 3] coordinates in Angstrom.
Molecules of one side do not share a coordinate frame (each was optimised alone), so distances
between atoms with different frag_r / frag_p mean nothing.

Atom order: the reactant, TS and single-product logs list the atoms in map order (checked for the
elements and that every bond of the SMILES is there). The logs of separate products are numbered from 1 per molecule and are
matched to the product SMILES by their bond graph. When several matches exist (equivalent atoms),
the one is taken whose bond lengths fit the bond orders of the SMILES best and, among equals, whose
distances are closest to those of the reactant geometry. The TS is not used for this choice.

A reaction is dropped, for every input version alike, when the bonds of a separately optimised
product do not agree with the SMILES (it changed into another molecule when it was re-optimised
alone, e.g. a carbene into an alkene), when a bond is missing in another structure, or when RDKit cannot embed one of its molecules. The dropped
reactions and the reasons go to geometry/results/geometry_report.json.

RDKit control geometries use the SMILES only: ETKDGv3 with a fixed seed, 10 conformers, MMFF94
optimisation (UFF without MMFF parameters), lowest force-field energy kept.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import tarfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from paths import ARCHIVE, GEOMETRIES, REACTIONS, REPORT  # noqa: I001 (also sets the import path)

from common import sha256_file, write_json

ATOMIC_NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8}
COVALENT_RADIUS = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}  # Angstrom
BOND_FACTORS = (1.3, 1.25, 1.2, 1.15, 1.35, 1.4, 1.45, 1.5)  # tried in this order
ORDER_FACTOR = 1.4  # for structures that keep the map order
LOG_NAME = re.compile(r"(?:^|/)rxn(\d{6})/(r|ts|p)\d{6}(?:_(\d+))?\.log$")
ORIENTATION = "Standard Nuclear Orientation (Angstroms)"
N_CONFORMERS = 10
MAX_MATCHES = 20000


class GeometryError(ValueError):
    """A structure that cannot be used; the message is the reason in the report."""


# --------------------------------------------------------------------------------------------
# Q-Chem logs
# --------------------------------------------------------------------------------------------
def last_geometry(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Atomic numbers and coordinates of the last standard orientation of a Q-Chem log."""
    i = text.rfind(ORIENTATION)
    if i < 0:
        raise GeometryError("no geometry in the log")
    z, xyz = [], []
    for line in text[i:].splitlines()[3:]:
        if line.lstrip().startswith("---"):
            break
        _, element, *c = line.split()
        z.append(ATOMIC_NUMBER[element])
        xyz.append([float(v) for v in c])
    else:
        raise GeometryError("geometry block is cut off")
    return np.array(z), np.array(xyz).reshape(-1, 3)


def read_archive(path: Path) -> dict[int, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """{reaction index: {"r": geometry, "ts": geometry, "p" or "p0", "p1", ...: geometry}}"""
    out: dict[int, dict] = {}
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            m = LOG_NAME.search(member.name)
            if m is None or not member.isfile():
                continue
            text = tar.extractfile(member).read().decode("utf-8", errors="replace")
            out.setdefault(int(m[1]), {})[m[2] + (m[3] or "")] = last_geometry(text)
    return out


# --------------------------------------------------------------------------------------------
# Atom order
# --------------------------------------------------------------------------------------------
def parse_side(smiles: str):
    """RDKit molecule of one side with its atoms in map order."""
    from rdkit import Chem

    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    order = sorted(range(mol.GetNumAtoms()), key=lambda i: mol.GetAtomWithIdx(i).GetAtomMapNum())
    mol = Chem.RenumberAtoms(mol, order)
    if [a.GetAtomMapNum() for a in mol.GetAtoms()] != list(range(1, mol.GetNumAtoms() + 1)):
        raise GeometryError("atom maps are not 1..n")
    return mol


def smiles_bonds(mol) -> dict[tuple[int, int], float]:
    return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))): b.GetBondTypeAsDouble()
            for b in mol.GetBonds()}


def geometry_bonds(z: np.ndarray, xyz: np.ndarray, factor: float) -> set[tuple[int, int]]:
    """Atom pairs closer than factor times the sum of their covalent radii."""
    rad = np.array([COVALENT_RADIUS[int(v)] for v in z])
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    i, j = np.nonzero(np.triu(d < factor * (rad[:, None] + rad[None]), k=1))
    return set(zip(i.tolist(), j.tolist()))


def check_order(mol, z: np.ndarray, xyz: np.ndarray, label: str) -> None:
    """The log lists the atoms of ``mol`` in map order: same elements, and every bond of the SMILES
    is a short distance. Further short distances are allowed: some strained carbenes and
    zwitterions have a contact that the SMILES does not draw, which says nothing on the order."""
    if [a.GetAtomicNum() for a in mol.GetAtoms()] != z.tolist():
        raise GeometryError(f"{label}: elements are not in map order")
    if not set(smiles_bonds(mol)) <= geometry_bonds(z, xyz, ORDER_FACTOR):
        raise GeometryError(f"{label}: a bond of the SMILES is missing in the DFT structure")


def _skeleton(z, bonds):
    """Molecule with elements and single bonds only, for matching by connectivity."""
    from rdkit import Chem

    m = Chem.RWMol()
    for v in z:
        a = Chem.Atom(int(v))
        a.SetNoImplicit(True)
        m.AddAtom(a)
    for i, j in bonds:
        m.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    return m.GetMol()


def match_products(mol, r_xyz: np.ndarray, parts: list[tuple[np.ndarray, np.ndarray]]):
    """Coordinates of separately optimised products in map order.

    ``mol``: product side in map order; ``parts``: one (z, xyz) per product log.
    """
    from rdkit import Chem

    order = smiles_bonds(mol)
    frags = [np.array(f) for f in Chem.GetMolFrags(mol)]
    if sorted(map(len, frags)) != sorted(len(z) for z, _ in parts):
        raise GeometryError("product: logs and SMILES have different molecules")
    z_all = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    out = np.full((len(z_all), 3), np.nan)
    free = list(range(len(frags)))
    for z, xyz in parts:
        hit = None
        for factor in BOND_FACTORS:
            query = _skeleton(z, geometry_bonds(z, xyz, factor))
            for fi in free:
                atoms = frags[fi]
                if len(atoms) != len(z):
                    continue
                pos = {int(a): k for k, a in enumerate(atoms)}
                bonds = {(pos[i], pos[j]): o for (i, j), o in order.items() if i in pos}
                if len(bonds) != query.GetNumBonds():
                    continue
                found = _skeleton(z_all[atoms], bonds).GetSubstructMatches(
                    query, uniquify=False, maxMatches=MAX_MATCHES)
                if found:
                    hit = fi, atoms, bonds, found
                    break
            if hit:
                break
        if hit is None:
            raise GeometryError("product: bonds of the DFT structure differ from the SMILES")
        fi, atoms, bonds, found = hit
        free.remove(fi)
        out[atoms] = xyz[_best_match(np.array(found), xyz, bonds, r_xyz[atoms])]
    return out


def _best_match(found: np.ndarray, xyz: np.ndarray, bonds: dict, r_xyz: np.ndarray) -> np.ndarray:
    """Choose among equivalent matches; returns ``pick`` with new atom k = log atom pick[k]."""
    pick = np.argsort(found, axis=1)  # found[m, log atom] = fragment atom
    if len(pick) == 1:
        return pick[0]
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    if bonds:
        ij = np.array(list(bonds))
        o = np.array(list(bonds.values()))
        # High bond orders belong on short bonds.
        s1 = (d[pick[:, ij[:, 0]], pick[:, ij[:, 1]]] * o).sum(1)
        pick = pick[s1 <= s1.min() + 0.05]
    dr = np.linalg.norm(r_xyz[:, None] - r_xyz[None], axis=-1)
    s2 = np.array([np.abs(d[np.ix_(p, p)] - dr).sum() for p in pick])
    return pick[int(np.argmin(np.round(s2, 6)))]


def fragment_index(mol) -> np.ndarray:
    from rdkit import Chem

    out = np.zeros(mol.GetNumAtoms(), dtype=np.int8)
    for k, atoms in enumerate(Chem.GetMolFrags(mol)):
        out[list(atoms)] = k
    return out


# --------------------------------------------------------------------------------------------
# RDKit control geometries
# --------------------------------------------------------------------------------------------
def embed_side(mol, n_conformers: int = N_CONFORMERS) -> tuple[np.ndarray, str]:
    """Force-field geometry of every molecule of one side from its SMILES only.

    Returns coordinates in map order and how they were made ("mmff", "uff" or "etkdg", the
    weakest method used, with "+relaxed" when the embedding needed looser settings).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    out = np.full((mol.GetNumAtoms(), 3), np.nan)
    methods, relaxed = set(), False
    index: list = []
    frags = Chem.GetMolFrags(mol, asMols=True, fragsMolAtomMapping=index)
    for frag, atoms in zip(frags, index):
        for a in frag.GetAtoms():
            a.SetAtomMapNum(0)
        ids: list[int] = []
        for attempt in range(3):
            p = AllChem.ETKDGv3()
            p.randomSeed = 7
            if attempt >= 1:
                p.useRandomCoords = True
                p.maxIterations = 30
            if attempt == 2:  # strained rings: no torsion knowledge, stereo not enforced
                p.useBasicKnowledge = p.useExpTorsionAnglePrefs = False
                p.enforceChirality = False
            ids = list(AllChem.EmbedMultipleConfs(frag, n_conformers, p))
            if ids:
                relaxed |= attempt == 2
                break
        if not ids:
            raise GeometryError("RDKit cannot embed the molecule")
        best, method = 0, "etkdg"
        if AllChem.MMFFHasAllMoleculeParams(frag):
            res, method = AllChem.MMFFOptimizeMoleculeConfs(frag, maxIters=1000), "mmff"
        elif AllChem.UFFHasAllMoleculeParams(frag):
            res, method = AllChem.UFFOptimizeMoleculeConfs(frag, maxIters=1000), "uff"
        else:
            res = None
        if res:
            energies = [e if math.isfinite(e) else math.inf for _, e in res]
            best = int(np.argmin(energies))
        methods.add(method)
        out[list(atoms)] = frag.GetConformer(ids[best]).GetPositions()
    if not np.isfinite(out).all():
        raise GeometryError("RDKit geometry is not finite")
    weakest = next(m for m in ("etkdg", "uff", "mmff") if m in methods)
    return out, weakest + ("+relaxed" if relaxed else "")


# --------------------------------------------------------------------------------------------
# One reaction
# --------------------------------------------------------------------------------------------
def embed_smiles(smiles: str):
    """embed_side for a pool: (coordinates, method) or the reason of the failure."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        return embed_side(parse_side(smiles))
    except GeometryError as exc:
        return str(exc)


def build(task) -> dict:
    """All arrays of one reaction, or {"dropped": reason}.

    ``task``: reaction id, reaction SMILES, logs, and the results of embed_smiles for both sides.
    """
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    rid, rxn_smiles, logs, *embedded = task
    try:
        r_smi, p_smi = rxn_smiles.split(">>")
        r_mol, p_mol = parse_side(r_smi), parse_side(p_smi)
        if "r" not in logs or "ts" not in logs or not any(k.startswith("p") for k in logs):
            raise GeometryError("a log is missing")
        zr, r = logs["r"]
        zt, ts = logs["ts"]
        check_order(r_mol, zr, r, "reactant")
        if zt.tolist() != zr.tolist():
            raise GeometryError("TS: elements are not in map order")
        if "p" in logs:
            zp, p = logs["p"]
            check_order(p_mol, zp, p, "product")
        else:
            p = match_products(p_mol, r, [logs[k] for k in sorted(logs) if k.startswith("p")])
        for side in embedded:
            if isinstance(side, str):
                raise GeometryError(side)
        (r_rd, how_r), (p_rd, how_p) = embedded
    except GeometryError as exc:
        return {"reaction_id": rid, "dropped": str(exc)}
    return {"reaction_id": rid, "z": zr, "r_dft": r, "p_dft": p, "ts_dft": ts,
            "r_rdkit": r_rd, "p_rdkit": p_rd, "frag_r": fragment_index(r_mol),
            "frag_p": fragment_index(p_mol), "how": (how_r, how_p)}


ARRAYS = {"z": np.int64, "frag_r": np.int8, "frag_p": np.int8, "r_dft": np.float32,
          "p_dft": np.float32, "ts_dft": np.float32, "r_rdkit": np.float32, "p_rdkit": np.float32}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RDB7 geometries in atom-map order")
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--reactions", type=Path, default=REACTIONS)
    ap.add_argument("--out", type=Path, default=GEOMETRIES)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)

    df = pd.read_csv(a.reactions, usecols=["reaction_id", "direction", "rxn_smiles"])
    df = df[df["direction"] == "forward"]
    logs = read_archive(a.archive)
    print(f"read {sum(map(len, logs.values()))} logs of {len(logs)} reactions", flush=True)
    sides = sorted({s for smi in df["rxn_smiles"] for s in smi.split(">>")})
    with Pool(a.jobs) as pool:
        made = {}
        for k, result in enumerate(pool.imap(embed_smiles, sides, chunksize=20), 1):
            made[sides[k - 1]] = result
            if k % 2000 == 0 or k == len(sides):
                print(f"RDKit geometries: {k} of {len(sides)}", flush=True)
        tasks = [(rid, smi, logs.get(int(rid[3:]), {}), *(made[s] for s in smi.split(">>")))
                 for rid, smi in zip(df["reaction_id"], df["rxn_smiles"])]
        results = pool.map(build, tasks, chunksize=50)

    kept = [r for r in results if "dropped" not in r]
    dropped = {r["reaction_id"]: r["dropped"] for r in results if "dropped" in r}
    data = {k: np.concatenate([r[k] for r in kept]).astype(t) for k, t in ARRAYS.items()}
    data["start"] = np.concatenate([[0], np.cumsum([len(r["z"]) for r in kept])]).astype(np.int64)
    data["reaction_id"] = np.array([r["reaction_id"] for r in kept])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **data)

    report = {
        "archive": a.archive.name, "n_reactions": len(results), "n_kept": len(kept),
        "n_dropped": len(dropped), "n_atoms": int(len(data["z"])),
        "max_atoms": int(np.diff(data["start"]).max()),
        "dropped_by_reason": dict(Counter(dropped.values()).most_common()),
        "rdkit_method_reactant": dict(Counter(r["how"][0] for r in kept).most_common()),
        "rdkit_method_product": dict(Counter(r["how"][1] for r in kept).most_common()),
        "arrays_sha256": arrays_digest(data),
        "reactions_sha256": sha256_file(a.reactions), "dropped": dropped,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.report, report)
    print(json.dumps({k: v for k, v in report.items() if k != "dropped"}, indent=2))
    return 0


def arrays_digest(data: dict[str, np.ndarray]) -> str:
    """Hash of the DFT arrays (the RDKit ones can differ in the last digits between machines)."""
    import hashlib

    h = hashlib.sha256()
    for key in ("reaction_id", "start", "z", "frag_r", "frag_p", "r_dft", "p_dft", "ts_dft"):
        h.update(np.ascontiguousarray(data[key]).tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())

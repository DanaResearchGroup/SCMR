"""Bond changes of an atom-mapped reaction and the reaction-type keys built from them.

Pure functions, no file I/O. Used by ``baseline/data/prepare.py`` (reaction types written to the
processed data) and ``baseline/analysis/bond_change_groups.py`` (analysis of the keys).

For every reaction the bond changes are read from the atom maps: both sides are parsed with
RDKit keeping the explicit, mapped hydrogens, every bond is identified by the pair of map
numbers of its atoms, and a bond counts as changed if it exists on one side only or exists on
both sides with a different bond order (order 0 = no bond).

Bond orders are computed in three modes:

* ``aromatic``: RDKit bond orders after sanitisation (aromatic bonds have order 1.5);
* ``kekule``: after ``Chem.Kekulize(mol, clearAromaticFlags=True)`` on each side separately;
* ``kekule_min``: Kekule orders, but over all Kekule structures of the two sides the pair with
  the fewest bond changes is used (ties broken by the smallest L1 key). This removes the
  dependence on which Kekule structure RDKit picks for each side.

Three reaction-type keys are derived from the list of changes (each key is a sorted multiset
rendered as a string, parts joined by spaces):

* L1 ``detailed``: ``<elemA>-<elemB>:<order before>><order after>`` per changed bond,
  elements sorted alphabetically, e.g. ``C-H:1>0 C-O:2>1 H-O:0>1``.
* L2 ``typed``: ``<elemA>-<elemB>:<formed|broken|up|down>`` per changed bond.
* L3 ``counts``: element identity is dropped except for hydrogen. Changes are split into
  three classes by the atoms involved, ``XX`` (heavy-heavy), ``XH`` (heavy-hydrogen) and
  ``HH`` (hydrogen-hydrogen), and within each class counted as ``b`` (broken), ``f`` (formed)
  and ``c`` (order changed, up or down). Classes with no change are left out, e.g.
  ``XH:b1f1 XX:b0f0c2``.

Every key is direction-invariant: the key of the reverse reaction is built by swapping
before/after (formed<->broken, up<->down) and the lexicographically smaller of the two strings
is used, so a reaction and its reverse always get the same key. A reaction without any bond
change has the empty string as every key.
"""

from __future__ import annotations

from collections import Counter

from rdkit import Chem

MODES = ("aromatic", "kekule", "kekule_min")
LEVELS = ("L1", "L2", "L3")
LEVEL_NAMES = {"L1": "detailed", "L2": "typed", "L3": "counts"}


def parse_side(smiles: str, kekulize: bool) -> Chem.Mol:
    """Parse one side of a reaction SMILES, keeping explicit hydrogens."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}")
    if kekulize:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def bond_table(mol: Chem.Mol) -> tuple[dict[frozenset, float], dict[int, str]]:
    """Map {frozenset(mapA, mapB): bond order} and {map number: element symbol}."""
    elements = {}
    for atom in mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m == 0:
            raise ValueError("unmapped atom in reaction SMILES")
        if m in elements:
            raise ValueError(f"duplicate atom map number {m}")
        elements[m] = atom.GetSymbol()
    bonds = {}
    for bond in mol.GetBonds():
        a = bond.GetBeginAtom().GetAtomMapNum()
        b = bond.GetEndAtom().GetAtomMapNum()
        bonds[frozenset((a, b))] = bond.GetBondTypeAsDouble()
    return bonds, elements


def kekule_forms(mol: Chem.Mol, max_forms: int = 256) -> list[dict[frozenset, float]]:
    """All Kekule bond tables of a sanitised (aromatic) molecule.

    The atoms that carry an aromatic double bond in RDKit's own Kekule structure are kept
    fixed; every perfect matching of these atoms over the aromatic bonds gives one Kekule
    structure. Non-aromatic bonds keep their order. Returns RDKit's structure first.
    """
    base, _ = bond_table(Chem.Mol(mol))
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    kek_bonds, _ = bond_table(kek)
    arom = [k for k, v in base.items() if v == 1.5]
    if not arom:
        return [kek_bonds]
    covered = sorted({m for k in arom if kek_bonds[k] == 2.0 for m in k})
    nbrs: dict[int, list[int]] = {m: [] for m in covered}
    for k in arom:
        a, b = tuple(k)
        if a in nbrs and b in nbrs:
            nbrs[a].append(b)
            nbrs[b].append(a)
    forms: list[dict[frozenset, float]] = [kek_bonds]
    seen = {frozenset(k for k in arom if kek_bonds[k] == 2.0)}

    def rec(free: set[int], chosen: list[frozenset]) -> None:
        if len(forms) >= max_forms:
            return
        if not free:
            dbl = frozenset(chosen)
            if dbl not in seen:
                seen.add(dbl)
                form = dict(kek_bonds)
                for k in arom:
                    form[k] = 2.0 if k in dbl else 1.0
                forms.append(form)
            return
        a = min(free)
        for b in nbrs[a]:
            if b in free:
                rec(free - {a, b}, chosen + [frozenset((a, b))])

    rec(set(covered), [])
    return forms


def _diff(rb, pb, elements) -> list[tuple[str, str, float, float]]:
    changes = []
    for pair in set(rb) | set(pb):
        before, after = rb.get(pair, 0.0), pb.get(pair, 0.0)
        if before != after:
            ea, eb = sorted(elements[m] for m in pair)
            changes.append((ea, eb, before, after))
    return changes


def bond_tables(rxn_smiles: str, mode: str = "aromatic"):
    """(reactant bonds, product bonds, elements) for one reaction in the given mode.

    ``mode`` is one of ``aromatic`` (RDKit aromatic orders, 1.5), ``kekule`` (RDKit's Kekule
    structure of each side, chosen independently) or ``kekule_min`` (over all Kekule
    structures of both sides, the pair with the fewest bond changes; ties broken by the
    smallest L1 key).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    reac, prod = rxn_smiles.split(">>")
    r_mol = parse_side(reac, mode == "kekule")
    p_mol = parse_side(prod, mode == "kekule")
    rb, re_ = bond_table(r_mol)
    pb, pe = bond_table(p_mol)
    if re_ != pe:
        raise ValueError("reactant and product atom maps or elements differ")
    if mode != "kekule_min":
        return rb, pb, re_
    best = None
    p_forms = kekule_forms(p_mol)
    for rf in kekule_forms(r_mol):
        for pf in p_forms:
            ch = _diff(rf, pf, re_)
            score = (len(ch), keys_from_changes(ch)["L1"])
            if best is None or score < best[0]:
                best = (score, rf, pf)
    return best[1], best[2], re_


def bond_changes(rxn_smiles: str, mode: str = "aromatic") -> list[tuple[str, str, float, float]]:
    """List of (elemA, elemB, order before, order after) for every changed bond.

    elemA <= elemB alphabetically; order 0 means no bond. See ``bond_tables`` for ``mode``.
    """
    return _diff(*bond_tables(rxn_smiles, mode))


def _fmt_order(x: float) -> str:
    return f"{x:g}"


def _change_type(before: float, after: float) -> str:
    if before == 0:
        return "formed"
    if after == 0:
        return "broken"
    return "up" if after > before else "down"


def _l1(changes) -> str:
    return " ".join(sorted(f"{a}-{b}:{_fmt_order(x)}>{_fmt_order(y)}" for a, b, x, y in changes))


def _l2(changes) -> str:
    return " ".join(sorted(f"{a}-{b}:{_change_type(x, y)}" for a, b, x, y in changes))


def _l3(changes) -> str:
    counts: dict[str, Counter] = {}
    for a, b, x, y in changes:
        n_h = (a == "H") + (b == "H")
        cls = {0: "XX", 1: "XH", 2: "HH"}[n_h]
        kind = {"formed": "f", "broken": "b"}.get(_change_type(x, y), "c")
        counts.setdefault(cls, Counter())[kind] += 1
    parts = []
    for cls in sorted(counts):
        c = counts[cls]
        s = f"{cls}:b{c['b']}f{c['f']}"
        if c["c"]:
            s += f"c{c['c']}"
        parts.append(s)
    return " ".join(parts)


KEY_FUNCS = {"L1": _l1, "L2": _l2, "L3": _l3}


def keys_from_changes(changes) -> dict[str, str]:
    """Direction-invariant keys for all levels (minimum over the two directions)."""
    reverse = [(a, b, y, x) for a, b, x, y in changes]
    return {lvl: min(f(changes), f(reverse)) for lvl, f in KEY_FUNCS.items()}


def reaction_keys(rxn_smiles: str, mode: str = "aromatic") -> dict[str, str]:
    return keys_from_changes(bond_changes(rxn_smiles, mode))


def spurious_kekule_changes(rxn_smiles: str, mode: str = "kekule") -> int:
    """Number of bonds aromatic on both sides whose Kekule orders differ between the sides.

    In ``kekule`` mode some of these are artefacts of RDKit choosing a Kekule structure for
    each side independently; in ``kekule_min`` mode they are the minimum needed (for example
    when a hydrogen moves between atoms of an aromatic ring).
    """
    ra, pa, _ = bond_tables(rxn_smiles, "aromatic")
    rk, pk, _ = bond_tables(rxn_smiles, mode)
    return sum(
        1 for pair in set(ra) & set(pa)
        if ra[pair] == 1.5 and pa[pair] == 1.5 and rk[pair] != pk[pair]
    )


def side_info(rxn_smiles: str) -> dict:
    reac, prod = rxn_smiles.split(">>")
    r, p = parse_side(reac, False), parse_side(prod, False)
    charged = [any(a.GetFormalCharge() != 0 for a in m.GetAtoms()) for m in (r, p)]
    aromatic = [any(b.GetIsAromatic() for b in m.GetBonds()) for m in (r, p)]
    charge = [{a.GetAtomMapNum(): a.GetFormalCharge() for a in m.GetAtoms()} for m in (r, p)]
    return {
        "charge_change": charge[0] != charge[1],
        "n_kekule_forms_reactant": len(kekule_forms(r)),
        "n_kekule_forms_product": len(kekule_forms(p)),
        "n_reactants": len(Chem.GetMolFrags(r)),
        "n_products": len(Chem.GetMolFrags(p)),
        "charged_reactant": charged[0],
        "charged_product": charged[1],
        "aromatic_reactant": aromatic[0],
        "aromatic_product": aromatic[1],
    }

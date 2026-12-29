"""Equivariant network on atomic coordinates for reaction barriers (no bond graph).

Input per structure: elements and coordinates. An edge joins two atoms of the same molecule that
are closer than the cutoff; bonds, bond orders, charges and hybridisation are not given.

Encoder: PaiNN (Schuett, Unke and Gastegger, ICML 2021), written here in plain PyTorch so that the
locked environment needs no further package. One encoder is shared by reactant, product and, when
used, transition state (TS). It returns one invariant vector per atom.

Reaction vector, for the direction A -> B (same scheme as the ``mapped_difference`` model, which is
the 2D counterpart): atoms are aligned by map number and the vectors of A are subtracted,
    without TS:  h_B - h_A
    with TS:     (h_B - h_A, h_TS - h_A)
per atom; then one dense layer, a sum over the atoms divided by a constant, and a feed-forward
network. Every structure is encoded once and used for both directions, so the forward and the
reverse row of a reaction are always in the same batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

ELEMENTS = (1, 6, 7, 8)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def ragged_index(start: Tensor, count: Tensor) -> Tensor:
    """Concatenation of the ranges start[k] : start[k] + count[k]."""
    total = int(count.sum())
    shift = torch.repeat_interleave(start - (torch.cumsum(count, 0) - count), count)
    return torch.arange(total, device=start.device) + shift


@dataclass
class Batch:
    z: Tensor          # [S * A] element index, structures one after the other
    edge_i: Tensor     # receiving atom
    edge_j: Tensor     # sending atom
    vec: Tensor        # [E, 3] x_i - x_j
    rxn: Tensor        # [A] reaction of each atom (one structure's worth)
    n_rxn: int
    n_struct: int      # structures per reaction (2 or 3)


class GeometryStore:
    """Structures of many reactions with precomputed edges, kept on one device."""

    def __init__(self, z, start, structures: list[tuple[np.ndarray, np.ndarray]], cutoff: float,
                 device="cpu"):
        """``structures``: (coordinates [N, 3], molecule index [N]) per structure kind."""
        start = np.asarray(start)
        self.n = len(start) - 1
        to = lambda a, t: torch.as_tensor(np.asarray(a), dtype=t, device=device)  # noqa: E731
        self.z = to(np.searchsorted(ELEMENTS, z), torch.long)
        if not np.isin(z, ELEMENTS).all():
            raise ValueError("unknown element")
        self.a_start = to(start[:-1], torch.long)
        self.a_count = to(np.diff(start), torch.long)
        self.edges = []
        for xyz, frag in structures:
            i_all, j_all, count = [], [], []
            for a, b in zip(start[:-1], start[1:]):
                x, f = xyz[a:b].astype(np.float64), frag[a:b]
                d = np.linalg.norm(x[:, None] - x[None], axis=-1)
                ok = (d < cutoff) & (f[:, None] == f[None])
                np.fill_diagonal(ok, False)
                if (d[ok] < 0.3).any() or not np.isfinite(x).all():
                    raise ValueError("atoms on top of each other or missing coordinates")
                i, j = np.nonzero(ok)
                i_all.append(i)
                j_all.append(j)
                count.append(len(i))
            i, j = np.concatenate(i_all), np.concatenate(j_all)
            count = np.array(count)
            base = np.repeat(start[:-1], count)
            self.edges.append({
                "i": to(i, torch.long), "j": to(j, torch.long),  # numbered within the reaction
                "vec": to(xyz[base + i].astype(np.float64) - xyz[base + j], torch.float32),
                "start": to(np.cumsum(count) - count, torch.long), "count": to(count, torch.long)})

    def batch(self, idx: Tensor) -> Batch:
        count = self.a_count[idx]
        offset = torch.cumsum(count, 0) - count
        atoms = ragged_index(self.a_start[idx], count)
        n_atoms = len(atoms)
        ei, ej, vec = [], [], []
        for s, e in enumerate(self.edges):
            c = e["count"][idx]
            k = ragged_index(e["start"][idx], c)
            shift = torch.repeat_interleave(offset, c) + s * n_atoms
            ei.append(e["i"][k] + shift)
            ej.append(e["j"][k] + shift)
            vec.append(e["vec"][k])
        rxn = torch.repeat_interleave(torch.arange(len(idx), device=idx.device), count)
        return Batch(self.z[atoms].repeat(len(self.edges)), torch.cat(ei), torch.cat(ej),
                     torch.cat(vec), rxn, len(idx), len(self.edges))


# --------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------
class PaiNNLayer(nn.Module):
    """One message and one update block of PaiNN."""

    def __init__(self, dim: int, n_rbf: int):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 3 * dim))
        self.radial = nn.Linear(n_rbf, 3 * dim)
        self.mix = nn.Linear(dim, 2 * dim, bias=False)
        self.update = nn.Sequential(nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, 3 * dim))

    def forward(self, s, v, i, j, rbf, envelope, unit):
        a, b, c = (self.message(s)[j] * self.radial(rbf) * envelope).chunk(3, dim=-1)
        s = s + torch.zeros_like(s).index_add(0, i, a)
        dv = v[j] * b[:, None] + unit[:, :, None] * c[:, None]
        v = v + torch.zeros_like(v).index_add(0, i, dv)
        p, q = self.mix(v).chunk(2, dim=-1)
        norm = (q.square().sum(1) + 1e-8).sqrt()
        a, b, c = self.update(torch.cat([s, norm], -1)).chunk(3, dim=-1)
        return s + a + b * (p * q).sum(1), v + c[:, None] * p


class GeometryReactionModel(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_rbf: int, cutoff: float, use_ts: bool,
                 ffn_hidden_dim: int, aggregation_norm: float):
        super().__init__()
        self.dim, self.cutoff, self.use_ts = dim, float(cutoff), bool(use_ts)
        self.aggregation_norm = float(aggregation_norm)
        self.embedding = nn.Embedding(len(ELEMENTS), dim)
        self.layers = nn.ModuleList(PaiNNLayer(dim, n_rbf) for _ in range(n_layers))
        self.difference_layer = nn.Sequential(nn.Linear(dim * (2 if use_ts else 1), dim), nn.SiLU())
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_hidden_dim), nn.SiLU(),
                                 nn.Linear(ffn_hidden_dim, 1))
        self.register_buffer("freq", torch.arange(1, n_rbf + 1) * math.pi / self.cutoff,
                             persistent=False)

    def encode(self, b: Batch) -> Tensor:
        """Invariant atom vectors, shape [structures, atoms, dim]."""
        d = b.vec.norm(dim=1, keepdim=True)
        rbf = torch.sin(d * self.freq) / d
        envelope = 0.5 * (torch.cos(math.pi * d / self.cutoff) + 1.0)
        s = self.embedding(b.z)
        v = s.new_zeros(len(b.z), 3, self.dim)
        for layer in self.layers:
            s, v = layer(s, v, b.edge_i, b.edge_j, rbf, envelope, b.vec / d)
        return s.reshape(b.n_struct, -1, self.dim)

    def _read_out(self, diff: Tensor, b: Batch) -> Tensor:
        h = self.difference_layer(diff)
        out = h.new_zeros(b.n_rxn, self.dim).index_add(0, b.rxn, h) / self.aggregation_norm
        return self.ffn(out).squeeze(-1)

    def forward(self, b: Batch) -> Tensor:
        """Scaled barriers, shape [reactions, 2]: forward and reverse."""
        if b.n_struct != (3 if self.use_ts else 2):
            raise ValueError(f"model expects {3 if self.use_ts else 2} structures per reaction, "
                             f"got {b.n_struct}")
        h = self.encode(b)
        r, p = h[0], h[1]
        fwd, rev = p - r, r - p
        if self.use_ts:
            fwd, rev = torch.cat([fwd, h[2] - r], -1), torch.cat([rev, h[2] - p], -1)
        return torch.stack([self._read_out(fwd, b), self._read_out(rev, b)], dim=1)


__all__ = ["Batch", "ELEMENTS", "GeometryReactionModel", "GeometryStore", "ragged_index"]

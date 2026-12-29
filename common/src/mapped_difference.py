"""Mapped-difference model: two graphs encoded separately, compared atom by atom.

The reactant side and the product side are encoded by one shared message-passing network, as in
the ``two_graph`` representation, but the atom-map numbers are kept: the atoms of both graphs
are put in the order of their map numbers, so row ``i`` of the two atom-embedding matrices
belongs to the same atom. The model then

1. subtracts the reactant embedding of every atom from its product embedding,
2. passes every difference vector through the same dense layer (linear + ReLU),
3. aggregates the resulting vectors over the atoms of the reaction (Chemprop's aggregation), and
4. feeds the reaction vector to the usual feed-forward network.

This follows the dual-network model of Grambow, Pattanaik and Green (J. Phys. Chem. Lett. 11,
2992 (2020)): atomic difference fingerprints, each passed through the same network and then
aggregated. Without step 2 the atom mapping would have no effect, because a sum over atoms of
differences equals the difference of the two sums.

Compared with the CGR, the model gets the same information (both graphs and the atom mapping)
but combines the two sides only after message passing; compared with ``two_graph`` it has the
same encoder and adds the atom mapping.
"""

from __future__ import annotations

from typing import Iterable

from torch import Tensor, nn

from chemprop.data import BatchMolGraph
from chemprop.models import MulticomponentMPNN


class MappedDifferenceMPNN(MulticomponentMPNN):
    """Multicomponent model whose reaction vector is built from atom-wise embedding differences."""

    def __init__(self, message_passing, agg, predictor, *args, **kwargs):
        super().__init__(message_passing, agg, predictor, *args, **kwargs)
        blocks = self.message_passing.blocks
        if len(blocks) != 2 or blocks[0] is not blocks[1]:
            raise ValueError("the mapped-difference model needs one shared encoder for two inputs")
        d_h = blocks[0].output_dim
        self.difference_layer = nn.Sequential(nn.Linear(d_h, d_h), nn.ReLU())

    def fingerprint(self, bmgs: Iterable[BatchMolGraph], V_ds=None, X_d: Tensor | None = None) -> Tensor:
        bmg_r, bmg_p = bmgs
        H_r, H_p = self.message_passing(bmgs, V_ds)
        if H_r.shape != H_p.shape or not (bmg_r.batch == bmg_p.batch).all():
            raise ValueError("reactant and product graphs do not have the same atoms per reaction")
        H = self.agg(self.difference_layer(H_p - H_r), bmg_r.batch)
        if X_d is not None:
            raise ValueError("extra descriptors are not supported by the mapped-difference model")
        return self.bn(H)


def build_mapped_difference_model(args, train_dset, output_transform, input_transforms):
    """Build the model with the settings of the Chemprop CLI namespace ``args``.

    The shared encoder and the aggregation are those that ``chemprop.cli.train.build_model``
    builds for a two-molecule input; only the reaction vector (300 instead of 600 numbers) and
    therefore the input size of the feed-forward network differ.
    """
    from chemprop.cli.train import build_model
    from chemprop.nn import RegressionFFN

    if args.task_type != "regression" or args.loss_function is not None or args.metrics is not None:
        raise ValueError("the mapped-difference model supports the default regression set-up only")
    base = build_model(args, train_dset, output_transform, input_transforms)
    template = base.predictor
    d_h = base.message_passing.blocks[0].output_dim
    predictor = RegressionFFN(
        n_tasks=template.n_tasks,
        input_dim=d_h,
        hidden_dim=args.ffn_hidden_dim,
        n_layers=args.ffn_num_layers,
        dropout=args.dropout,
        activation=template.hparams["activation"],
        output_transform=output_transform,
    )
    return MappedDifferenceMPNN(
        base.message_passing, base.agg, predictor, args.batch_norm, None, args.warmup_epochs,
        args.init_lr, args.max_lr, args.final_lr, X_d_transform=base.X_d_transform,
    )

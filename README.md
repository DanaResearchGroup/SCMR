# SCMR: Small Chemistry Model Representation

SCMR is research code for comparing representations of chemical reactions for the prediction of
reaction barrier heights.

The first component is a baseline: a reproduction of a Chemprop condensed-graph-of-reaction (CGR)
model on the RDB7 dataset of gas-phase reaction barriers, followed by a test of how its error grows
on reaction families that were never seen during training (leave-one-family-out). See
[`baseline/README.md`](baseline/README.md) for set-up, commands and status.

Licence: MIT (see `LICENSE`).

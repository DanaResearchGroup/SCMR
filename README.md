# SCMR: Small Chemistry Model Representation

SCMR is research code for comparing representations of chemical reactions for the prediction of
reaction barrier heights.

The first component is a baseline: a reproduction of a Chemprop condensed-graph-of-reaction (CGR)
model on the RDB7 dataset of gas-phase reaction barriers, followed by a test of how its error grows
on reaction families that were never seen during training (leave-one-family-out). See
[`baseline/README.md`](baseline/README.md) for the test design, commands and status.

## Layout

```
common/      data preparation, frozen split files, training and evaluation code, environment;
             shared by every experiment (see common/README.md for set-up)
baseline/    the Chemprop CGR baseline: configs, runs, analysis, results, and its side studies
             (diagnostics/, pretrain/)
representations/   separate-graph, atom-mapped difference and fingerprint inputs compared with
             the CGR on the same data and splits
```

Each experiment has its own folder with its configs, run folders, analysis and results, and uses
the data, splits and code of `common/`, so that results of different experiments are comparable.

Licence: MIT (see `LICENSE`).

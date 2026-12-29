# DFT pretraining check: results

Written by hand on 2026-12-28, after all runs had finished. Design and reading rules, fixed before
the runs: [README.md](README.md). Every number is taken from the generated tables in
[results/TABLES.md](results/TABLES.md) (`collect_results.py`, 305 of 305 expected runs usable).
Values are test MAE in kcal/mol against the CCSD(T)-F12a barrier, both directions, mean ± sample
s.d. over splits or seeds; differences are with minus without pretraining, paired by split.

## Answers

1. **Pretraining that holds the test reactions out does not explain the gap to the published
   5.07.** The scaffold MAE falls from 8.04 to 7.60; the criterion of 5.57 is not met. The gap is
   explained by the split definition (8.04 to 5.97 on scaffold splits of atom-mapped reactants)
   together with pretraining on tables that are split separately (5.97 to 4.75), see the addendum
   of [../diagnostics/REPORT.md](../diagnostics/REPORT.md).
2. **Pretraining does not narrow the error on unseen reaction types.** Leave one type out, pooled
   over reactions, three seeds: 11.08 without and 10.98 with strict pretraining, a difference of
   -0.09 ± 0.20 against the 0.5 required by the rule.

## Scaffold splits (five splits)

| pretraining | MAE | paired difference | splits lower | at most 5.57 | helps materially |
|---|---|---|---|---|---|
| none | 8.04 ± 0.59 | | | no | |
| strict (test reactions held out of both DFT stages) | 7.60 ± 0.48 | -0.45 ± 0.15 | 5 of 5 | no | no |
| alldft (DFT barriers of all reactions, test ones included) | 3.10 ± 0.16 | -4.94 ± 0.50 | 5 of 5 | yes | yes |
| strict, stage 3 with the default learning rates (two splits) | 7.34 | -0.50 | 2 of 2 | not available | not available |

- By the reading rule of the design this is the case "strict above 5.57 and alldft at most 5.57":
  the published level is reached only when the DFT barriers of the test reactions are part of
  pretraining. The alldft value overshoots it (3.10 against 5.07), so neither variant lands on the
  published number.
- The strict gain is consistent (all five splits) and small. It is below the 0.5 set beforehand as
  material, and close to the expectation written down beforehand at its upper end (6 to 7 was
  guessed; 7.60 was found).
- The alldft value is not a result about generalisation. On the same test rows the raw ωB97X-D3
  barrier is within 3.90 ± 0.28 of the coupled-cluster barrier, and within 2.69 ± 0.20 after a
  linear fit on the training rows. A model that has seen the ωB97X-D3 barrier of a test reaction
  mostly has to reproduce it.
- The learning rate of the last stage is not the reason for the small strict gain: with the
  default rates the two splits that were run give 6.77 and 7.90 against 7.09 and 7.95.
- In the fine-tuning stages the checkpoint of lowest validation loss comes very early (epochs 0 to
  11 of 50 on the scaffold splits): the model starts close to its best and then fits the training
  reactions.

## Leave one type out (23 types, three seeds, 69 chains)

| rows | none | strict | paired difference |
|---|---|---|---|
| all, pooled over reactions | 11.08 ± 0.08 | 10.98 ± 0.19 | -0.09 ± 0.20 |
| all, averaged over types | 11.39 ± 0.10 | 11.29 ± 0.20 | -0.10 ± 0.29 |
| forward direction, pooled | 10.87 ± 0.26 | 10.93 ± 0.36 | +0.06 ± 0.22 |
| reverse direction, pooled | 11.28 ± 0.14 | 11.04 ± 0.20 | -0.24 ± 0.19 |

- Per seed the pooled difference is +0.03, +0.01 and -0.33; the type is predicted better with
  pretraining for 15, 11 and 15 of the 23 types. The rule (more than 0.5 lower) is not met and the
  mean difference is smaller than its spread over seeds.
- Per type the mean difference ranges from -1.72 ± 0.88 (T09) and -1.35 ± 0.33 (T06) to
  +1.81 ± 0.93 (T21). As fixed in the design, single types are not interpreted: three seeds per
  type and an s.d. of the same size as most differences.
- The result agrees with the expectation written down beforehand: the held-out type is absent
  from every level of theory, so the DFT stages bring no example of it. The B97-D3 stage alone
  shows the same difficulty at its own level: on the held-out B97-D3 reactions its MAE, averaged
  over types and seeds, is 11.49 (7.9 to 18.4 per type), against 11.39 for the coupled-cluster
  model without pretraining on its held-out types (correlation over the 23 types 0.91), while its
  validation MAE is 4.4 to 5.3 (table (b) of the generated tables).
- For comparison, the raw ωB97X-D3 barrier of the held-out reactions is within 3.29 of the
  coupled-cluster barrier (2.69 after a linear fit). The cheaper level of theory carries the
  information; a model trained on other reaction types does not transfer it.

### Test reactions with and without a B97-D3 match

| test reactions | test rows | none | strict | paired difference |
|---|---|---|---|---|
| with a B97-D3 match | 18,896 | 11.04 ± 0.06 | 10.99 ± 0.20 | -0.05 ± 0.20 |
| without a B97-D3 match | 2,352 | 11.41 ± 0.18 | 10.93 ± 0.09 | -0.48 ± 0.23 |

The small gain sits in the reactions without a B97-D3 match (lower in all three seeds). This is the
group named in the amendment of the design as a possible residual leak: when B97-D3 assigned the
same transition state to another product, that reaction stays in stage 1 under another type. The
breakdown cannot tell such a leak from a real gain, and the group is 11 % of the test rows. For the
reactions where the hold-out is certain, the difference is -0.05 ± 0.20.

On the scaffold splits the picture is the other way round and noisier: -0.47 ± 0.13 with a match and
-0.30 ± 0.71 without.

## What this means for the baseline

- The headline numbers of the baseline (random 5.37, scaffold 8.04, leave one type out 11.08) need
  no pretraining caveat: adding the two DFT levels the way the paper describes, without showing the
  model the test reactions, moves them by 0.45 and 0.09.
- The 2.06-fold error on unseen reaction types is not narrowed by more data of the same reaction
  types at a cheaper level of theory. What is missing is the type, not the level.
- A lower level of theory for the test reaction itself would help a great deal (alldft; raw
  ωB97X-D3 within about 3.3 to 3.9), but that is a different task (correcting a DFT barrier, as in
  delta learning) and needs a transition-state calculation for every new reaction.

## Limits

- One recipe: 50 epochs per stage, fine-tuning rates ten times lower, all weights trained. The
  paper's settings for its "Default" row are not published; other recipes (frozen encoder, longer
  pretraining, joint multi-task training on the three levels) were not tried.
- The ωB97X-D3 table holds exactly the reactions of the coupled-cluster table, so in the strict
  variant it adds a second label and no new reaction; only B97-D3 adds reactions (about 4,700 to
  5,700 after the hold-out). The check therefore says little about pretraining on a much larger or
  more diverse set.
- Three seeds for leave one type out, five splits for scaffold; the learning-rate check has two
  splits.
- The matching of B97-D3 reactions to coupled-cluster reactions is by connectivity; see the
  residual-leak note above.
- Reverse barriers are derived from the forward barrier and the reaction enthalpy, as in the
  baseline.

## Runs

305 runs in total with the references: 15 + 7 + 2 scaffold runs of this check, 207 stage runs of the
69 leave-one-type-out chains, and the 5 + 69 runs without pretraining of the baseline. All stage
runs of the leave-one-type-out set record a clean tree. Two chains (`loto_T08_seed0` from stage 2,
`loto_T09_seed0` from stage 1) were killed by the machine for lack of memory on 27 December, when
too many training processes were started at once, and were rerun on 28 December with the same
command and `--retry-failed`, with two threads per run instead of one; their folders hold the rerun. Details in [../LOG.md](../LOG.md).

Hand-written on 2026-12-29 from the tables above. Every number is copied from them or is a
difference of two of them; MAE in kcal/mol. The rule that gives the verdicts was fixed before
the runs (`representations/README.md`).

### What was run

Three new models on the frozen split files of the baseline, 91 runs each (5 random, 5 scaffold,
12 left-out-family, 69 left-out-type), 50 epochs, default settings, no tuning. All 273 runs
completed, none failed, and every run folder records a clean code state.

### Verdicts of the rule

| pair | unseen types (rule 1) | gap (rules 2, 3) | in distribution (rule 5) |
|---|---|---|---|
| two graphs against CGR | worse: 14.91 against 11.08, higher on 22 of 23 types, p = 2.38e-06 | smaller (1.50 against 2.06), a consequence of the larger in-distribution error | worse: 9.94 against 5.37 |
| mapped difference against CGR | worse: 13.27 against 11.08, higher on 18 of 23 types, p = 4.03e-05 | smaller (1.88 against 2.06), a consequence of the larger in-distribution error | worse: 7.04 against 5.37 |
| mapped difference against two graphs | better: 13.27 against 14.91, lower on 19 of 23 types, p = 0.00214 | larger (1.88 against 1.50) | better: 7.04 against 9.94 |

Rule 7, in distribution and on unseen types alike: the mapped difference model is better than
two graphs and worse than the CGR, so **both the atom mapping and combining the two sides
before message passing contribute**.

### What this says

1. **The order of the models is the same in every regime**: CGR, mapped difference, two graphs,
   fingerprint (random 5.37 / 7.04 / 9.94 / 12.58; scaffold 8.04 / 9.63 / 12.12 / 16.01;
   left-out family 11.00 / 12.51 / 15.46 / 17.16; left-out type 11.08 / 13.27 / 14.91 / 17.86).
   No input tested here predicts unseen reaction types better than the CGR.
2. **A smaller ratio is not better generalisation here.** The ratio of left-out-type to random
   error falls as the model gets worse in distribution (CGR 2.06, mapped difference 1.88, two
   graphs 1.50, fingerprint 1.42). In absolute terms every model loses a similar amount when the
   reaction type is new: 5.71 (CGR), 6.23 (mapped difference), 4.97 (two graphs), 5.28
   (fingerprint). The penalty for unseen types is therefore not specific to the CGR input; it is
   about the same number of kcal/mol on top of whatever the model reaches in distribution.
3. **How much each ingredient gives.** Going from two graphs to the mapped difference model
   (same encoder, atoms aligned by the mapping, difference taken per atom) removes 2.90 of the
   4.57 that separate two graphs from the CGR in distribution, and 1.64 of the 3.83 on unseen
   types. The rest, 1.67 in distribution and 2.19 on unseen types, is what the CGR gains by
   marking the changed bonds in the graph before message passing. The mapping helps less, in
   share, when the reaction type is new.
4. **The mapped difference model fits the training set like the CGR but generalises worse.**
   Median final training loss 0.0088 against 0.0075 on random splits; median best validation
   loss 0.097 against 0.074. The two-graph model does not reach that fit in 50 epochs (0.070),
   although it can memorise 50 reactions (training MAE 0.02 in the sanity run; 0.00001 for the
   mapped difference model), so its error is not a pipeline fault. For all models the best
   validation loss is within 6 % of the validation loss 10 epochs before the end (ratio 0.94 to
   1.00), so a few more epochs with this schedule would not be expected to change the order. A
   longer schedule was not tried.

### Per reaction type (descriptive)

- Mapped difference against CGR: lower on 5 types (T10 -0.55, T11 -0.41, T07 -0.41, T21 -0.06,
  T19 -0.01), all within the seed-to-seed spread. Much higher on T03 (17.69 against 8.23), T16
  (15.11 against 9.15), T23 (14.71 against 8.75), T09 (18.19 against 13.48) and T06 (16.11
  against 12.98). T20 is unstable over seeds for this model (17.89 ± 4.41).
- Two graphs against CGR: lower only on T11 (16.52 against 18.85), the type on which the CGR is
  worst; about equal on T20 (14.19 against 14.10). Largest excess on T23 (+11.75), T22 (+10.81),
  T16 (+9.00) and T09 (+8.38).
- Mapped difference against two graphs: higher on 4 types (T20 +3.70, T03 +2.79, T11 +1.91,
  T12 +0.37). T03 is the one large type (917 reactions) where the atom-mapped model is clearly
  worse than the model without the mapping.
- T11 and T20 (`XX:b1f1`, `XX:b1f1c1`: one heavy-atom bond broken and one formed, nothing at
  hydrogen) are the two types on which two graphs is as good as the CGR or better. The type key
  does not explain this in an obvious way: T04 (`XX:b1f1c2`) breaks and forms the same kind of
  bonds and shows no such effect (15.51 against 12.08). It is an observation, not a result.

### Left-out families (descriptive, 4 families)

The same order as for types: 11.00 (CGR), 12.51 (mapped difference), 15.46 (two graphs), 17.16
(fingerprint), pooled over reactions. The mapped difference model is close to the CGR on
Retroene (14.86 against 14.57) and Singlet_Carbene_Intra_Disproportionation (11.61 against
10.72). The exception is 1,3_Insertion_ROR, where it is the worst graph model (13.75; CGR
10.94, two graphs 11.25) and where the mean barrier of the training set (9.79) beats every
model.

### Do the models fail on the same reactions? (descriptive)

Errors of the mapped difference model and the CGR are correlated (0.50 to 0.61) but not
identical. The mean of the two predictions has an MAE of 5.35 on random splits (CGR alone
5.37), 7.83 on scaffold splits (8.04), 10.58 on left-out families (11.00) and 10.94 on left-out
types (11.08). The gain is below the 0.5 kcal/mol tolerance in every regime; an average of two
CGR models was not run, so nothing here shows that the second input adds information beyond
what a second seed would.

### Limits

- Left-out types are defined by the bond changes that the CGR marks in its input, so the test
  may be the harder one for the CGR. It is still the best model on 18 of 23 types against the
  mapped difference model and on 22 of 23 against two graphs.
- One architecture per idea, default settings, one training budget, single models. In
  particular `mapped_difference` is one way of using the mapping after message passing; other
  ways (attention between the two sides, differences at every message-passing step) were not
  tried.
- The mapping in RDB7 comes with the data and is correct by construction. A model that needs it
  cannot be used on reactions without a reliable mapping; the two-graph and fingerprint models
  can. How the mapped models degrade with a wrong mapping was not measured.
- 23 types of very different size (110 to 1,935 reactions), 3 seeds per fold; the four RMG
  families cover 1,311 reactions only.

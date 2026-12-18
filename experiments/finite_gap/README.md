# Finite-gap calculations

This directory accompanies Appendix L.1 and Table 3. It uses the frozen
mixture parameters and the saved main counts in the scaling experiment.

From the supplement root, run the following command.

```text
python experiments/finite_gap/reproduce.py --output ../recomputed_finite_gap
```

The population score moments use the normal positive-part formulas and
are checked by direct quadrature. The variance proxy divides the sum of
the two candidate score variances by the squared population ES gap.
The ES-level sensitivity holds the mixture parameters fixed and uses
the population ES gap at each level.

The 90% PCS target budgets come from weighted isotonic fitting and
interpolation on the log-budget scale. Table 3 rounds the implied sample
size per model up to an even integer and reports the expected number of
remote-component observations in each evaluation fold.

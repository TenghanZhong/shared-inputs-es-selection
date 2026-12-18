# Shared Inputs and Expected Shortfall Model Selection

Companion materials for **When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation**, accepted at ICLR 2027.

Tenghan Zhong, University of Southern California.

## Contents

- `main.tex`, `main.bbl`, conference style, and `figures/`: manuscript sources, including the SPX case study.
- `experiments/finite_gap/`: population RU-score moment calculations, quadrature checks, ES-level sensitivity, and stored results.
- `experiments/scaling_separation/`: the fixed budget plan, aggregate counts, and inference module used by the finite-gap calculation.
- `experiments/spx_hedging/`: SPX panel construction, selection code, tests, aggregate results, and a budget-regret figure.
- `figures/data/evaluation_without_replacement.csv`: archived medical and language-model finite-population results.
- [Reproduction map](docs/reproduction_map.md): commands, coverage, and data requirements.

## Build the paper

```text
pdflatex main.tex
pdflatex main.tex
```

The bibliography is supplied in `main.bbl`; BibTeX is not needed for this source bundle.

## Reproduce the finite-gap diagnostic

Install the dependencies in `experiments/scaling_separation/requirements.txt`, then run from the repository root:

```text
python experiments/finite_gap/reproduce.py --output recomputed_finite_gap
```

This recomputes population moments and diagnostics from the saved scaling counts. It does not regenerate the original selection simulations.

## Check the SPX aggregate results

Install the dependencies in `experiments/spx_hedging/requirements.txt`, then run:

```text
python experiments/spx_hedging/check_aggregates.py
```

Rebuilding the SPX panel requires an authorized OptionMetrics data installation. Raw quotes, contract-level records, and the date-by-rule loss matrix are not redistributed here. The public files contain code, simulation choices, and aggregate results.

This repository is a selected companion release, not a mirror of the complete review-stage supplement. The original submission is at https://openreview.net/forum?id=X16MrjIOW8.

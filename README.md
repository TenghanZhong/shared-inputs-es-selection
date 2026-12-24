# Shared Inputs and Expected Shortfall Model Selection

Code and aggregate results for [**When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation**](https://openreview.net/forum?id=X16MrjIOW8), accepted at ICLR 2027. The paper is available on [arXiv](https://arxiv.org/abs/2612.30107) and [Hugging Face](https://huggingface.co/papers/2612.30107).

Tenghan Zhong, University of Southern California.

![At equal cost, sharing inputs raised the chance of selecting the model with the lowest Expected Shortfall from 14% to 83% on medical claims, 70% to 92% on ARC-Challenge, and 81% to 83% on MMLU-Pro.](figures/overview.gif)

## Contents

- [Finite-gap diagnostics](experiments/finite_gap/) include population score moments, quadrature checks, and sensitivity to the expected shortfall (ES) level.
- [Scaling inputs](experiments/scaling_separation/) include the fixed budget plan, aggregate counts, and inference module used by the finite-gap calculation.
- [SPX hedge selection](experiments/spx_hedging/) includes panel construction, selection code, tests, aggregate results, and a budget-regret plot.
- [Medical and language-model results](figures/data/evaluation_without_replacement.csv) cover sampling without replacement. The medical claims example in the animation uses sampling with replacement ([Table 1](https://arxiv.org/pdf/2612.30107#page=8)).

See the [reproduction map](docs/reproduction_map.md) for data requirements and the scope of each check. Use separate Python environments for the two experiments because they require different NumPy versions.

## Reproduce the finite-gap diagnostic

Run these commands from the repository root.

```text
python -m pip install -r experiments/scaling_separation/requirements.txt
python experiments/finite_gap/reproduce.py --output recomputed_finite_gap
```

This recomputes population moments and diagnostics from the saved scaling counts. It does not regenerate the original selection simulations.

## Check the SPX aggregate results

In the SPX environment, run these commands from the repository root.

```text
python -m pip install -r experiments/spx_hedging/requirements.txt
python experiments/spx_hedging/check_aggregates.py
```

Rebuilding the SPX panel requires an authorized OptionMetrics data installation. Raw quotes, contract-level records, and the date-by-rule loss matrix are not redistributed here. The public files contain code, simulation choices, and aggregate results.

The [SPX instructions](experiments/spx_hedging/README.md) cover the unit tests and the steps for rebuilding the panel with licensed inputs.

## License

The contents of this repository are released under the [MIT License](LICENSE).

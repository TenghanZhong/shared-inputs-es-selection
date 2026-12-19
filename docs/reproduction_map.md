# Reproduction map

| Material | Entry point | What can be checked |
| --- | --- | --- |
| Finite-gap diagnostic | `experiments/finite_gap/reproduce.py` | Population moments, variance-proxy slopes, ES-level sensitivity, and expected rare counts |
| Scaling inputs used by that diagnostic | `experiments/scaling_separation/configs/main.json`, `results/main/counts.csv`, `src/inference.py` | Fixed design, saved counts, and their conversion to target budgets |
| SPX selection results | `experiments/spx_hedging/check_aggregates.py` | All four primary budget comparisons and paired bootstrap intervals from saved simulation choices |
| SPX panel reconstruction | `experiments/spx_hedging/run_spx.py` | Full experiment with authorized local OptionMetrics inputs |
| Medical and LLM sampling without replacement | `figures/data/evaluation_without_replacement.csv` | The archived aggregate budget and tolerance results |

Appendix Q of the [paper](https://openreview.net/forum?id=X16MrjIOW8) describes the SPX methods and sensitivity checks. The [SPX README](../experiments/spx_hedging/README.md) specifies the input layout and commands. No OptionMetrics quotes or contract-level panels are included in this repository.

References in the paper to the supplement and its directory names refer to the review-stage submission archive. This public repository uses a smaller layout. Medical and LLM data reconstruction and the complete original simulation archives are not part of this selected release.

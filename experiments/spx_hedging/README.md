# SPX one-day hedge selection

Five fixed delta multipliers, `[0.8, 0.9, 1.0, 1.1, 1.2]`, hedge the same short call on each starting date. Both protocols select by empirical 0.95-ES and use the same number of rule-date loss records. Dates are shared across rules or sampled independently, without replacement.

The saved main panel has 1,925 starting dates. At 2,000 evaluations, mean ES selection regret is 2.171149 bp under independent sampling and 0.869738 bp under synchronized sampling. The paired reduction is 1.301411 bp, with a 95% interval of [1.231000, 1.379355], conditional on the historical panel.

## Verify the published aggregates

With the versions in `requirements.txt` installed, run from this directory:

```text
python -m unittest -v test_spx
python check_aggregates.py
```

The aggregate check uses saved Monte Carlo choices and full-panel ES values. It verifies the four primary budget comparisons and bootstrap intervals without requiring raw market records.

## Rebuild from licensed inputs

Supply a local OptionMetrics Parquet directory containing `security_prices.parquet` and annual `data_YYYY.parquet` files for 2013 through 2025. The column conventions and filters are implemented in `panel.py`. In this directory, run:

```text
python run_spx.py --data-dir PATH_TO_OPTIONMETRICS --output NEW_RESULTS_DIRECTORY
python verify_spx.py --data-dir PATH_TO_OPTIONMETRICS --results NEW_RESULTS_DIRECTORY
```

Use a new output directory. The runner records fingerprints for the inputs, code, and generated results. The verifier checks those fingerprints, selected raw contracts, and the main simulated choices. Reconstructing the historical panel and auditing raw contracts require the licensed inputs; the aggregate-only check does not perform those steps.

## Results and interpretation

`results/budget_results.csv` includes the four budgets, early/late periods, stricter quote filters, costs, and 31 quarter omissions. `results/rule_risks.csv` records each setting's full-panel ES targets. `results/budget_regret.pdf` plots the primary comparisons. Other files record paired RU-score diagnostics, tail weights, and coverage counts.

Losses are in basis points of initial index notional. The main calculation uses midquotes and omits financing, dividends, and transaction costs. The cost sensitivity uses the entry bid and exit ask plus an assumed two-basis-point hedge cost on each side. Intervals quantify simulation uncertainty conditional on the panel, not uncertainty about future markets.

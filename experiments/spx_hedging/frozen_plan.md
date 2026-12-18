# SPX experimental design

The numerical settings are recorded in `protocol.json`. This public summary omits local installation paths.

- Development period: 2013--2017. Main test period: 2018 through August 2025.
- One European, PM-settled SPX call per starting date, selected from entry information by distance to 30 days to expiry, absolute log moneyness, relative spread, and contract identifier.
- Entry eligibility: 20--40 days to expiry, absolute log moneyness at most 0.02, positive IV, delta in (0, 1], bid at least 0.10, and relative spread at most 30%.
- Exit eligibility: the same contract at the next trading-session mark, bid at least 0.05, relative spread at most 50%, and unchanged strike and expiry.
- Five delta multipliers: 0.8, 0.9, 1.0, 1.1, 1.2. All hedge the same short call.
- Loss: option midquote increase minus the delta hedge gain, divided by the entry index level and multiplied by 10,000.
- Selection: empirical 0.95-ES with fractional boundary weights and a fixed tie order.
- Sampling: uniform without replacement, shared or independent across rules. Both protocols use 5n records, with n in [100, 200, 400, 800]. Primary n: 400.
- Main repetitions: 10,000. Sensitivity repetitions: 5,000. Paired bootstrap resamples: 2,000. Seed: 20261108.
- Regret: selected rule's full-panel ES minus the smallest full-panel ES in the same setting.
- Sensitivities: early and late periods, 10% quote spreads, bid-to-ask option marks with hedge costs, and omission of each quarter's episodes. Recompute full-panel targets for every setting.

The archived preflight counts are in `frozen_preflight.json`; the runner checks them before selection analysis.

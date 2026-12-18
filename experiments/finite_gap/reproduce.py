"""Compute the finite-gap variance proxy and remote-component counts in Table 3."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

SCALING = Path(__file__).resolve().parents[1] / "scaling_separation"
sys.path.insert(0, str(SCALING))
from src.inference import analyze_counts


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def moments(s, mixture_mass, shift, alpha):
    tau = 1 - alpha
    location = 4 * s - shift
    def survival(q):
        return (1 - mixture_mass) * norm.sf(q) + mixture_mass * norm.cdf((location - q) / s)
    q = brentq(lambda q: survival(q) - tau, -12, location + 12 * s, xtol=5e-15)
    def component(mu, sigma):
        d = (mu - q) / sigma
        first = sigma * (norm.pdf(d) + d * norm.cdf(d))
        second = sigma**2 * ((1 + d*d) * norm.cdf(d) + d * norm.pdf(d))
        return first, second
    c1, c2 = component(0.0, 1.0)
    r1, r2 = component(location, s)
    first = (1 - mixture_mass) * c1 + mixture_mass * r1
    second = (1 - mixture_mass) * c2 + mixture_mass * r2
    # Direct integration in positive excess, separately for each normal.
    def integrated(mu, sigma, power):
        offset = (q - mu) / sigma
        return sigma**power * quad(lambda u: u**power * norm.pdf(u + offset), 0, np.inf,
                                  epsabs=2e-12, epsrel=2e-12)[0]
    errors = []
    for power, analytic in ((1, first), (2, second)):
        numerical = ((1 - mixture_mass) * integrated(0.0, 1.0, power)
                     + mixture_mass * integrated(location, s, power))
        errors.append(abs(numerical - analytic) / abs(analytic))
    return dict(q=q, es=q + first / tau, first=first, second=second,
                variance=(second - first**2) / tau**2, residual=survival(q)-tau,
                quadrature_relative_error=max(errors),
                positive_remote_probability=float(norm.cdf((location - q) / s)))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((SCALING / "configs/main.json").read_text(encoding="utf-8"))
    counts = pd.read_csv(SCALING / "results/main/counts.csv")
    expected = {
        (cell["experiment"], cell["gap"], cell["n"]): cell["replications"]
        for cell in plan["cells"]
    }
    observed = {
        (row.experiment, row.target_gap, row.n): row.replications_completed
        for row in counts.itertuples()
    }
    if len(counts) != len(expected) or observed != expected:
        raise ValueError("The saved counts do not match the frozen budget grid.")
    _, crossings, budget_slopes = analyze_counts(
        counts, targets=(0.90,), windows=plan["windows"],
        family_alpha=plan["familywise_alpha"],
    )
    budgets = {
        row["target_gap"]: row["estimate"] for row in crossings
        if row["experiment"] == "ind" and row["status"] == "BRACKETED"
    }
    observed_slopes = {
        row["window"]: row["ind"]["point"] for row in budget_slopes
        if row["method"] == "interpolated" and row["status"] == "BRACKETED"
    }

    gaps = plan["windows"]["full"]
    cells = {gap: next(cell for cell in plan["cells"]
                       if cell["experiment"] == "ind" and cell["gap"] == gap)
             for gap in gaps}
    population, sensitivity, comparisons, remote_counts = [], [], [], []
    for alpha in (0.90, 0.95, 0.975, 0.99):
        by_gap = {}
        for gap, cell in cells.items():
            family, certificate = cell["family"], cell["certificate"]
            scale, mass = family["L"], certificate["pi"]
            ordinary = moments(scale, mass, 0.0, alpha)
            best = moments(scale, mass, certificate["b"], alpha)
            actual_gap = ordinary["es"] - best["es"]
            if actual_gap <= 0 or (alpha == 0.95 and not math.isclose(
                    gap, actual_gap, rel_tol=2e-9, abs_tol=2e-11)):
                raise ValueError("The population ES gap does not match the design.")
            error = max(ordinary["quadrature_relative_error"], best["quadrature_relative_error"])
            if error > 1e-10 or max(abs(ordinary["residual"]), abs(best["residual"])) > 1e-12:
                raise ValueError("Population moment check failed.")
            row = dict(alpha=alpha, original_gap_label=gap, s=scale, pi=mass,
                       q_ordinary=ordinary["q"], q_best=best["q"], actual_gap=actual_gap,
                       variance_ordinary=ordinary["variance"], variance_best=best["variance"],
                       variance_proxy=(ordinary["variance"] + best["variance"]) / actual_gap**2)
            by_gap[gap] = row
            population.append(row)

            if alpha == 0.95:
                budget = budgets[gap]
                fold_size = math.ceil(budget / (2 * (family["K"] + 1)))
                remote_counts.append(dict(
                    gap=gap, s=scale, pi=mass, N90=budget, fold_size=fold_size,
                    expected_rare_rounded=fold_size * mass,
                    log10_probability_empty_rounded_fold=fold_size * math.log1p(-mass) / math.log(10),
                ))

        for window, window_gaps in plan["windows"].items():
            rows = [by_gap[gap] for gap in window_gaps]
            x = -np.log([row["actual_gap"] for row in rows])
            y = np.log([row["variance_proxy"] for row in rows])
            slope = float(np.polyfit(x, y, 1)[0])
            sensitivity.append(dict(alpha=alpha, window=window, proxy_slope=slope))
            if alpha == 0.95:
                comparisons.append(dict(window=window, observed_independent_slope=observed_slopes[window],
                                        population_variance_proxy_slope=slope))

    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("population_moments.csv", population),
        ("alpha_slopes.csv", sensitivity),
        ("slope_comparison.csv", comparisons),
        ("target_budget_counts.csv", remote_counts),
    ):
        write_csv(args.output / name, rows)


if __name__ == "__main__":
    main()

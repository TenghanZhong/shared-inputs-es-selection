"""Run the frozen SPX hedge-selection experiment from local OptionMetrics files."""
import argparse
import csv
from datetime import date
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import platform
import time

import exchange_calendars
import matplotlib
import numpy as np
import polars as pl

from panel import build_calendar, loss_matrices, pair_episodes, read_calls, source_paths, validate_accounting
from selection import pair_diagnostics, population_risk, simulate, summarize_choices


ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**20), b""):
            digest.update(chunk)
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def validate_protocol(cfg):
    a = cfg["multipliers"]
    ns = cfg["budgets_per_rule"]
    tail = 1 - Fraction(cfg["es_level"])
    if not 0 < tail < 1 or len(a) < 2 or any(not np.isfinite(x) or x <= 0 for x in a):
        raise ValueError("Expected positive multipliers and an ES level in (0,1)")
    if a != sorted(set(a)) or cfg["anchor_multiplier"] not in a:
        raise ValueError("Multipliers must be distinct and ordered, with a valid anchor")
    if ns != sorted(set(ns)) or not ns or ns[0] <= 0 or cfg["primary_n"] not in ns:
        raise ValueError("Budgets must be positive, distinct, and contain the primary budget")
    if cfg["hedge_cost_per_side_bp"] < 0:
        raise ValueError("The hedge-cost sensitivity requires nonnegative costs")
    return tail, a.index(cfg["anchor_multiplier"])


def segment(episodes, start, last_mark):
    return (episodes["date"] >= start) & (episodes["next_date"] <= last_mark)


def strict_quotes(episodes, threshold):
    return (episodes["entry_spread"] <= threshold) & (episodes["exit_spread"] <= threshold)


def date_quarter(d):
    return f"{d.year}Q{(d.month - 1) // 3 + 1}"


def verify_preflight(development, test, cfg, audit):
    split = date.fromisoformat(cfg["late_test_start"])
    last_mark = date.fromisoformat(cfg["last_mark"])
    early = test.filter(test["next_date"] < split)
    late = test.filter(segment(test, split, last_mark))
    for key, subset in [
        ("development", development), ("test", test), ("test_early", early), ("test_late", late)
    ]:
        actual = {
            "matched": subset.height,
            "first": subset["date"].min().isoformat(),
            "last": subset["date"].max().isoformat(),
            "next_spot_date_last": subset["next_date"].max().isoformat(),
            "matched_dates_both_spreads_le_10pct": subset.filter(strict_quotes(subset, 0.10)).height,
        }
        frozen = audit["periods"][key]
        for field, value in actual.items():
            if value != frozen[field]:
                raise ValueError(f"Preflight mismatch for {key}.{field}: {value} vs {frozen[field]}")


def estimate_case(name, group, episodes, losses, budgets, repeats, stream, cfg, tail, anchor):
    # The sampled selector receives only losses. The full panel labels its choices afterwards.
    sample_seed, bootstrap_seed = np.random.SeedSequence([cfg["seed"], stream]).spawn(2)
    choices = simulate(losses, tail, budgets, repeats, anchor, np.random.default_rng(sample_seed))
    pop = population_risk(losses, tail)
    order = pop.es.argsort(kind="stable")
    best, runner_up = order[:2]
    a = cfg["multipliers"]
    pair_rows = [{"case": name, **r} for r in pair_diagnostics(pop, a)]
    closest = next(r for r in pair_rows if r["best_runner_up_pair"])
    common = {
        "case": name, "group": group, "population_dates": episodes.height,
        "first_date": episodes["date"].min().isoformat(), "last_date": episodes["date"].max().isoformat(),
        "last_mark": episodes["next_date"].max().isoformat(), "repetitions": repeats, "stream": stream,
        "best_multiplier": a[best], "runner_up_multiplier": a[runner_up],
        "best_es_bps": float(pop.es[best]), "es_gap_bps": float(pop.es[runner_up] - pop.es[best]),
        "closest_pair_variance_ratio": closest["variance_ratio"],
        "closest_pair_tail_overlap": closest["tail_overlap"],
    }
    rng = np.random.default_rng(bootstrap_seed)
    budgets_out = [
        {"n_per_rule": n, "total_budget": len(a) * n, **common,
         **summarize_choices(choices[i], pop.es, cfg["bootstrap_replicates"], rng)}
        for i, n in enumerate(budgets)
    ]
    risk_rows = [
        {"case": name, "multiplier": a[i], "es_bps": float(pop.es[i]),
         "quantile_bps": float(pop.quantile[i]), "is_best": bool(pop.es[i] == pop.es[best])}
        for i in range(len(a))
    ]
    print(f"{name}: {episodes.height:,} dates, {repeats:,} paired repeats", flush=True)
    return budgets_out, risk_rows, pair_rows, pop, choices


def development_check(episodes, cfg, tail, anchor, out):
    gross, costs = loss_matrices(episodes, cfg["multipliers"], cfg["hedge_cost_per_side_bp"])
    accounting_error = validate_accounting(episodes, gross, costs, cfg["multipliers"])
    pop = population_risk(gross, tail)
    smoke = simulate(gross, tail, [cfg["primary_n"], episodes.height],
                     cfg["development_replicates"], anchor,
                     np.random.default_rng(np.random.SeedSequence([cfg["seed"], 1000])))
    if np.any(pop.es[smoke[1]] != pop.es.min()):
        raise ValueError("Sampling all development dates did not select a population minimizer")
    result = {
        "status": "passed", "development_dates": episodes.height,
        "max_loss_contrast_identity_error_bps": accounting_error,
        "population_es_bps": pop.es.tolist(),
        "full_population_draws_per_protocol": cfg["development_replicates"],
        "full_population_regret_bps": 0.0,
    }
    write_json(out / "development_validation.json", result)
    print(f"Development validation passed on {episodes.height:,} dates", flush=True)


def main_figure(rows, out):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.02), layout="constrained")
    budgets = [r["total_budget"] for r in rows]
    positions = np.arange(len(budgets))
    for key, label, color, marker, style in [
        ("sync_regret_bps", "Synchronized", "#0072B2", "o", "-"),
        ("ind_regret_bps", "Independent", "#D55E00", "s", "--"),
    ]:
        estimate = np.array([r[key] for r in rows])
        axes[0].plot(positions, estimate, label=label, color=color, marker=marker, linestyle=style)
        axes[0].fill_between(positions, [r[f"{key}_lo"] for r in rows],
                             [r[f"{key}_hi"] for r in rows], color=color, alpha=0.19, linewidth=0)
    axes[0].set(title="(a) Selection regret", ylabel="Mean ES regret (bp)")
    axes[0].legend(frameon=False)
    key = "regret_reduction_bps"
    values = np.array([r[key] for r in rows])
    lo, hi = (np.array([r[f"{key}_{s}"] for r in rows]) for s in ("lo", "hi"))
    axes[1].axhline(0, linewidth=0.9, linestyle="--", color="0.55", zorder=0)
    axes[1].plot(positions, values, "o-", color="#333333")
    axes[1].vlines(positions, lo, hi, color="#333333", linewidth=1.0)
    axes[1].plot(positions, lo, "_", color="#333333", markersize=6)
    axes[1].plot(positions, hi, "_", color="#333333", markersize=6)
    axes[1].set(title="(b) Paired regret reduction", ylabel="Independent minus synchronized (bp)")
    for ax in axes:
        ax.set(xlabel="Rule–date loss records", xticks=positions, xticklabels=[f"{n:,}" for n in budgets])
        ax.grid(axis="y", color="0.91", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.savefig(out / "budget_regret.pdf")
    fig.savefig(out / "budget_regret.png", dpi=240)
    plt.close(fig)


def run(data_dir, out):
    start_time = time.perf_counter()
    cfg = read_json(ROOT / "protocol.json")
    tail, anchor = validate_protocol(cfg)
    audit = read_json(ROOT / "frozen_preflight.json")
    spot, chains = source_paths(data_dir, cfg)
    inputs = [spot, *chains]
    state = [(p.stat().st_size, p.stat().st_mtime_ns) for p in inputs]
    input_digests = [fingerprint(p) for p in inputs]
    sources = [
        ROOT / name for name in
        ("frozen_plan.md", "frozen_preflight.json", "protocol.json", "requirements.txt",
         "panel.py", "selection.py", "run_spx.py", "test_spx.py")
    ]
    code_digests = [fingerprint(p) for p in sources]
    out.mkdir(parents=True, exist_ok=False)
    calendar = build_calendar(spot, cfg)
    episodes, coverage = pair_episodes(read_calls(chains, cfg), calendar, cfg["contract"])
    if state != [(p.stat().st_size, p.stat().st_mtime_ns) for p in inputs]:
        raise RuntimeError("Source files changed during panel construction")
    development = episodes.filter(pl.col("split") == "development")
    test = episodes.filter(pl.col("split") == "test")
    verify_preflight(development, test, cfg, audit)
    coverage.write_csv(out / "coverage_by_year.csv")
    episodes.write_parquet(out / "episode_inputs.parquet")
    development_check(development, cfg, tail, anchor, out)

    gross, costs = loss_matrices(test, cfg["multipliers"], cfg["hedge_cost_per_side_bp"])
    error = validate_accounting(test, gross, costs, cfg["multipliers"])
    main, risks, pairs, pop, choices = estimate_case(
        "main", "main", test, gross, cfg["budgets_per_rule"], cfg["main_replicates"], 0, cfg, tail, anchor
    )
    n = cfg["primary_n"]
    sensitivity = cfg["sensitivity_replicates"]
    split = date.fromisoformat(cfg["late_test_start"])
    entry_quarters = np.array([date_quarter(d) for d in test["date"]])
    exit_quarters = np.array([date_quarter(d) for d in test["next_date"]])
    cases = [
        ("early", "time", (test["next_date"] < split).to_numpy(), gross, 1),
        ("late", "time", (test["date"] >= split).to_numpy(), gross, 2),
        ("strict_quotes", "quotes", strict_quotes(test, cfg["strict_spread"]).to_numpy(), gross, 3),
        ("costs", "costs", np.ones(test.height, dtype=bool), costs, 4),
    ]
    cases.extend(
        (f"omit_{q}", "omit_quarter", (entry_quarters != q) & (exit_quarters != q), gross, 10 + i)
        for i, q in enumerate(sorted(set(entry_quarters) | set(exit_quarters)))
    )
    budget_rows = list(main)
    for name, group, mask, loss, stream in cases:
        budget, risk, pair, _, _ = estimate_case(
            name, group, test.filter(pl.Series(mask)), loss[mask], [n], sensitivity, stream, cfg, tail, anchor
        )
        budget_rows.extend(budget)
        risks.extend(risk)
        pairs.extend(pair)
    tail_rows = []
    for quarter in sorted(set(entry_quarters)):
        mask = entry_quarters == quarter
        for j, a in enumerate(cfg["multipliers"]):
            mass = float(pop.tail_weights[mask, j].sum())
            tail_rows.append({
                "quarter": quarter, "dates": int(mask.sum()), "multiplier": a,
                "tail_date_weight": mass, "fraction_of_rule_tail": mass / float(tail * test.height),
            })
    write_csv(out / "budget_results.csv", budget_rows)
    write_csv(out / "rule_risks.csv", risks)
    write_csv(out / "ru_pairs.csv", pairs)
    write_csv(out / "tail_by_quarter.csv", tail_rows)
    np.savez_compressed(out / "main_choices.npz", choices=choices, risks=pop.es,
                        multipliers=cfg["multipliers"], n=cfg["budgets_per_rule"])
    primary = next(r for r in main if r["n_per_rule"] == n)
    quarter_rows = [r for r in budget_rows if r["group"] == "omit_quarter"]
    write_json(out / "summary.json", {
        "primary": primary, "main_budgets": main,
        "other_sensitivities": [r for r in budget_rows if r["group"] not in {"main", "omit_quarter"}],
        "quarter_omission": {
            "cases": len(quarter_rows),
            "smallest_reduction": min(quarter_rows, key=lambda r: r["regret_reduction_bps"]),
            "largest_reduction": max(quarter_rows, key=lambda r: r["regret_reduction_bps"]),
            "positive_point_estimates": sum(r["regret_reduction_bps"] > 0 for r in quarter_rows),
        },
        "max_test_loss_contrast_identity_error_bps": error,
        "test_tail_weight_per_rule": float(tail * test.height),
    })
    main_figure(main, out)
    if code_digests != [fingerprint(p) for p in sources]:
        raise RuntimeError("Code or frozen protocol changed during execution")
    write_json(out / "manifest.json", {
        "status": "complete", "elapsed_seconds": round(time.perf_counter() - start_time, 3),
        "python": platform.python_version(),
        "packages": {m.__name__: m.__version__ for m in (np, pl, exchange_calendars, matplotlib)},
        "protocol": cfg, "input_fingerprints": input_digests, "code_fingerprints": code_digests,
        "output_fingerprints": [fingerprint(p) for p in sorted(out.iterdir())],
    })
    print(f"Completed. Main n={n}, paired mean reduction {primary['regret_reduction_bps']:.6f} bp",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path, help="Local OptionMetrics Parquet directory")
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    args = parser.parse_args()
    run(args.data_dir.resolve(strict=True), args.output.resolve())


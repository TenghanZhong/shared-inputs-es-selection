"""Exact empirical ES and sampling from a fixed dated loss panel."""
from typing import NamedTuple

import numpy as np


class Population(NamedTuple):
    es: np.ndarray
    quantile: np.ndarray
    scores: np.ndarray
    tail_weights: np.ndarray


def empirical_es(values, tail):
    """Average exactly tail*n observations by weighting the boundary loss."""
    n = values.shape[-1]
    whole, remainder = divmod(n * tail.numerator, tail.denominator)
    if not n or not 0 < tail < 1:
        raise ValueError("ES requires observations and a tail mass in (0,1)")
    first = n - whole - bool(remainder)
    # Canonical ordering keeps numerical ties invariant to the sample order.
    upper = np.sort(np.partition(values, first, axis=-1)[..., first:], axis=-1)
    if remainder:
        weight = remainder / tail.denominator
        return (upper[..., 1:].sum(axis=-1) + weight * upper[..., 0]) / (whole + weight)
    return upper.sum(axis=-1) / whole


def population_risk(losses, tail):
    n = losses.shape[0]
    q_index = n - (n * tail.numerator // tail.denominator) - 1
    quantile = np.partition(losses, q_index, axis=0)[q_index]
    above = losses > quantile
    equal = losses == quantile
    mass = float(tail * n)
    ties = (mass - above.sum(axis=0)) / equal.sum(axis=0)
    weights = above + equal * ties
    scores = quantile + np.maximum(losses - quantile, 0) / float(tail)
    es = empirical_es(losses.T, tail)
    np.testing.assert_allclose(weights.sum(axis=0), mass, atol=1e-10, rtol=0)
    np.testing.assert_allclose((weights * losses).sum(axis=0) / mass, es, rtol=0, atol=1e-10)
    np.testing.assert_allclose(scores.mean(axis=0), es, rtol=0, atol=1e-10)
    return Population(es, quantile, scores, weights)


def protocol_samples(losses, permutations, n, anchor):
    rule = np.arange(losses.shape[1])[None, :, None]
    synchronized = losses[permutations[:, anchor:anchor + 1, :n], rule]
    independent = losses[permutations[:, :, :n], rule]
    return synchronized, independent


def simulate(losses, tail, budgets, repetitions, anchor, rng, batch_size=128):
    """Use shared prefixes across budgets and one shared rule across protocols."""
    n_dates, n_rules = losses.shape
    if not all(0 < n <= n_dates for n in budgets):
        raise ValueError(f"Cannot draw budgets {budgets} without replacement from {n_dates} dates")
    if repetitions < 1 or not 0 <= anchor < n_rules or not np.isfinite(losses).all():
        raise ValueError("Invalid selection inputs")
    chosen = np.empty((len(budgets), repetitions, 2), dtype=np.intp)
    date_ids = np.arange(n_dates, dtype=np.int32)
    for first in range(0, repetitions, batch_size):
        last = min(first + batch_size, repetitions)
        rows = np.broadcast_to(date_ids, (last - first, n_rules, n_dates))
        permutations = rng.permuted(rows, axis=-1)
        for b, n in enumerate(budgets):
            samples = protocol_samples(losses, permutations, n, anchor)
            for p, sample in enumerate(samples):
                chosen[b, first:last, p] = empirical_es(sample, tail).argmin(axis=1)
    return chosen


def pair_diagnostics(population, multipliers):
    variances = population.scores.var(axis=0, ddof=1)
    order = population.es.argsort(kind="stable")
    pair = {int(order[0]), int(order[1])}
    mass = population.tail_weights[:, 0].sum()
    rows = []
    for j, a in enumerate(multipliers):
        for k in range(j + 1, len(multipliers)):
            paired = float((population.scores[:, j] - population.scores[:, k]).var(ddof=1))
            marginal = float(variances[j] + variances[k])
            overlap = np.minimum(population.tail_weights[:, j], population.tail_weights[:, k]).sum()
            rows.append({
                "multiplier_j": a, "multiplier_k": multipliers[k],
                "best_runner_up_pair": {j, k} == pair,
                "paired_score_variance": paired,
                "sum_marginal_score_variances": marginal,
                "variance_ratio": paired / marginal if marginal > 0 else None,
                "tail_overlap": float(overlap / mass),
            })
    return rows


def summarize_choices(choices, risks, bootstrap_repetitions, rng):
    """Bootstrap whole paired replicates using their joint choice frequencies."""
    k = len(risks)
    counts = np.bincount(choices[:, 0] * k + choices[:, 1], minlength=k * k)
    frequencies = counts / len(choices)
    regret = risks - risks.min()
    correct = (regret == 0).astype(float)
    sync, independent = np.repeat(np.arange(k), k), np.tile(np.arange(k), k)
    sync_regret, independent_regret = regret[sync], regret[independent]
    stats = {
        "sync_regret_bps": sync_regret,
        "ind_regret_bps": independent_regret,
        "regret_reduction_bps": independent_regret - sync_regret,
        "sync_pcs": correct[sync],
        "ind_pcs": correct[independent],
        "pcs_gain": correct[sync] - correct[independent],
    }
    bootstrap = rng.multinomial(len(choices), frequencies, size=bootstrap_repetitions) / len(choices)
    result = {}
    for name, values in stats.items():
        result[name] = float(frequencies @ values)
        lo, hi = np.quantile(bootstrap @ values, [0.025, 0.975])
        result[f"{name}_lo"] = float(lo)
        result[f"{name}_hi"] = float(hi)
    return result



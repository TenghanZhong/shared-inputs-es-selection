"""Simultaneous inference for finite-grid, interpolated PCS budget slopes."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


class Unbracketed(ValueError):
    """A crossing is outside the observed budget domain."""


def isotonic(y, weights):
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (y.ndim != 1 or not len(y) or y.shape != weights.shape
            or not np.all(np.isfinite(y)) or not np.all(np.isfinite(weights))
            or np.any(weights <= 0)):
        raise ValueError('Finite one-dimensional values and positive fixed weights required')
    blocks = []
    for i, (v, w) in enumerate(zip(y, weights)):
        blocks.append([i, i + 1, float(w), float(w * v)])
        while len(blocks) >= 2 and blocks[-2][3] / blocks[-2][2] > blocks[-1][3] / blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            blocks.append([left[0], right[1], left[2] + right[2], left[3] + right[3]])
    out = np.empty_like(y)
    for start, stop, w, wy in blocks:
        out[start:stop] = wy / w
    return out


def simultaneous_cp(successes, trials, family_alpha=0.05):
    k = np.asarray(successes)
    m = np.asarray(trials)
    if (k.ndim != 1 or len(k) == 0 or k.shape != m.shape or not 0 < family_alpha < 1
            or not np.all(np.isfinite(k)) or not np.all(np.isfinite(m))
            or np.any(m < 1) or np.any(k < 0) or np.any(k > m)
            or np.any(k != np.floor(k)) or np.any(m != np.floor(m))):
        raise ValueError('Integer binomial counts and a nonempty fixed family required')
    tail = family_alpha / (2 * len(k))
    lo = np.zeros(len(k), dtype=float)
    hi = np.ones(len(k), dtype=float)
    mask = k > 0
    lo[mask] = beta.ppf(tail, k[mask], m[mask] - k[mask] + 1)
    mask = k < m
    hi[mask] = beta.ppf(1 - tail, k[mask] + 1, m[mask] - k[mask])
    return lo, hi


def crossing(log_budget, pcs, target):
    """Leftmost crossing of the piecewise-linear interpolant; no extrapolation.

    An exact plateau at the target crosses at its left endpoint. A curve already
    above target at the first knot is censored and is not given a finite bound.
    """
    x = np.asarray(log_budget, dtype=float)
    y = np.asarray(pcs, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or y.shape != x.shape or not 0 < target < 1
            or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.any(np.diff(x) <= 0) or np.any(np.diff(y) < -1e-14)
            or np.any(y < 0) or np.any(y > 1)):
        raise ValueError('Increasing budgets and nondecreasing probabilities required')
    if y[0] > target or y[-1] < target:
        raise Unbracketed('Target crossing is outside the fixed budget grid')
    i = int(np.searchsorted(y, target, side='left'))
    if y[i] == target:
        return float(x[i])
    if i == 0:
        raise Unbracketed('Lower budget endpoint is censored')
    return float(x[i - 1] + (x[i] - x[i - 1]) * (target - y[i - 1]) / (y[i] - y[i - 1]))


@dataclass(frozen=True)
class BudgetInterval:
    estimate: float
    lower: float
    upper: float
    grid_lower: float
    grid_upper: float


def budget_interval(budget, pcs, low, high, weights, target):
    budget = np.asarray(budget, float)
    if np.any(budget <= 0):
        raise ValueError('Budgets must be positive')
    x = np.log(budget)
    fitted = isotonic(pcs, weights)
    lower_curve = isotonic(low, weights)
    upper_curve = isotonic(high, weights)
    if np.any(lower_curve > fitted + 1e-12) or np.any(fitted > upper_curve + 1e-12):
        raise ValueError('Bounds must contain the empirical PCS curve')
    estimate = crossing(x, fitted, target)
    lower = crossing(x, upper_curve, target)
    upper = crossing(x, lower_curve, target)
    below = np.flatnonzero(upper_curve < target)
    above = np.flatnonzero(lower_curve >= target)
    if not len(below) or not len(above):
        raise Unbracketed('Original grid endpoints are censored')
    return BudgetInterval(estimate, lower, upper, float(x[below[-1]]), float(x[above[0]]))


def slope_rectangle(gaps, point, lower, upper):
    gaps = np.asarray(gaps, float)
    arrays = [np.asarray(v, float) for v in (point, lower, upper)]
    if (gaps.ndim != 1 or len(gaps) < 2 or np.any(gaps <= 0)
            or len(np.unique(gaps)) != len(gaps) or not np.all(np.isfinite(gaps))
            or any(v.shape != gaps.shape or not np.all(np.isfinite(v)) for v in arrays)):
        raise ValueError('Distinct positive gaps and finite matching ordinates required')
    point, lower, upper = arrays
    if np.any(lower > upper) or np.any(point < lower - 1e-10) or np.any(point > upper + 1e-10):
        raise ValueError('Invalid ordinate rectangle')
    x = -np.log(gaps)
    a = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    return {
        'point': float(a @ point),
        'lower': float(a @ np.where(a >= 0, lower, upper)),
        'upper': float(a @ np.where(a >= 0, upper, lower)),
    }


def difference(sync, ind):
    return {'point': ind['point'] - sync['point'],
            'lower': ind['lower'] - sync['upper'],
            'upper': ind['upper'] - sync['lower']}


def analyze_counts(frame, targets=(0.90, 0.95), windows=None, family_alpha=0.05):
    """Counts from all planned cells must be present, even outside a window.

    The caller validates design completeness. All targets and windows reuse a
    single joint PCS coverage event. No monotonicity of the true PCS is assumed:
    the estimand applies the same fixed-weight isotonic projection to true PCS.
    """
    df = frame.copy()
    if set(df['experiment']) != {'sync', 'ind'}:
        raise ValueError('Exactly two observation protocols required')
    if df.duplicated(['experiment', 'target_gap', 'n']).any():
        raise ValueError('Duplicate grid cells')
    lo, hi = simultaneous_cp(df['successes'], df['replications_completed'], family_alpha)
    df['pcs_low'], df['pcs_high'] = lo, hi
    df['pcs'] = df['successes'] / df['replications_completed']
    gaps_sync = sorted(df.loc[df.experiment == 'sync', 'target_gap'].unique())
    gaps_ind = sorted(df.loc[df.experiment == 'ind', 'target_gap'].unique())
    if gaps_sync != gaps_ind:
        raise ValueError('The protocols must have matching gap grids')
    windows = windows or {'full': gaps_sync}
    crossing_rows, slopes = [], []
    for target in targets:
        intervals = {}
        for (protocol, gap), group in df.groupby(['experiment', 'target_gap']):
            group = group.sort_values('n')
            try:
                value = budget_interval(group['mean_total_evaluations'], group.pcs,
                                        group.pcs_low, group.pcs_high,
                                        group.replications_completed, target)
                intervals[(protocol, float(gap))] = value
                crossing_rows.append(dict(experiment=protocol, target_gap=float(gap), target=target,
                    status='BRACKETED', **{k: math.exp(v) for k, v in value.__dict__.items()}))
            except Unbracketed as exc:
                crossing_rows.append(dict(experiment=protocol, target_gap=float(gap), target=target,
                    status='CENSORED', reason=str(exc)))
        for name, gaps in windows.items():
            if len(gaps) < 2 or len(set(gaps)) != len(gaps) or any(g not in gaps_sync for g in gaps):
                raise ValueError('Invalid planned gap window')
            for method in ['interpolated', 'original_grid']:
                estimates = {}
                for protocol in ['sync', 'ind']:
                    if not all((protocol, float(g)) in intervals for g in gaps):
                        continue
                    values = [intervals[(protocol, float(g))] for g in gaps]
                    lower_key, upper_key = ('lower', 'upper') if method == 'interpolated' else ('grid_lower', 'grid_upper')
                    estimates[protocol] = slope_rectangle(gaps, [v.estimate for v in values],
                        [getattr(v, lower_key) for v in values], [getattr(v, upper_key) for v in values])
                row = dict(target=target, window=name, method=method, gaps=list(gaps))
                if len(estimates) == 2:
                    row.update(status='BRACKETED', sync=estimates['sync'], ind=estimates['ind'],
                               difference=difference(estimates['sync'], estimates['ind']))
                else:
                    row.update(status='CENSORED')
                slopes.append(row)
    return df, crossing_rows, slopes

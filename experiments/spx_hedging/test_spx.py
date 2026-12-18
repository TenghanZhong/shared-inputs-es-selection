"""Focused checks for accounting, exact ES, and sampling fairness."""
from datetime import date
from fractions import Fraction
import unittest

import numpy as np
import polars as pl

from panel import loss_matrices, pair_episodes, validate_accounting
from selection import empirical_es, population_risk, protocol_samples, simulate, summarize_choices


TAIL = Fraction(1, 20)


class HedgeSelectionTests(unittest.TestCase):
    def test_fractional_es_matches_ru_minimum(self):
        values = np.concatenate((np.arange(-24., 0.), [40.]))
        ru = [q + np.maximum(values - q, 0).mean() / float(TAIL) for q in values]
        self.assertAlmostEqual(empirical_es(values, TAIL), 31.8)
        self.assertAlmostEqual(empirical_es(values, TAIL), min(ru))
        self.assertAlmostEqual(empirical_es(values[:3], TAIL), -22.)
        self.assertAlmostEqual(empirical_es(np.arange(20.), TAIL), 19.)

    def test_tied_boundary_preserves_tail_mass(self):
        x = np.full((27, 2), 3.0)
        pop = population_risk(x, TAIL)
        np.testing.assert_allclose(pop.es, [3, 3])
        np.testing.assert_allclose(pop.tail_weights, float(TAIL))

    def test_protocol_indices_and_budget(self):
        x = np.arange(12.).reshape(4, 3)
        orders = np.array([[[0, 2, 3, 1], [3, 1, 2, 0], [2, 0, 1, 3]]])
        sync, independent = protocol_samples(x, orders, 2, 1)
        np.testing.assert_array_equal(sync[0], [[9, 3], [10, 4], [11, 5]])
        np.testing.assert_array_equal(independent[0], [[0, 6], [10, 4], [8, 2]])
        self.assertEqual(sync.size, independent.size)

    def test_full_population_and_deterministic_ties(self):
        x = np.array([[1., 0., 1.], [2., 4., 2.], [3., 1., 3.]])
        choices = simulate(x, TAIL, [3], 29, 1, np.random.default_rng(6))
        np.testing.assert_array_equal(choices, np.zeros((1, 29, 2)))
        with self.assertRaises(ValueError):
            simulate(x, TAIL, [4], 29, 1, np.random.default_rng(6))

    def test_paired_point_estimates(self):
        risks = np.array([4., 1., 2.])
        choices = np.array([[0, 1], [1, 0], [1, 2], [1, 1]])
        summary = summarize_choices(choices, risks, 100, np.random.default_rng(5))
        self.assertEqual(summary["sync_regret_bps"], 0.75)
        self.assertEqual(summary["ind_regret_bps"], 1.0)
        self.assertEqual(summary["regret_reduction_bps"], 0.25)
        self.assertEqual(summary["pcs_gain"], 0.25)

    def test_short_call_loss_and_cost(self):
        inputs = pl.DataFrame({
            "spot": [100.], "next_spot": [105.], "delta": [0.5],
            "entry_bid": [5.], "entry_ask": [6.], "exit_bid": [11.], "exit_ask": [12.],
        })
        gross, costs = loss_matrices(inputs, [1., 2.], 2.)
        np.testing.assert_allclose(gross, [[350., 100.]])
        np.testing.assert_allclose(costs, [[452.05, 204.1]])
        validate_accounting(inputs, gross, costs, [1., 2.])

    def test_missing_exit_does_not_reselect_contract(self):
        start, end = date(2020, 1, 2), date(2020, 1, 3)
        calendar = pl.DataFrame({"date": [start], "next_date": [end], "spot": [100.],
                                 "next_spot": [101.], "split": ["test"]})
        calls = pl.DataFrame({
            "date": [start, start, end], "optionid": [1, 2, 2],
            "exdate": [date(2020, 2, 1), date(2020, 2, 2), date(2020, 2, 2)],
            "strike": [100., 100., 100.], "dte": [30, 31, 30],
            "best_bid": [2., 2., 2.], "best_offer": [2.1, 2.1, 2.1], "delta": [0.5] * 3,
            "impl_volatility": [0.2] * 3, "spread": [0.05] * 3,
        })
        settings = {"dte_min": 20, "dte_max": 40, "dte_target": 30, "max_abs_log_moneyness": 0.02,
                    "entry_min_bid": 0.1, "entry_max_spread": 0.3,
                    "exit_min_bid": 0.05, "exit_max_spread": 0.5}
        episodes, coverage = pair_episodes(calls, calendar, settings)
        self.assertEqual(episodes.height, 0)
        self.assertEqual(coverage["status"][0], "missing_exit_option")


if __name__ == "__main__":
    unittest.main()


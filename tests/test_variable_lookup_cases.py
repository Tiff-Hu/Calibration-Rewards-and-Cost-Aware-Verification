from itertools import product
import unittest

import numpy as np

from relational_truthfulness.variable_lookup_cases import (
    FIRST_RELIABILITIES,
    FLAT_COST,
    MEAN_SOURCE_RELIABILITY,
    QUOTE_CENTERS,
    generate_workload,
)


class VariableLookupCasesTests(unittest.TestCase):
    def test_factorial_is_balanced_and_price_and_quality_means_match(self):
        flat = generate_workload(41, False, False)
        variable = generate_workload(41, True, True)
        cells = set(zip(variable.tier, variable.first_p, variable.active.sum(axis=1)))
        self.assertEqual(cells, set(product(range(4), FIRST_RELIABILITIES, range(1, 5))))
        self.assertEqual(len(variable), 64)
        self.assertEqual(flat.quote[flat.active].mean(), FLAT_COST)
        self.assertEqual(variable.quote[variable.active].mean(), FLAT_COST)
        self.assertEqual(variable.quote[:, 0].mean(), FLAT_COST)
        self.assertAlmostEqual(variable.true_reliability[:, 0].mean(), MEAN_SOURCE_RELIABILITY)
        self.assertAlmostEqual(flat.true_reliability[:, 0].mean(), MEAN_SOURCE_RELIABILITY)
        self.assertGreater(variable.quote[variable.active].std(), 0)
        for tier, center in enumerate(QUOTE_CENTERS):
            offered = variable.active & (variable.tier[:, None] == tier)
            self.assertEqual(variable.quote[offered].mean(), center)
            self.assertAlmostEqual(flat.true_reliability[offered].mean(), MEAN_SOURCE_RELIABILITY)
            self.assertAlmostEqual(variable.true_reliability[offered].mean(), MEAN_SOURCE_RELIABILITY)
        self.assertGreater(variable.true_reliability[variable.active].std(),
                           flat.true_reliability[flat.active].std())

    def test_regimes_share_draws_and_differ_only_in_their_assigned_factors(self):
        flat = generate_workload(82, False, False)
        price = generate_workload(82, True, False)
        quality = generate_workload(82, False, True)
        np.testing.assert_array_equal(flat.truth, price.truth)
        np.testing.assert_array_equal(flat.truth, quality.truth)
        np.testing.assert_array_equal(flat.votes, price.votes)
        np.testing.assert_array_equal(flat.quality_signal, price.quality_signal)
        np.testing.assert_array_equal(flat.quote, quality.quote)
        np.testing.assert_array_equal(flat.actual_cost, quality.actual_cost)
        np.testing.assert_array_equal(flat.actual_cost - flat.quote,
                                      price.actual_cost - price.quote)
        stronger = flat.active & (quality.true_reliability > flat.true_reliability)
        flat_correct = flat.votes == flat.truth[:, None]
        quality_correct = quality.votes == quality.truth[:, None]
        self.assertTrue(np.all(quality_correct[stronger] >= flat_correct[stronger]))

    def test_actual_cost_is_bounded_by_the_known_reservation(self):
        workload = generate_workload(241, True, True)
        offered = workload.active
        self.assertTrue(np.all(workload.quote[offered] >= 4))
        self.assertTrue(np.all(workload.quote[offered] <= 16))
        self.assertTrue(np.all(workload.actual_cost[offered] > 0))
        self.assertTrue(np.all(workload.actual_cost[offered] <= workload.max_cost[offered]))
        self.assertTrue(np.all(workload.actual_cost[~offered] == 0))


if __name__ == "__main__":
    unittest.main()

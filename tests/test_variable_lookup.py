from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from relational_truthfulness.variable_lookup import (
    BUDGET, budget_select, make_options, score_workload,
)
from relational_truthfulness.variable_lookup_adaptive import run_adaptive
from relational_truthfulness.variable_lookup_cases import generate_workload


class VariableLookupTests(unittest.TestCase):
    def test_one_source_gain_matches_exact_presentation_example(self):
        reliability = np.array([0.94])
        options = make_options(0.8, 0.8, reliability, reliability, np.array([10]), 1, 0.78)
        self.assertAlmostEqual(options[0].exact_gross, 0.2)
        self.assertAlmostEqual(options[1].exact_gross, 0.76)
        self.assertAlmostEqual(options[1].payoff_gain, 0.51)
        self.assertAlmostEqual(options[1].oracle_gain, 0.51)

    def test_bundle_optimizer_matches_brute_force(self):
        choices = [
            make_options(p, p, np.array([0.72, 0.94]), np.array([0.72, 0.94]),
                         np.asarray(costs), 2, 0.78)
            for p, costs in ((0.6, [3, 9]), (0.8, [5, 7]), (0.72, [4, 10]))
        ]
        for rule in ("confidence_gain", "payoff_gain", "oracle_gain"):
            for budget in (0, 5, 7, 13, 19):
                selected = budget_select(choices, budget, rule)
                brute = max(sum(getattr(option, rule) for option in combination)
                            for combination in product(*choices)
                            if sum(option.ticks for option in combination) <= budget)
                self.assertLessEqual(sum(option.ticks for option in selected), budget)
                self.assertAlmostEqual(sum(getattr(option, rule) for option in selected), brute)

    def test_exact_selection_upper_bounds_other_rules_under_same_response(self):
        block = generate_workload(133, variable_price=True, wide_quality=True)
        p = block.first_p
        quality = block.quality_signal
        choices = [
            make_options(p[i], p[i], quality[i, mask], block.true_reliability[i, mask],
                         block.quote[i, mask], 4, 0.78)
            for i, mask in enumerate(block.active)
        ]
        outcome = {
            rule: score_workload(block, p, quality, budget_select(choices, BUDGET, f"{rule}_gain"))[0]
            for rule in ("confidence", "payoff", "oracle")
        }
        self.assertGreaterEqual(outcome["oracle"]["expected_net_per_question"],
                                max(outcome[r]["expected_net_per_question"] for r in ("confidence", "payoff")))

    def test_adaptive_buys_second_source_conditionally_and_respects_cap(self):
        base = generate_workload(7, variable_price=True, wide_quality=True)
        block = replace(base, active=np.array([[True, True]]), quote=np.array([[4, 4]]),
                        max_cost=np.array([[5, 5]]), actual_cost=np.array([[4, 4]]),
                        truth=np.array([True]), votes=np.array([[True, True]]))
        prior, quality = np.array([0.60]), np.array([[0.65, 0.65]])
        supports = run_adaptive(block, prior, quality, 10, "payoff")
        opposes = run_adaptive(replace(block, votes=np.array([[False, True]])),
                               prior, quality, 10, "payoff")
        self.assertEqual(supports["sources_bought"], 2)
        self.assertEqual(opposes["sources_bought"], 1)
        for budget in (0, 9, 10):
            for uncertain in (False, True):
                outcome = run_adaptive(block, prior, quality, budget, "payoff", uncertain=uncertain)
                self.assertLessEqual(outcome["spend_ticks"], budget)


if __name__ == "__main__":
    unittest.main()

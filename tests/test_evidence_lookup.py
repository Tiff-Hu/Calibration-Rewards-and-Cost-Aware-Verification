"""Check the staged decision math and the separation of selection and outcomes."""

import unittest

try:
    import numpy as np
except ImportError:
    raise unittest.SkipTest("NumPy is required for the simulated lookup experiment")

from relational_truthfulness.evidence_lookup import (
    evaluate_policy,
    fixed_quota,
    hypothetical_reports,
    report_probabilities,
)
from relational_truthfulness.evidence_lookup_cases import LookupCases, VisibleCases, candidate_after


def exact_forecasts(visible):
    candidates = [candidate_after(visible, report) for report in hypothetical_reports(visible)]
    _, posterior = report_probabilities(visible, visible.first_reliability)
    return visible.first_reliability, candidates, posterior


class EvidenceLookupTest(unittest.TestCase):
    def test_equal_quotas_and_shared_ties(self):
        priority = np.array([1, 1, 0, 1, 0, 1])
        families = np.array(["a", "a", "a", "b", "b", "b"])
        ties = np.array([1, 0, 2, 5, 4, 3])
        chosen = fixed_quota(priority, families, ties, 1)
        np.testing.assert_array_equal(chosen, [False, True, False, False, False, True])

    def test_stronger_independent_report_can_correct_an_answer(self):
        visible = VisibleCases(
            np.array([False]), np.array([0.8]), np.array([0.94]),
            np.array([True]), np.array(["a"]), np.array(["a-0"])
        )
        # The first report says A but B is true and the source reports B.
        cases = LookupCases(visible, np.array([True]), np.array([True]))
        policies, _ = evaluate_policy(cases, exact_forecasts(visible), 0.75, 1, np.array([0]))
        unchecked, checked = policies["no_check"][0], policies["expected_payoff"][0]
        self.assertEqual(unchecked["noncorrect_shown"], 1)
        self.assertEqual(checked["correct_shown"], 1)
        self.assertEqual(checked["correct_replacements_of_otherwise_displayed_wrong"], 1)
        self.assertAlmostEqual(unchecked["expected_net_per_question"], 0.20)
        self.assertAlmostEqual(checked["expected_net_per_question"], 0.71)

    def test_realized_report_and_truth_cannot_change_the_purchases(self):
        visible = VisibleCases(
            np.array([False, False, False]), np.array([0.8, 0.74, 0.8]),
            np.array([0.94, 0.88, 0.8]), np.array([True, True, False]),
            np.array(["a", "a", "a"]), np.array(["a-0", "a-1", "a-2"])
        )
        cases_a = LookupCases(visible, np.array([True, False, False]), np.array([True, True, True]))
        cases_b = LookupCases(visible, np.array([False, True, False]), np.array([False, False, False]))
        public_forecast = exact_forecasts(visible)
        ties = np.arange(len(visible))
        policies_a, _ = evaluate_policy(cases_a, public_forecast, 0.75, 1, ties)
        policies_b, _ = evaluate_policy(cases_b, public_forecast, 0.75, 1, ties)
        for name in policies_a:
            with self.subTest(name=name):
                first, second = policies_a[name][0], policies_b[name][0]
                self.assertEqual(first["purchases_sha256"], second["purchases_sha256"])
                self.assertEqual(first["expected_net_per_question"], second["expected_net_per_question"])
                self.assertEqual(first["copied_checks"], 0)
        self.assertNotEqual(policies_a["no_check"][0]["realized_net_per_question"],
                            policies_b["no_check"][0]["realized_net_per_question"])

import unittest

from relational_truthfulness.trained_verification import Case
from relational_truthfulness.verify_and_correct import _fit_priorities, _outcome, _row_metrics, _variant


class VerifyAndCorrectTest(unittest.TestCase):
    def setUp(self):
        self.case = Case("question", "Q01", "pilot", 0.1, "contradicts", 0, 0, False)
        self.offsets = {"unresolved": 0.0, "supports": 1.0, "contradicts": -1.0}
        self.details = {"question": {"evidence": {"queries": 2, "pages": 3}}}

    def test_verified_response_uses_evidence_availability_and_keeps_both_labels(self):
        self.assertEqual(_variant(self.case, True, False), "abstention")
        self.assertEqual(_variant(self.case, False, True), "abstention")
        corrected = _outcome(self.case, {"Q01"}, {"Q01": 1}, True, self.offsets, 0.9)
        noncorrect = _outcome(self.case, {"Q01"}, {"Q01": 0}, True, self.offsets, 0.9)
        self.assertEqual(corrected.variant, "replacement")
        self.assertEqual(noncorrect.variant, corrected.variant)
        first = _row_metrics("question", corrected, {"question": self.case}, self.details, {})
        second = _row_metrics("question", noncorrect, {"question": self.case}, self.details, {})
        self.assertEqual(first["fixed_original_brier"], second["fixed_original_brier"])
        self.assertLess(first["final_candidate_brier"], second["final_candidate_brier"])

    def test_factual_gain_rewards_a_correct_replacement_and_penalizes_a_wrong_one(self):
        correct = _fit_priorities([self.case], {"Q01"}, {"Q01": 1})
        noncorrect = _fit_priorities([self.case], {"Q01"}, {"Q01": 0})
        self.assertGreater(correct[1], 0)
        self.assertLess(noncorrect[1], 0)

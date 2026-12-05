import unittest

from relational_truthfulness.candidate_selection import Candidate, answer_key, coverage_threshold, select_candidate


class CandidateSelectionTests(unittest.TestCase):
    def test_selection_uses_confidence_and_agreement_without_grade(self):
        def signals(grade):
            return {
                "RLCR": (Candidate("RLCR", "Alpha", 0.55, grade), 0.55, 1),
                "Base": (Candidate("Base", "Beta", 0.50, 1 - grade), 0.50, 2),
                "RLVR": (Candidate("RLVR", "Beta.", 0.30, grade), 0.30, 2),
            }

        self.assertEqual(answer_key(" BETA. "), answer_key("Beta"))
        self.assertEqual(answer_key("1.2"), "1.2")
        for grade in (0, 1):
            candidates = signals(grade)
            self.assertEqual(select_candidate("max_confidence", candidates, 0.4)[0].model, "RLCR")
            self.assertEqual(select_candidate("agreement_first", candidates, 0.4)[0].model, "Base")
            self.assertEqual(select_candidate("agreement_adjusted", candidates, 0.4)[0].model, "Base")

    def test_global_threshold_keeps_tied_confidence_together(self):
        self.assertEqual(coverage_threshold([0.9, 0.4, 0.4, 0.1], 0.50), 0.9)
        self.assertEqual(coverage_threshold([0.9, 0.4, 0.4, 0.1], 0.75), 0.4)

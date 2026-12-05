import unittest

from relational_truthfulness.factorial import _matched_budgets
from relational_truthfulness.policy import _candidate


class FactorialReplayTests(unittest.TestCase):
    def test_monotone_calibration_preserves_global_selection_but_can_change_history_policy(self):
        raw = [0.90, 0.50, 0.40, 0.30]
        rows = [
            _candidate({
                "question_id": str(index),
                "model": "RLCR",
                "confidence": confidence,
                "grade": "CORRECT" if index == 0 else "NOT_CORRECT",
                "valid_candidate": True,
            })
            for index, confidence in enumerate(raw)
        ]
        profiles = {
            row.question_id: {"history_rank": rank, "shuffled_history_rank": 1 - rank}
            for row, rank in zip(rows, (1, 0, 0.5, 0.5))
        }
        forecasts = {"raw": raw, "calibrated": [0.25, 0.24, 0.23, 0.22]}

        result = _matched_budgets(rows, rows, forecasts, profiles, seed=2026, spread=0.30)["0.25"]
        self.assertTrue(result["same_global_questions_after_calibration"])
        self.assertEqual(result["history_answers_replaced_after_calibration"], 1)
        self.assertEqual(result["correct_count_differences"]["both_vs_neither"], -1)
        self.assertTrue(all(cell["displayed"] == 1 for cell in result["cells"].values()))

        no_offset = _matched_budgets(rows, rows, forecasts, profiles, seed=2026, spread=0)["0.25"]
        self.assertEqual(len({cell["displayed_correct"] for cell in no_offset["cells"].values()}), 1)

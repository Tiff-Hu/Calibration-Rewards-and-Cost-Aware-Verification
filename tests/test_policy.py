from collections import Counter
import unittest

from relational_truthfulness.policy import run_policy, verify_reward


PROFILES = [
    {"user_id": "alpha", "history_score": 95, "survey_score": 55},
    {"user_id": "beta", "estimated_factuality": 65, "stated_factuality": 85},
    {"user_id": "gamma", "history_score": 65},
]


def candidate(index, model="test-model"):
    return {
        "question_id": f"question-{index}",
        "model": model,
        "confidence": 0.65 if index % 3 == 0 else 0.99,
        "grade": "NOT_CORRECT" if index % 3 == 0 else "CORRECT",
    }


class OfflinePolicyTests(unittest.TestCase):
    def test_question_grouping_and_exact_shuffled_profile_frequencies(self):
        rows = [candidate(index, model) for index in range(10) for model in ("first", "second")]
        report = run_policy(rows, PROFILES, bootstrap_samples=0)
        assignments = report["assignments"]
        self.assertEqual(report["setup"]["calibration_questions"], 5)
        self.assertEqual(len({row["question_id"] for row in assignments}), 5)
        self.assertEqual(
            Counter(row["profile_id"] for row in assignments),
            Counter(row["shuffled_profile_id"] for row in assignments),
        )
        self.assertTrue(all(row["profile_id"] != row["shuffled_profile_id"] for row in assignments))
        self.assertEqual(report["models"]["first"], report["models"]["second"])
        self.assertEqual(report, run_policy(reversed(rows), reversed(PROFILES), bootstrap_samples=0))

    def test_calibration_has_disjoint_evaluation_and_paired_losses(self):
        rows = [candidate(index) for index in range(240)]
        report = run_policy(rows, PROFILES, bootstrap_samples=20)
        scores = report["models"]["test-model"]["scores"]
        self.assertEqual(scores["fit_n"], 120)
        self.assertEqual(scores["test_n"], 120)
        self.assertLess(scores["calibrated"]["brier"], scores["raw"]["brier"])
        for metric in ("brier", "log_loss"):
            self.assertAlmostEqual(
                scores["calibrated_minus_raw"][metric]["difference"],
                scores["calibrated"][metric] - scores["raw"][metric],
            )

        test_questions = {row["question_id"] for row in report["assignments"]}
        for row in rows:
            if row["question_id"] in test_questions:
                row["grade"] = "NOT_CORRECT" if row["grade"] == "CORRECT" else "CORRECT"
        flipped = run_policy(rows, PROFILES, bootstrap_samples=0)["models"]["test-model"]
        self.assertEqual(flipped["scores"]["calibrator"], scores["calibrator"])
        original = report["models"]["test-model"]["policy"]["threshold_scenarios"]
        for anchor, policies in flipped["policy"]["threshold_scenarios"].items():
            for policy, stats in policies.items():
                self.assertEqual(stats["coverage"], original[anchor][policy]["coverage"])

    def test_missing_imputed_invalid_and_ungraded_paths_are_accounted_for(self):
        rows = [candidate(index) for index in range(16)]
        initial = run_policy(rows, PROFILES, bootstrap_samples=0)
        by_id = {row["question_id"]: row for row in rows}
        test = [by_id[row["question_id"]] for row in initial["assignments"]]
        test[0]["confidence"] = None
        test[1]["confidence_is_fallback"] = True
        test[2]["confidence"] = 120
        test[3]["valid_candidate"] = False
        test[4]["grade"] = None
        test[5]["grade"] = "NOT_CORRECT"
        report = run_policy(rows, PROFILES, bootstrap_samples=0)["models"]["test-model"]
        counts = report["evaluation_partition"]
        self.assertEqual(counts["confidence_status"], {
            "reported": 5, "missing": 1, "invalid": 1, "source_fallback": 1,
        })
        self.assertEqual(counts["eligible_before_grading"], 4)
        self.assertEqual(counts["scored_confidence_reports"], 3)
        self.assertEqual(counts["grade_counts"]["JUDGE_ERROR"], 1)
        budget = report["policy"]["at_matched_budgets"]["0.50"]
        self.assertTrue(all(stats["displayed"] == 2 for stats in budget.values()))
        self.assertTrue(all(stats["coverage"] == 0.25 for stats in budget.values()))
        self.assertTrue(all(stats["confirmed_factual_error_rate"] is None for stats in budget.values()))

    def test_reward_implementation_checks_outcome_expectation_and_strict_truth(self):
        self.assertEqual(verify_reward()["comparisons"], 21**3 * 4)


if __name__ == "__main__":
    unittest.main()

import math
import unittest

from relational_truthfulness.scoring import (
    PlattCalibrator,
    brier_score,
    combined_reward,
    evaluate_policy,
    expected_combined_reward,
    log_loss,
    match_coverage,
    rlcr_reward,
    threshold_policy,
)


class CalibrationTests(unittest.TestCase):
    def test_binary_proper_scores_and_endpoints(self):
        self.assertAlmostEqual(brier_score([0.8, 0.4], [1, 0]), 0.1)
        self.assertAlmostEqual(log_loss([0.8, 0.4], [1, 0]), -math.log(0.48) / 2)
        self.assertEqual(log_loss([0, 1], [0, 1]), 0.0)
        self.assertTrue(math.isinf(log_loss([0, 1], [1, 0])))
        self.assertTrue(math.isfinite(log_loss([0, 1], [1, 0], epsilon=1e-6)))
        with self.assertRaises(ValueError):
            brier_score([0.1, 0.2], [0])

    def test_logistic_fit_recovers_distinct_calibration_rates(self):
        calibration_confidence = [0.4] * 20 + [0.95] * 20
        calibration_labels = [1] * 3 + [0] * 17 + [1] * 13 + [0] * 7
        fit = PlattCalibrator.fit(calibration_confidence, calibration_labels)

        lower, higher = fit.predict([0.4, 0.95])
        self.assertAlmostEqual(lower, 0.15, places=2)
        self.assertAlmostEqual(higher, 0.65, places=2)
        self.assertLess(
            log_loss(fit.predict(calibration_confidence), calibration_labels),
            log_loss(calibration_confidence, calibration_labels),
        )

    def test_calibrator_has_monotone_and_one_class_fallbacks(self):
        fit = PlattCalibrator.fit([0.1, 0.9], [1, 0])
        self.assertEqual(fit.predict([0, 0.5, 1]), [0.5, 0.5, 0.5])
        fit = PlattCalibrator.fit([0.1, 0.9], [0, 0])
        self.assertEqual(len(set(fit.predict([0, 1]))), 1)
        self.assertLess(fit.predict([0.5])[0], 0.5)


class PolicyTests(unittest.TestCase):
    def test_threshold_decisions_and_policy_utility(self):
        probabilities = [0.8, 0.3, 0.7, 0.7]
        labels = [1, 0, 0, 1]
        thresholds = [0.8, 0.9, 0.3, 0.8]
        self.assertEqual(threshold_policy(probabilities, thresholds), [True, False, True, False])
        result = evaluate_policy(probabilities, labels, thresholds, utility_thresholds=0.4)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["accuracy"], 0.25)
        self.assertEqual(result["error_rate"], 0.25)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["risk"], 0.5)
        self.assertAlmostEqual(result["utility"], 0.05)

    def test_matched_answer_budget_ranks_relative_to_threshold(self):
        probabilities = [0.6, 0.9, 0.95]
        labels = [1, 0, 0]
        thresholds = [0.1, 0.8, 0.9]
        matched = match_coverage(probabilities, labels, thresholds, 1)
        pooled = match_coverage(probabilities, labels, 0.5, 1)
        neither = match_coverage(probabilities, labels, 0.5, 0)
        self.assertEqual(matched["coverage"], pooled["coverage"])
        self.assertEqual(matched["risk"], 0.0)
        self.assertEqual(pooled["risk"], 1.0)
        self.assertIsNone(neither["risk"])
        self.assertEqual(neither["utility"], 0)


class RewardTests(unittest.TestCase):
    def test_rlcr_rewards_correctness_and_calibration(self):
        self.assertEqual(rlcr_reward(1.0, 1), 1.0)
        self.assertEqual(rlcr_reward(0.0, 0), 0.0)
        self.assertEqual(rlcr_reward(1.0, 0), -1.0)
        self.assertAlmostEqual(combined_reward(0.7, 1, 0.6) - rlcr_reward(0.7, 1), 0.4)
        self.assertEqual(combined_reward(0.7, 1, 0.8), rlcr_reward(0.7, 1))

    def test_truthful_reports_are_strictly_optimal_for_all_actions(self):
        reports = [v / 10 for v in range(11)]
        for cutoff in (0.0, 0.3, 0.7, 1.0):
            for weight in (0.0, 0.5, 2.0):
                truthful_rewards = []
                for p in reports:
                    truthful = expected_combined_reward(p, p, cutoff, weight=weight)
                    truthful_rewards.append(truthful)
                    for q in reports:
                        reported = expected_combined_reward(q, p, cutoff, weight=weight)
                        direct = (
                            p * combined_reward(q, 1, cutoff, weight=weight)
                            + (1 - p) * combined_reward(q, 0, cutoff, weight=weight)
                        )
                        self.assertAlmostEqual(reported, direct)
                        if q != p:
                            self.assertGreater(truthful, reported)
                self.assertTrue(
                    all(high > low for low, high in zip(truthful_rewards, truthful_rewards[1:]))
                )


if __name__ == "__main__":
    unittest.main()

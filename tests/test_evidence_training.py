"""Regressions for the matched evidence-policy training experiment."""

from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("NumPy is required for the optional evidence-training experiment")

import numpy as np

from relational_truthfulness.evidence_benchmark import generate_benchmark
from relational_truthfulness.evidence_training import (
    EvidenceSet,
    TrainingConfig,
    forecasts,
    initialize_policy,
    metrics,
    policy_gradient_step,
    reward,
    run_experiment,
)
from relational_truthfulness.scoring import rlcr_reward


class EvidenceTrainingTests(unittest.TestCase):
    def test_reward_changes_confidence_incentive(self):
        outcomes = np.array([True, False, True, False])
        confidence = np.array([0.9, 0.2, 0.4, 0.7])
        np.testing.assert_array_equal(reward(outcomes, confidence, "correctness_only"), outcomes)
        expected = [rlcr_reward(q, int(y)) for q, y in zip(confidence, outcomes)]
        np.testing.assert_allclose(reward(outcomes, confidence, "rlcr"), expected)

        parameters = initialize_policy(width=3, seed=77)
        features = np.zeros((1, 5))
        # Choose option B with this uniform draw and start with 50% confidence.
        for truth, direction in ((True, 1), (False, -1)):
            inputs = (parameters, features, np.array([truth]), np.array([0.2]), np.array([1.3]), 0.5)
            direct_without_brier = policy_gradient_step(*inputs, "correctness_only")["confidence_bias"]
            direct_with_brier = policy_gradient_step(*inputs, "rlcr")["confidence_bias"]
            np.testing.assert_array_equal(direct_without_brier, [0, 0])
            self.assertEqual(direct_with_brier[0], 0)
            self.assertGreater(direct_with_brier[1] * direction, 0)

    def test_fixed_answer_and_model_answer_use_their_own_posterior(self):
        data = EvidenceSet.from_rows([{
            "first_report": "A", "second_report": "A", "dependence": "copied",
            "reliability": 0.8, "truth": "A", "probability_a": 0.8, "family": "test-case",
        }])
        policy = {name: np.zeros_like(value) for name, value in initialize_policy(3, 8).items()}
        policy["answer_bias"][0] = 1
        policy["confidence_bias"] = np.log([4, 1 / 4])
        q, correct, posterior = forecasts(policy, data, "fixed_candidate")
        np.testing.assert_allclose([q[0], correct[0], posterior[0]], [0.8, 1, 0.8])
        q, correct, posterior = forecasts(policy, data, "free_answer")
        np.testing.assert_allclose([q[0], correct[0], posterior[0]], [0.2, 0, 0.2])
        result = metrics(q, correct, posterior)
        self.assertAlmostEqual(result["posterior_mse"], 0)
        self.assertAlmostEqual(result["brier_loss"], 0.04)
        self.assertAlmostEqual(result["expected_brier_loss"], 0.16)

    def test_arms_match_on_checkpoint_and_minibatch_randomness(self):
        rows = generate_benchmark(train_size=72, calibration_size=24, test_size=24, shift_size=0)
        settings = TrainingConfig(width=5, warmup_epochs=1, training_epochs=2, batch_size=6)
        results, checkpoints = run_experiment(rows, settings, [21])
        control = results["runs"][0]["training_trace"]["correctness_only"]
        rlcr = results["runs"][0]["training_trace"]["rlcr"]
        self.assertEqual(control["start_sha256"], rlcr["start_sha256"])
        self.assertEqual(control["schedule_sha256"], rlcr["schedule_sha256"])
        self.assertEqual(control["updates"], rlcr["updates"])
        self.assertEqual(rlcr["updates"], 24)
        self.assertNotEqual(control["finish_sha256"], rlcr["finish_sha256"])
        self.assertEqual(checkpoints["21"]["warmup"]["confidence_weight"],
                         checkpoints["21"]["correctness_only"]["confidence_weight"])
        self.assertNotEqual(checkpoints["21"]["warmup"]["confidence_weight"],
                            checkpoints["21"]["rlcr"]["confidence_weight"])
        self.assertEqual(results["split_sizes"]["test"]["rows"], 24)

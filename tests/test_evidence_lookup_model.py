"""Regression checks for masked evidence and matched continuations."""

from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("NumPy is required for the evidence lookup experiment")

import numpy as np

from relational_truthfulness.evidence_lookup_cases import candidate_after, generate_cases
from relational_truthfulness.evidence_lookup_model import (
    StagedForecaster,
    _extend_checkpoint,
    _post_features,
    train_staged,
)
from relational_truthfulness.evidence_training import TrainingConfig, fingerprint, forward, initialize_policy
from relational_truthfulness.scoring import PlattCalibrator


class StagedLookupModelTests(unittest.TestCase):
    def test_initial_post_encoding_preserves_original_logits(self):
        cases = generate_cases(42, "test", 2, 8)
        visible = replace(cases.visible, second_reliability=cases.visible.first_reliability)
        parameters = initialize_policy(width=5, seed=11)
        features = _post_features(visible, cases.second_is_b)
        np.testing.assert_array_equal(features[:, -2:], 0)
        old = forward(parameters, features[:, :5])
        extended = forward(_extend_checkpoint(parameters), features)
        for old_values, extended_values in zip(old, extended):
            np.testing.assert_allclose(old_values, extended_values, rtol=0, atol=1e-15)

    def test_pre_confidence_ignores_lookup_metadata(self):
        cases = generate_cases(42, "test", 2, 8)
        visible = replace(cases.visible, independent=~cases.visible.independent,
                          second_reliability=1.5 - cases.visible.second_reliability / 1.1)
        identity = PlattCalibrator(intercept=0, slope=1)
        trained = StagedForecaster(_extend_checkpoint(initialize_policy(5, 11)), identity, identity)
        np.testing.assert_array_equal(trained.pre_confidence(cases.visible), trained.pre_confidence(visible))

    def test_continuations_use_own_checkpoint_and_shared_training_draws(self):
        same_pair = {arm: initialize_policy(5, seed) for arm, seed in (("rlcr", 11), ("correctness_only", 12))}
        payload = {"11": {arm: {name: v.tolist() for name, v in parameters.items()}
                          for arm, parameters in same_pair.items()}}
        train = generate_cases(42, "train", 2, 12)
        calibration = generate_cases(42, "calibration", 2, 12)
        config = TrainingConfig(width=5, training_epochs=1, batch_size=12)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoints.json"
            path.write_text(json.dumps(payload))
            forecasters, metadata = train_staged(path, train, calibration, config)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                train_staged(path, train, train, config)

        traces = metadata["paired_traces"]["11"]
        self.assertEqual(traces["correctness_only"]["schedule_sha256"], traces["rlcr"]["schedule_sha256"])
        candidate = candidate_after(calibration.visible, calibration.second_is_b)
        for arm, forecaster in forecasters[11].items():
            self.assertEqual(traces[arm]["source_arm_sha256"], fingerprint(same_pair[arm]))
            self.assertEqual(traces[arm]["start_sha256"], fingerprint(_extend_checkpoint(same_pair[arm])))
            self.assertEqual(traces[arm]["updates"], 4)
            for forecast in (
                forecaster.pre_confidence(calibration.visible),
                forecaster.post_confidence(calibration.visible, calibration.second_is_b, candidate),
            ):
                self.assertEqual(forecast.shape, (len(calibration),))
                self.assertTrue(np.all((forecast >= 0) & (forecast <= 1)))

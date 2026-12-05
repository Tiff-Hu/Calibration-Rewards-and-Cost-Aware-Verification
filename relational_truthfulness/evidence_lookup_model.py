"""Continue matched checkpoint pairs for confidence before and after a lookup."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from relational_truthfulness.evidence_lookup_cases import candidate_after
from relational_truthfulness.evidence_training import (
    ARMS,
    TrainingConfig,
    fingerprint,
    forward,
    sigmoid,
    train_policy,
)
from relational_truthfulness.scoring import PlattCalibrator


def _pre_features(visible):
    """Encode only the first report and its reliability before a lookup."""
    missing = np.zeros(len(visible))
    return np.column_stack((
        2 * visible.first_is_b - 1,
        missing,
        missing,
        missing,
        (visible.first_reliability - 0.75) / 0.15,
        np.ones(len(visible)),
        missing,
    ))


def _post_features(visible, second_is_b):
    """The original five features followed by absence and reliability change."""
    second_is_b = np.asarray(second_is_b, dtype=bool)
    if second_is_b.shape != visible.first_is_b.shape:
        raise ValueError("Provide one revealed report per lookup case")
    return np.column_stack((
        2 * visible.first_is_b - 1,
        2 * second_is_b - 1,
        2 * visible.independent - 1,
        2 * (visible.first_is_b == second_is_b) - 1,
        (visible.first_reliability - 0.75) / 0.15,
        np.zeros(len(visible)),
        (visible.second_reliability - visible.first_reliability) / 0.15,
    ))


def _extend_checkpoint(parameters):
    """Leave existing weights intact and initially ignore the two new features."""
    extended = {name: np.array(value, dtype=float) for name, value in parameters.items()}
    encoder = extended["encoder_weight"]
    if encoder.ndim != 2 or encoder.shape[0] != 5:
        raise ValueError("Expected a checkpoint from the five-feature evidence policy")
    extended["encoder_weight"] = np.pad(encoder, ((0, 2), (0, 0)))
    return extended


def _raw_confidence(parameters, features, candidate_is_b):
    candidate = np.asarray(candidate_is_b, dtype=bool)
    if candidate.shape != (len(features),):
        raise ValueError("Provide one candidate per lookup case")
    _, _, confidence_logits = forward(parameters, features)
    return sigmoid(confidence_logits[np.arange(len(features)), candidate.astype(int)])


@dataclass(frozen=True)
class StagedForecaster:
    parameters: dict[str, np.ndarray]
    pre_calibrator: PlattCalibrator
    post_calibrator: PlattCalibrator

    def pre_confidence(self, visible, calibrated=True):
        raw = _raw_confidence(self.parameters, _pre_features(visible), visible.first_is_b)
        return np.asarray(self.pre_calibrator.predict(raw)) if calibrated else raw

    def post_confidence(self, visible, second_is_b, candidate_is_b, calibrated=True):
        raw = _raw_confidence(self.parameters, _post_features(visible, second_is_b), candidate_is_b)
        return np.asarray(self.post_calibrator.predict(raw)) if calibrated else raw


@dataclass(frozen=True)
class _TrainingRows:
    features: np.ndarray
    truth_is_b: np.ndarray

    def __len__(self):
        return len(self.truth_is_b)


def train_staged(checkpoints_path, train, calibration, config=TrainingConfig()):
    """Use the original rewards and shared minibatch draws on paired continuations."""
    if (set(train.visible.ids) & set(calibration.visible.ids)
            or set(train.visible.families) & set(calibration.visible.families)):
        raise ValueError("Training and calibration must use disjoint case families")

    checkpoint_bytes = Path(checkpoints_path).read_bytes()
    originals = json.loads(checkpoint_bytes)
    if not originals:
        raise ValueError("Provide at least one checkpoint pair")
    training = _TrainingRows(
        np.vstack((_pre_features(train.visible), _post_features(train.visible, train.second_is_b))),
        np.tile(train.truth_is_b, 2),
    )
    cal_pre = _pre_features(calibration.visible)
    cal_post = _post_features(calibration.visible, calibration.second_is_b)
    first = calibration.visible.first_is_b
    second_candidate = candidate_after(calibration.visible, calibration.second_is_b)
    pre_labels = first == calibration.truth_is_b
    post_labels = second_candidate == calibration.truth_is_b

    forecasters, traces = {}, {}
    for seed, pair in sorted(originals.items(), key=lambda item: int(item[0])):
        forecasters[int(seed)] = {}
        traces[seed] = {}
        for arm in ARMS:
            initial = _extend_checkpoint(pair[arm])
            parameters, trace = train_policy(initial, training, config, int(seed), arm)
            pre = PlattCalibrator.fit(_raw_confidence(parameters, cal_pre, first), pre_labels)
            post = PlattCalibrator.fit(_raw_confidence(parameters, cal_post, second_candidate), post_labels)
            forecasters[int(seed)][arm] = StagedForecaster(parameters, pre, post)
            traces[seed][arm] = {
                **trace,
                "source_arm_sha256": fingerprint({name: np.asarray(value) for name, value in pair[arm].items()}),
                "pre_calibrator": asdict(pre),
                "post_calibrator": asdict(post),
            }
        if len({trace["schedule_sha256"] for trace in traces[seed].values()}) != 1:
            raise RuntimeError("The paired continuations did not get the same training schedule")

    metadata = {
        "source_checkpoints_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "configuration": asdict(config),
        "training_cases": len(train),
        "training_rows_per_epoch": len(training),
        "calibration_cases_per_stage": len(calibration),
        "paired_traces": traces,
    }
    return forecasters, metadata

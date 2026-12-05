"""Calibration, selective answering, and rewards for binary factual QA."""

from collections.abc import Iterable
from dataclasses import dataclass
import math
from numbers import Integral, Real


def _probability(value: float) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Expected a probability in [0, 1], got {value!r}")
    return float(value)


def _outcome(value: int) -> int:
    if value not in (0, 1):
        raise ValueError(f"Expected a correctness label of 0 or 1, got {value!r}")
    return int(value)


def _observations(
    probabilities: Iterable[float], outcomes: Iterable[int]
) -> tuple[list[float], list[int]]:
    confidence = [_probability(value) for value in probabilities]
    labels = [_outcome(value) for value in outcomes]
    if not confidence or len(confidence) != len(labels):
        raise ValueError("Scores require a nonempty set of paired probabilities and labels")
    return confidence, labels


def brier_score(probabilities: Iterable[float], outcomes: Iterable[int]) -> float:
    """Mean binary Brier loss, with lower values indicating better forecasts."""
    confidence, labels = _observations(probabilities, outcomes)
    return math.fsum((q - z) ** 2 for q, z in zip(confidence, labels)) / len(labels)


def log_loss(
    probabilities: Iterable[float],
    outcomes: Iterable[int],
    *,
    epsilon: float | None = None,
) -> float:
    """Mean binary log loss in nats. Impossible realized events cost infinity.

    Passing epsilon explicitly clips all probabilities before scoring. That can
    be useful for reporting a finite comparison with models that emit 0 or 1.
    """
    confidence, labels = _observations(probabilities, outcomes)
    if epsilon is not None:
        if not 0 < epsilon < 0.5:
            raise ValueError("Log-loss epsilon must lie between 0 and 0.5")
        upper = min(1 - epsilon, math.nextafter(1.0, 0.0))
        confidence = [min(upper, max(epsilon, q)) for q in confidence]
    losses = []
    for q, z in zip(confidence, labels):
        if z:
            losses.append(-math.log(q) if q else math.inf)
        else:
            losses.append(-math.log1p(-q) if q < 1 else math.inf)
    return math.fsum(losses) / len(labels)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _logit(probability: float) -> float:
    return math.log(probability) - math.log1p(-probability)


def _confidence_feature(probability: float) -> float:
    epsilon = 1e-6
    return _logit(min(1 - epsilon, max(epsilon, probability)))


def _calibration_objective(
    intercept: float,
    slope: float,
    features: list[float],
    labels: list[int],
    regularization: float,
) -> float:
    error_logits = [(1 - 2 * z) * (intercept + slope * x) for x, z in zip(features, labels)]
    loss = math.fsum(
        max(logit, 0) + math.log1p(math.exp(-abs(logit))) for logit in error_logits
    )
    return loss / len(labels) + regularization * slope**2 / 2


@dataclass(frozen=True)
class PlattCalibrator:
    """Monotone logistic recalibration of the log-odds of reported confidence."""

    intercept: float
    slope: float

    @classmethod
    def fit(
        cls, probabilities: Iterable[float], outcomes: Iterable[int]
    ) -> "PlattCalibrator":
        """Fit a log-loss calibrator on labels from a separate calibration set."""
        confidence, labels = _observations(probabilities, outcomes)
        features = [_confidence_feature(q) for q in confidence]
        positive = sum(labels)
        if positive in (0, len(labels)):
            # A one-class sample has no finite logistic maximum likelihood fit.
            return cls(_logit((positive + 0.5) / (len(labels) + 1)), 0.0)

        intercept = _logit(positive / len(labels))
        slope = 0.0
        mean_label = positive / len(labels)
        slope_gradient = math.fsum(x * (mean_label - z) for x, z in zip(features, labels))
        if slope_gradient >= -1e-12:
            # The convex monotone fit is already optimal at the zero-slope boundary.
            return cls(intercept, slope)

        regularization = 1e-4
        current_loss = _calibration_objective(
            intercept, slope, features, labels, regularization
        )
        for _ in range(60):
            intercept_gradient = 0.0
            slope_gradient = regularization * slope * len(labels)
            hessian_intercept = cross_hessian = 0.0
            hessian_slope = regularization * len(labels)
            for x, z in zip(features, labels):
                q = _sigmoid(intercept + slope * x)
                residual = q - z
                curvature = q * (1 - q)
                intercept_gradient += residual
                slope_gradient += residual * x
                hessian_intercept += curvature
                cross_hessian += curvature * x
                hessian_slope += curvature * x * x

            determinant = hessian_intercept * hessian_slope - cross_hessian**2
            if determinant <= 0:
                break
            intercept_step = (
                hessian_slope * intercept_gradient - cross_hessian * slope_gradient
            ) / determinant
            slope_step = (
                hessian_intercept * slope_gradient - cross_hessian * intercept_gradient
            ) / determinant
            if max(abs(intercept_step), abs(slope_step)) <= 1e-8:
                break

            step_size = 1.0
            while step_size >= 2**-20:
                next_intercept = intercept - step_size * intercept_step
                next_slope = max(0.0, slope - step_size * slope_step)
                next_loss = _calibration_objective(
                    next_intercept, next_slope, features, labels, regularization
                )
                if next_loss <= current_loss:
                    intercept, slope, current_loss = next_intercept, next_slope, next_loss
                    break
                step_size /= 2
            else:
                break

        return cls(intercept, slope)

    def predict(self, probabilities: Iterable[float]) -> list[float]:
        return [
            _sigmoid(self.intercept + self.slope * _confidence_feature(_probability(q)))
            for q in probabilities
        ]


def _thresholds(values: float | Iterable[float], count: int) -> list[float]:
    if isinstance(values, Real):
        return [_probability(values)] * count
    thresholds = [_probability(value) for value in values]
    if len(thresholds) != count:
        raise ValueError("Provide one threshold for each probability")
    return thresholds


def threshold_policy(
    probabilities: Iterable[float], thresholds: float | Iterable[float]
) -> list[bool]:
    """Answer when calibrated confidence is at least the assigned threshold."""
    confidence = [_probability(q) for q in probabilities]
    cutoffs = _thresholds(thresholds, len(confidence))
    return [q >= cutoff for q, cutoff in zip(confidence, cutoffs)]


def _policy_metrics(
    decisions: list[bool], labels: list[int], evaluation_thresholds: list[float]
) -> dict[str, int | float | None]:
    n = len(labels)
    answered = sum(decisions)
    correct = sum(z for decision, z in zip(decisions, labels) if decision)
    wrong = answered - correct
    utility = math.fsum(
        z - cutoff
        for decision, z, cutoff in zip(decisions, labels, evaluation_thresholds)
        if decision
    )
    return {
        "n": n,
        "answered": answered,
        "correct": correct,
        "incorrect": wrong,
        "abstained": n - answered,
        "coverage": answered / n,
        "risk": wrong / answered if answered else None,
        "accuracy_given_answered": correct / answered if answered else None,
        "accuracy": correct / n,
        "error_rate": wrong / n,
        "utility": utility / n,
    }


def evaluate_policy(
    probabilities: Iterable[float],
    outcomes: Iterable[int],
    thresholds: float | Iterable[float],
    *,
    utility_thresholds: float | Iterable[float] | None = None,
) -> dict[str, int | float | None]:
    """Apply a threshold policy and score each answered item as z minus cutoff.

    Set the same utility_thresholds across policies for a utility comparison
    under common evaluation preferences. An abstention has zero net utility.
    """
    confidence, labels = _observations(probabilities, outcomes)
    cutoffs = _thresholds(thresholds, len(labels))
    evaluation = (
        cutoffs if utility_thresholds is None else _thresholds(utility_thresholds, len(labels))
    )
    return _policy_metrics(threshold_policy(confidence, cutoffs), labels, evaluation)


def match_coverage(
    probabilities: Iterable[float],
    outcomes: Iterable[int],
    thresholds: float | Iterable[float],
    answered: int,
    *,
    utility_thresholds: float | Iterable[float] | None = None,
) -> dict[str, int | float | None]:
    """Apply an exact answer budget by ranking each candidate's confidence margin."""
    confidence, labels = _observations(probabilities, outcomes)
    if not isinstance(answered, Integral) or not 0 <= answered <= len(labels):
        raise ValueError("The answer budget must be a whole number between zero and the candidate count")
    cutoffs = _thresholds(thresholds, len(labels))
    evaluation = (
        cutoffs if utility_thresholds is None else _thresholds(utility_thresholds, len(labels))
    )
    margins = [q - cutoff for q, cutoff in zip(confidence, cutoffs)]
    ranked = sorted(range(len(labels)), key=margins.__getitem__, reverse=True)
    selected = set(ranked[:answered])
    return _policy_metrics([i in selected for i in range(len(labels))], labels, evaluation)


def rlcr_reward(confidence: float, outcome: int) -> float:
    """Reward candidate correctness and use negative Brier loss for confidence."""
    q, z = _probability(confidence), _outcome(outcome)
    return z - (q - z) ** 2


def _utility_weight(weight: float) -> float:
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("The utility weight must be finite and nonnegative")
    return weight


def combined_reward(
    confidence: float, outcome: int, threshold: float, *, weight: float = 1.0
) -> float:
    """Add answer utility to RLCR, with zero action utility for abstaining."""
    q, z, t = _probability(confidence), _outcome(outcome), _probability(threshold)
    action_utility = (z - t) if q >= t else 0.0
    return rlcr_reward(q, z) + _utility_weight(weight) * action_utility


def expected_combined_reward(
    confidence: float,
    correctness_probability: float,
    threshold: float,
    *,
    weight: float = 1.0,
) -> float:
    """Expected combined reward under the belief that the candidate is correct with p."""
    q = _probability(confidence)
    p = _probability(correctness_probability)
    t = _probability(threshold)
    action_utility = (p - t) if q >= t else 0.0
    return p**2 - (q - p) ** 2 + _utility_weight(weight) * action_utility


def verification_reward(
    confidence: float,
    outcome: int,
    threshold: float,
    *,
    reliance: float,
    checked: bool,
    cost: float,
    weight: float = 1.0,
    display_override: bool | None = None,
) -> float:
    """Score the final report with reliance and cost fixed independently of it."""
    q, z, t = _probability(confidence), _outcome(outcome), _probability(threshold)
    decision_weight = _probability(reliance) * _utility_weight(weight)
    check_cost = _utility_weight(cost)
    show = q >= t if display_override is None else display_override
    return rlcr_reward(q, z) + decision_weight * show * (z - t) - checked * check_cost


def expected_verification_reward(
    confidence: float,
    belief: float,
    threshold: float,
    *,
    reliance: float,
    checked: bool,
    cost: float,
    weight: float = 1.0,
    display_override: bool | None = None,
) -> float:
    """Expected verification reward conditional on the acquired evidence."""
    q, p, t = _probability(confidence), _probability(belief), _probability(threshold)
    decision_weight = _probability(reliance) * _utility_weight(weight)
    check_cost = _utility_weight(cost)
    show = q >= t if display_override is None else display_override
    return p**2 - (q - p) ** 2 + decision_weight * show * (p - t) - checked * check_cost

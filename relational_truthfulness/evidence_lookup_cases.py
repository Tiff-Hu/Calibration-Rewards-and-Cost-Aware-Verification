"""Synthetic evidence pairs with a second report hidden until lookup."""

from dataclasses import dataclass
import hashlib

import numpy as np


FIRST_RELIABILITIES = (0.60, 0.68, 0.74, 0.80, 0.86, 0.92)
SECOND_RELIABILITIES = (0.58, 0.68, 0.78, 0.88, 0.94)
FAMILY_COPY_RATES = (0.15, 0.25, 0.35)


@dataclass(frozen=True)
class VisibleCases:
    """First reports and metadata available to every lookup allocator."""

    first_is_b: np.ndarray
    first_reliability: np.ndarray
    second_reliability: np.ndarray
    independent: np.ndarray
    families: np.ndarray
    ids: np.ndarray

    def __len__(self):
        return len(self.ids)


@dataclass(frozen=True)
class LookupCases:
    """The benchmark owns these unrevealed reports and correctness labels."""

    visible: VisibleCases
    second_is_b: np.ndarray
    truth_is_b: np.ndarray

    def __len__(self):
        return len(self.visible)


def generate_cases(seed: int, split: str, family_count: int, cases_per_family: int) -> LookupCases:
    """Sample independent binary truths and reports within disjoint seeded families.

    Each family draws a copy rate. Cases then draw source metadata independently
    of their truth, which keeps the first report's reliability equal to its
    pre-check correctness probability. Independent reports make independent
    mistakes given the truth. Copies repeat the first report even when it is wrong.
    """
    if not split or family_count < 1 or cases_per_family < 1:
        raise ValueError("A named split must contain at least one nonempty family")

    split_seed = int.from_bytes(hashlib.sha256(f"{seed}:{split}".encode()).digest(), "big")
    rng = np.random.default_rng(split_seed)
    total = family_count * cases_per_family
    family_names = [f"{split}-{seed}-{index:03d}" for index in range(family_count)]
    families = np.repeat(family_names, cases_per_family)
    ids = np.array([f"{name}-{index:03d}" for name in family_names
                    for index in range(cases_per_family)])

    copy_rates = np.repeat(rng.choice(FAMILY_COPY_RATES, size=family_count), cases_per_family)
    independent = rng.random(total) >= copy_rates
    first_reliability = rng.choice(FIRST_RELIABILITIES, size=total)
    second_reliability = np.where(independent, rng.choice(SECOND_RELIABILITIES, size=total),
                                  first_reliability)

    truth_is_b = rng.random(total) < 0.5
    first_is_b = np.logical_xor(truth_is_b, rng.random(total) >= first_reliability)
    independent_report = np.logical_xor(truth_is_b, rng.random(total) >= second_reliability)
    second_is_b = np.where(independent, independent_report, first_is_b)

    for array in (first_is_b, first_reliability, second_reliability, independent,
                  families, ids, second_is_b, truth_is_b):
        array.setflags(write=False)
    visible = VisibleCases(first_is_b, first_reliability, second_reliability, independent,
                           families, ids)
    return LookupCases(visible, second_is_b, truth_is_b)


def _probabilities(first_probability, second_reliability):
    prior = np.asarray(first_probability, dtype=float)
    reliability = np.asarray(second_reliability, dtype=float)
    if np.any(~np.isfinite(prior) | (prior < 0) | (prior > 1)):
        raise ValueError("First-report probabilities must lie between zero and one")
    if np.any(~np.isfinite(reliability) | (reliability <= 0.5) | (reliability >= 1)):
        raise ValueError("Second-report reliabilities must be strictly between 0.5 and one")
    return prior, reliability


def agreement_probability(first_probability, second_reliability, independent):
    """Return the pre-check chance that the second report repeats the same answer."""
    prior, reliability = _probabilities(first_probability, second_reliability)
    agrees = prior * reliability + (1 - prior) * (1 - reliability)
    return np.where(independent, agrees, 1.0)


def posterior_first(first_probability, second_reliability, independent, agrees):
    """Return the chance the first answer is right once the second report is seen.

    For vectorized counterfactual evaluation, the impossible copy/disagreement
    branch returns the unchanged prior. Its probability is zero.
    """
    prior, reliability = _probabilities(first_probability, second_reliability)
    likelihood = np.where(agrees, reliability, 1 - reliability)
    joint_correct = prior * likelihood
    posterior = joint_correct / (joint_correct + (1 - prior) * (1 - likelihood))
    return np.where(independent, posterior, prior)


def candidate_after(visible: VisibleCases, second_is_b):
    """Use the stronger report when independent sources disagree, keeping first ties."""
    stronger = visible.independent & (visible.second_reliability > visible.first_reliability)
    return np.where(stronger, second_is_b, visible.first_is_b)

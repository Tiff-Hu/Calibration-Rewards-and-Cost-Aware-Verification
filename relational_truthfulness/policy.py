"""Replay answer policies on fixed SimpleQA candidates and PRISM profiles."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
from numbers import Real
import random
from statistics import fmean

from .scoring import (
    PlattCalibrator,
    brier_score,
    combined_reward,
    expected_combined_reward,
    log_loss,
)


LOG_EPSILON = 1e-6
THRESHOLD_ANCHORS = (0.10, 0.25, 0.50, 0.75, 0.90)
THRESHOLD_SPREAD = 0.30
MATCHED_COVERAGE_ANCHOR = 0.25
ANSWER_BUDGETS = (0.10, 0.25, 0.50, 0.75)
GRADES = {
    "A": "CORRECT",
    "B": "INCORRECT",
    "C": "NOT_ATTEMPTED",
    "CORRECT": "CORRECT",
    "INCORRECT": "INCORRECT",
    "NOT_ATTEMPTED": "NOT_ATTEMPTED",
    "NOT_CORRECT": "NOT_CORRECT",
    "JUDGE_ERROR": "JUDGE_ERROR",
    None: "JUDGE_ERROR",
}


def _stable_key(seed, purpose, identifier):
    return sha256(f"{seed}\0{purpose}\0{identifier}".encode()).digest()


@dataclass(frozen=True)
class Candidate:
    question_id: str
    model: str
    topic: str | None
    grade: str
    confidence: float | None
    confidence_status: str
    valid_candidate: bool

    @property
    def can_display(self):
        """Use only information that is available before factual grading."""
        return self.valid_candidate and self.confidence_status == "reported"

    @property
    def can_score_confidence(self):
        return self.can_display and self.grade != "JUDGE_ERROR"

    @property
    def correctness(self):
        if self.grade == "JUDGE_ERROR":
            raise ValueError("An ungraded candidate has no observed outcome")
        return int(self.grade == "CORRECT")


def _candidate(row):
    question_id, model = row["question_id"], row["model"]
    if any(not isinstance(value, str) or not value.strip() for value in (question_id, model)):
        raise ValueError("A candidate needs a nonempty string question_id and model")
    grade = row.get("grade")
    if grade not in GRADES:
        raise ValueError(f"Unknown grade {grade!r} for {model}, question {question_id}")
    valid = row.get("valid_candidate", True)
    fallback = row.get("confidence_is_fallback", False)
    if not isinstance(valid, bool) or not isinstance(fallback, bool):
        raise ValueError("Candidate validity and fallback indicators must be booleans")
    confidence = row.get("confidence")
    numeric = (
        isinstance(confidence, Real)
        and not isinstance(confidence, bool)
        and math.isfinite(confidence)
        and 0 <= confidence <= 1
    )
    if fallback:
        status = "source_fallback"
    elif numeric:
        status = "reported"
    else:
        status = "missing" if confidence is None else "invalid"
    return Candidate(
        question_id, model, row.get("topic"), GRADES[grade],
        float(confidence) if numeric else None, status, valid,
    )


def _score(value):
    if value is None:
        return None
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0 <= value <= 100
    ):
        raise ValueError(f"Profile factuality scores must lie in [0, 100], got {value!r}")
    return float(value)


def _score_ranks(scores):
    """Return midpoint percentile ranks, with tied scores sharing a rank."""
    counts = Counter(score for score in scores if score is not None)
    size, seen = sum(counts.values()), 0
    ranks = {}
    for score, count in sorted(counts.items()):
        ranks[score] = (seen + count / 2) / size
        seen += count
    return ranks


def _assign_profiles(question_ids, profiles, seed):
    history, survey = {}, {}
    for profile in profiles:
        user_id = profile["user_id"]
        if not isinstance(user_id, str) or not user_id.strip() or user_id in history:
            raise ValueError(f"Profile user_id must be unique and nonempty, got {user_id!r}")
        history[user_id] = _score(profile.get("history_score", profile.get("estimated_factuality")))
        survey[user_id] = _score(profile.get("survey_score", profile.get("stated_factuality")))

    users = sorted(
        (user_id for user_id, score in history.items() if score is not None),
        key=lambda user_id: _stable_key(seed, "profile", user_id),
    )
    if not users:
        raise ValueError("Policy replay requires at least one profile with an estimated history score")
    history_ranks = _score_ranks(history[user_id] for user_id in users)
    survey_ranks = _score_ranks(survey[user_id] for user_id in users)
    questions = sorted(question_ids, key=lambda question_id: _stable_key(seed, "assign", question_id))
    assigned_users = [users[index % len(users)] for index in range(len(questions))]
    donor_ids = _shuffle_assignments(assigned_users, users)
    assignments = []
    for question_id, user_id, donor in zip(questions, assigned_users, donor_ids):
        assignments.append({
            "question_id": question_id,
            "profile_id": user_id,
            "shuffled_profile_id": donor,
            "history_rank": history_ranks[history[user_id]],
            "survey_rank": survey_ranks.get(survey[user_id]),
            "shuffled_history_rank": history_ranks[history[donor]] if donor else None,
        })
    return assignments


def _shuffle_assignments(assigned_users, users):
    """Use different-user donors, preserving assigned frequencies when feasible."""
    max_occurrences = max(Counter(assigned_users).values())
    if 2 * max_occurrences <= len(assigned_users):
        random_order = {profile: position for position, profile in enumerate(users)}
        grouped = sorted(range(len(assigned_users)), key=lambda index: random_order[assigned_users[index]])
        rotated = grouped[max_occurrences:] + grouped[:max_occurrences]
        donors = dict(zip(grouped, (assigned_users[index] for index in rotated)))
        return [donors[index] for index in range(len(assigned_users))]

    # A tiny assignment set may not have enough different users for a derangement.
    donors = dict(zip(users, users[1:] + users[:1])) if len(users) > 1 else {}
    return [donors.get(user_id) for user_id in assigned_users]


def _counts(rows):
    grade_counts = Counter(row.grade for row in rows)
    confidence_counts = Counter(row.confidence_status for row in rows)
    graded = len(rows) - grade_counts["JUDGE_ERROR"]
    observed = [row for row in rows if row.can_display]
    scored = [row for row in rows if row.can_score_confidence]
    return {
        "scheduled": len(rows),
        "valid_candidates": sum(row.valid_candidate for row in rows),
        "grade_counts": {grade: grade_counts[grade] for grade in sorted(set(GRADES.values()))},
        "confidence_status": {
            status: confidence_counts[status] for status in ("reported", "missing", "invalid", "source_fallback")
        },
        "eligible_before_grading": len(observed),
        "scored_confidence_reports": len(scored),
        "confirmed_forced_correct_rate": grade_counts["CORRECT"] / len(rows) if rows else None,
        "forced_correct_rate_given_graded": grade_counts["CORRECT"] / graded if graded else None,
    }


def _proper_scores(confidence, outcomes):
    if not outcomes:
        return None
    return {
        "brier": brier_score(confidence, outcomes),
        "log_loss": log_loss(confidence, outcomes, epsilon=LOG_EPSILON),
        "mean_confidence": fmean(confidence),
        "fraction_correct": fmean(outcomes),
    }


def _reliability_bins(confidence, outcomes):
    bins = defaultdict(list)
    for q, z in zip(confidence, outcomes):
        bins[min(9, int(q * 10))].append((q, z))
    return [
        {
            "lower": index / 10,
            "upper": (index + 1) / 10,
            "n": len(values),
            "mean_confidence": fmean(q for q, _ in values),
            "fraction_correct": fmean(z for _, z in values),
        }
        for index, values in sorted(bins.items())
    ]


def _confidence_comparison(raw, calibrated, outcomes, bootstrap_samples, seed):
    if not outcomes:
        return None
    differences = []
    for q_raw, q_calibrated, z in zip(raw, calibrated, outcomes):
        raw_probability = q_raw if z else 1 - q_raw
        calibrated_probability = q_calibrated if z else 1 - q_calibrated
        differences.append((
            (q_calibrated - z) ** 2 - (q_raw - z) ** 2,
            math.log(min(1 - LOG_EPSILON, max(LOG_EPSILON, raw_probability)))
            - math.log(min(1 - LOG_EPSILON, max(LOG_EPSILON, calibrated_probability))),
        ))

    n = len(differences)
    sampled_brier, sampled_log_loss = [], []
    rng = random.Random(seed)
    for _ in range(bootstrap_samples):
        sample = rng.choices(differences, k=n)
        sampled_brier.append(fmean(row[0] for row in sample))
        sampled_log_loss.append(fmean(row[1] for row in sample))

    def interval(sample):
        if not sample:
            return None
        sample.sort()
        return [sample[round((len(sample) - 1) * probability)] for probability in (0.025, 0.975)]

    return {
        "n": n,
        "brier": {"difference": fmean(row[0] for row in differences), "ci95": interval(sampled_brier)},
        "log_loss": {"difference": fmean(row[1] for row in differences), "ci95": interval(sampled_log_loss)},
    }


def _fit_calibration(fit_rows, test_rows, *, bootstrap_samples, seed):
    fitting = [row for row in fit_rows if row.can_score_confidence]
    testing = [row for row in test_rows if row.can_score_confidence]
    outcomes = [row.correctness for row in testing]
    raw = [row.confidence for row in testing]
    measurements = {
        "fit_n": len(fitting),
        "test_n": len(testing),
        "raw": _proper_scores(raw, outcomes),
        "raw_reliability": _reliability_bins(raw, outcomes),
        "calibrated": None,
        "calibrated_reliability": None,
        "constant_reference": None,
        "calibrated_minus_raw": None,
    }
    if not fitting:
        return None, measurements

    fit_outcomes = [row.correctness for row in fitting]
    calibrator = PlattCalibrator.fit((row.confidence for row in fitting), fit_outcomes)
    calibrated = calibrator.predict(raw)
    training_prior = (sum(fit_outcomes) + 0.5) / (len(fit_outcomes) + 1)
    measurements.update({
        "calibrator": {"intercept": calibrator.intercept, "slope": calibrator.slope},
        "calibrated": _proper_scores(calibrated, outcomes),
        "calibrated_reliability": _reliability_bins(calibrated, outcomes),
        "constant_reference": _proper_scores([training_prior] * len(outcomes), outcomes),
        "calibrated_minus_raw": _confidence_comparison(raw, calibrated, outcomes, bootstrap_samples, seed),
    })
    return calibrator, measurements


def _threshold(anchor, rank, *, spread=THRESHOLD_SPREAD):
    if rank is None:
        return anchor
    return max(0.0, min(1.0, anchor + spread * (rank - 0.5)))


def _display_metrics(rows, eligible_count, displayed):
    total = len(rows)
    grades = Counter(row.grade for row in displayed)
    substantive = grades["CORRECT"] + grades["INCORRECT"]
    noncorrect = grades["INCORRECT"] + grades["NOT_ATTEMPTED"] + grades["NOT_CORRECT"]
    graded = grades["CORRECT"] + noncorrect
    binary_grades = any(row.grade == "NOT_CORRECT" for row in rows)
    return {
        "scheduled": total,
        "eligible": eligible_count,
        "displayed": len(displayed),
        "withheld_by_threshold": eligible_count - len(displayed),
        "unavailable_before_threshold": total - eligible_count,
        "displayed_correct": grades["CORRECT"],
        "displayed_incorrect": grades["INCORRECT"],
        "displayed_not_attempted": grades["NOT_ATTEMPTED"],
        "displayed_noncorrect_binary_grade": grades["NOT_CORRECT"],
        "displayed_noncorrect": noncorrect,
        "displayed_judge_error": grades["JUDGE_ERROR"],
        "coverage": len(displayed) / total if total else None,
        "confirmed_correct_rate": grades["CORRECT"] / total if total else None,
        "confirmed_noncorrect_rate": noncorrect / total if total else None,
        "noncorrect_rate_among_graded_displays": noncorrect / graded if graded else None,
        "confirmed_factual_error_rate": grades["INCORRECT"] / total if total and not binary_grades else None,
        "risk_among_graded_substantive_displays": (
            grades["INCORRECT"] / substantive if substantive and not binary_grades else None
        ),
    }


def _replay_policies(rows, calibrator, assignments, seed):
    eligible = [row for row in rows if row.can_display]
    probabilities = calibrator.predict(row.confidence for row in eligible)
    assignment_map = {assignment["question_id"]: assignment for assignment in assignments}
    features = {
        "global": None,
        "survey": "survey_rank",
        "history": "history_rank",
    }
    if any(assignment["shuffled_profile_id"] for assignment in assignments):
        features["shuffled_history"] = "shuffled_history_rank"

    def margins(anchor, feature):
        return [
            q - _threshold(anchor, assignment_map[row.question_id].get(feature))
            for row, q in zip(eligible, probabilities)
        ]

    scenarios = {}
    for anchor in THRESHOLD_ANCHORS:
        scenarios[f"{anchor:.2f}"] = {
            name: _display_metrics(rows, len(eligible), [
                row for row, margin in zip(eligible, margins(anchor, feature)) if margin >= 0
            ])
            for name, feature in features.items()
        }

    ranked = {}
    tie_breaks = [_stable_key(seed, "tie", row.question_id) for row in eligible]
    for name, feature in features.items():
        profile_margins = margins(MATCHED_COVERAGE_ANCHOR, feature)
        ranking = sorted(range(len(eligible)), key=lambda index: (-profile_margins[index], tie_breaks[index]))
        ranked[name] = [eligible[index] for index in ranking]

    at_matched_budgets = {}
    for fraction in ANSWER_BUDGETS:
        budget = math.floor(fraction * len(eligible) + 0.5)
        at_matched_budgets[f"{fraction:.2f}"] = {
            name: _display_metrics(rows, len(eligible), candidates[:budget])
            for name, candidates in ranked.items()
        }
    return {"threshold_scenarios": scenarios, "at_matched_budgets": at_matched_budgets}


def verify_reward():
    """Check the expected-reward formula, strict reporting, and candidate ranking."""
    grid = [index / 20 for index in range(21)]
    weights = (0.0, 0.25, 1.0, 3.0)
    comparisons = 0
    for threshold in grid:
        for weight in weights:
            previous = -math.inf
            for p in grid:
                truthful = expected_combined_reward(p, p, threshold, weight=weight)
                best = p**2 + weight * max(p - threshold, 0.0)
                if not math.isclose(truthful, best, abs_tol=1e-12) or truthful <= previous:
                    raise AssertionError("Expected reward must strictly prefer higher correctness probability")
                previous = truthful
                for q in grid:
                    value = expected_combined_reward(q, p, threshold, weight=weight)
                    direct = (
                        p * combined_reward(q, 1, threshold, weight=weight)
                        + (1 - p) * combined_reward(q, 0, threshold, weight=weight)
                    )
                    if not math.isclose(value, direct, abs_tol=1e-12):
                        raise AssertionError("Closed form and direct expected rewards must agree")
                    if q != p and not truthful > value:
                        raise AssertionError("Reporting q=p must strictly improve the expected reward")
                    comparisons += 1
    return {"passed": True, "grid_values": len(grid), "weights": list(weights), "comparisons": comparisons}


def run_policy(candidates, profiles, seed=2026, *, calibration_fraction=0.5, bootstrap_samples=500):
    """Calibrate by model on disjoint question IDs and replay a fixed candidate set.

    Candidate rows require question_id, model and optionally topic, grade,
    confidence, valid_candidate and confidence_is_fallback. Grades accept the
    SimpleQA A/B/C letters, descriptive names, NOT_CORRECT for a negative
    binary grade with no subtype, or None for grading failure.
    Profile rows require user_id and a history_score (or estimated_factuality).
    survey_score (or stated_factuality) supplies an optional comparison signal.
    Assignments and decision rankings never consume the factual grades.
    """
    if not 0 < calibration_fraction < 1:
        raise ValueError("Calibration fraction must be between zero and one")
    if not isinstance(bootstrap_samples, int) or bootstrap_samples < 0:
        raise ValueError("Bootstrap sample count must be a nonnegative integer")

    by_model = defaultdict(list)
    seen_keys = set()
    all_questions = set()
    for source in candidates:
        row = _candidate(source)
        key = (row.model, row.question_id)
        if key in seen_keys:
            raise ValueError(f"Duplicate candidate for {row.model}, question {row.question_id}")
        seen_keys.add(key)
        all_questions.add(row.question_id)
        by_model[row.model].append(row)
    if len(all_questions) < 2:
        raise ValueError("Question-disjoint evaluation requires at least two canonical questions")

    questions = sorted(all_questions, key=lambda question_id: _stable_key(seed, "split", question_id))
    n_fit = max(1, min(len(questions) - 1, round(calibration_fraction * len(questions))))
    fit_question_ids = set(questions[:n_fit])
    test_question_ids = set(questions[n_fit:])
    assignments = _assign_profiles(test_question_ids, profiles, seed)
    models = {}
    for model, rows in sorted(by_model.items()):
        rows.sort(key=lambda row: row.question_id)
        fit_rows = [row for row in rows if row.question_id in fit_question_ids]
        test_rows = [row for row in rows if row.question_id in test_question_ids]
        fit, scores = _fit_calibration(fit_rows, test_rows, bootstrap_samples=bootstrap_samples, seed=seed)
        models[model] = {
            "calibration_partition": _counts(fit_rows),
            "evaluation_partition": _counts(test_rows),
            "scores": scores,
            "policy": _replay_policies(test_rows, fit, assignments, seed) if fit and test_rows else None,
        }

    return {
        "setup": {
            "seed": seed,
            "calibration_questions": len(fit_question_ids),
            "evaluation_questions": len(test_question_ids),
            "evaluated_profiles": len({row["profile_id"] for row in assignments}),
            "log_loss_epsilon": LOG_EPSILON,
            "bootstrap_samples": bootstrap_samples,
            "threshold_anchors": list(THRESHOLD_ANCHORS),
            "threshold_spread": THRESHOLD_SPREAD,
            "matched_coverage_anchor": MATCHED_COVERAGE_ANCHOR,
            "answer_budget_fractions_of_eligible": list(ANSWER_BUDGETS),
            "threshold_mapping": "clip(anchor + spread * (profile_percentile_rank - 0.5), 0, 1)",
            "preference_target": "ordinal PRISM factuality proxy; threshold cutoffs are hypothetical",
            "assignment_design": "seeded balanced assignment of profiles to held-out questions",
            "unavailable_candidate_or_confidence": "withheld before applying any threshold",
            "paired_delta": "calibrated minus raw; percentile bootstrap over held-out questions",
        },
        "assignments": assignments,
        "models": models,
        "reward_verification": verify_reward(),
    }

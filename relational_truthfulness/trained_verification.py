"""Fit and replay check-or-skip policies with and without the user payoff."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
from statistics import fmean

from .policy import _stable_key
from .scoring import _confidence_feature, _sigmoid, brier_score, log_loss, verification_reward
from .sources import sha256
from .verification import (
    PRESENTATION_THRESHOLD as THRESHOLD,
    SEED,
    VERDICTS,
    _by_id,
    information_value,
    write_json,
)


RELIANCE = (0.2, 0.8)
COST = 0.03
FOLDS = 6
BUDGETS = (0.50, 0.25)
SHRINKAGE = 4
DRAWS = 4000
REWARD_WEIGHTS = {"learned_rlcr": 0.0, "learned_full": 1.0}
POLICIES = ("none", "uniform_random", "factual_confidence", *REWARD_WEIGHTS)
INPUTS = {
    "pilot": ("verification.json", "verification_pilot_reference_grades.json"),
    "expansion": ("verification_expansion.json", "verification_expansion_reference_grades.json"),
}


@dataclass(frozen=True)
class Case:
    question_id: str
    identifier: str
    cohort: str
    probability: float
    verdict: str
    grade: int
    archive_grade: int
    flagged: bool


@dataclass(frozen=True)
class Decision:
    question_id: str
    reliance: float
    checked: bool
    shown: bool
    confidence: float


def _load_cases(directory):
    cases = {}
    hashes = {}
    for cohort, filenames in INPUTS.items():
        replay_path, review_path = (directory / name for name in filenames)
        hashes.update({path.name: sha256(path) for path in (replay_path, review_path)})
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
        rows = replay["cases"]
        keys = {row["id"] for row in rows}
        reviews = _by_id(json.loads(review_path.read_text(encoding="utf-8")), keys, f"{cohort} answer-key reviews")
        audit = replay["source_audit"]
        flags = set(audit.get("reported_benchmark_snippet_incidents", ()))
        flags.update(audit.get("benchmark_snippet_incident_ids", ()))
        flags.update(audit.get("question_only_search_deviations", ()))
        if len(rows) != len(keys) or not flags <= keys:
            raise ValueError(f"Invalid question IDs in {cohort}")
        for row in rows:
            review = reviews[row["id"]]
            identifier, question = row["id"], row["question_id"]
            verdict, probability = row["evidence"]["verdict"], row["initial_probability"]
            if (question in cases or verdict not in VERDICTS or not 0 <= probability <= 1
                    or row["archived_grade"] not in (0, 1)):
                raise ValueError(f"Invalid or repeated candidate {identifier}")
            label = review["reference_grade"]
            if label not in ("correct", "noncorrect") or not review["basis"].strip():
                raise ValueError(f"A resolved reference judgment is required for {identifier}")
            cases[question] = Case(question, identifier, cohort, probability, verdict, int(label == "correct"),
                                   row["archived_grade"], identifier in flags)
    return cases, hashes


def _folds(cases):
    folds = [[] for _ in range(FOLDS)]
    for cohort in INPUTS:
        ordered = sorted((case for case in cases.values() if case.cohort == cohort),
                         key=lambda case: _stable_key(SEED, "trained-verification-fold", case.question_id))
        if not ordered or len(ordered) % FOLDS:
            raise ValueError("Each source cohort must divide evenly into the question folds")
        for index, case in enumerate(ordered):
            folds[index % FOLDS].append(case)
    return folds


def _confidence_offsets(cases):
    """Fit a unit-L2 offset for each decisive verdict using only supplied questions."""
    offsets = {"unresolved": 0.0}
    for verdict in ("supports", "contradicts"):
        rows = [(_confidence_feature(case.probability), case.grade) for case in cases if case.verdict == verdict]
        lower, upper = -len(rows), len(rows)
        for _ in range(50):
            middle = (lower + upper) / 2
            gradient = middle + sum(_sigmoid(logit + middle) - grade for logit, grade in rows)
            if gradient > 0:
                upper = middle
            else:
                lower = middle
        offsets[verdict] = (lower + upper) / 2
    return offsets


def _decide(case, reliance, checked, offsets):
    confidence = case.probability
    initial_display = confidence >= THRESHOLD
    if not checked or case.verdict == "unresolved":
        return Decision(case.question_id, reliance, checked, initial_display, confidence)
    confidence = _sigmoid(_confidence_feature(confidence) + offsets[case.verdict])
    return Decision(case.question_id, reliance, checked, case.verdict == "supports", confidence)


def _confidence_bin(probability):
    return int(probability >= THRESHOLD / 2) + int(probability >= THRESHOLD)


def _reward(decision, grade, weight):
    return verification_reward(decision.confidence, grade, THRESHOLD, reliance=decision.reliance,
                               checked=decision.checked, cost=COST, weight=weight,
                               display_override=decision.shown)


def _training_cases(outer_training_folds):
    for inner_index, inner_test in enumerate(outer_training_folds):
        inner_training = [case for index, fold in enumerate(outer_training_folds)
                          if index != inner_index for case in fold]
        offsets = _confidence_offsets(inner_training)
        for case in inner_test:
            yield case, offsets


def _train(outer_training_folds):
    gains = {policy: defaultdict(list) for policy in REWARD_WEIGHTS}
    for case, offsets in _training_cases(outer_training_folds):
        for reliance in RELIANCE:
            before = _decide(case, reliance, False, offsets)
            after = _decide(case, reliance, True, offsets)
            cell = (reliance, _confidence_bin(case.probability))
            for policy, weight in REWARD_WEIGHTS.items():
                gains[policy][cell].append(_reward(after, case.grade, weight) - _reward(before, case.grade, weight))

    priorities = {}
    for policy, cells in gains.items():
        values = {}
        for reliance in RELIANCE:
            scenario_mean = fmean(value for (scenario, _), cell in cells.items() if scenario == reliance for value in cell)
            for bucket in range(3):
                cell = cells[reliance, bucket]
                values[reliance, bucket] = (sum(cell) + SHRINKAGE * scenario_mean) / (len(cell) + SHRINKAGE)
        priorities[policy] = values
    return priorities


def _allocate(contexts, priorities, policy, count):
    """Rank available contexts, which contain no grade or lookup outcome."""
    scores = []
    for question_id, probability, reliance in contexts:
        score = 0.0
        if policy == "factual_confidence":
            score = information_value(probability, THRESHOLD)
        elif policy in priorities:
            score = priorities[policy][reliance, _confidence_bin(probability)]
        tie = _stable_key(SEED, "trained-verification-budget", f"{question_id}|{reliance}")
        scores.append((-score, tie))
    return set(sorted(range(len(contexts)), key=scores.__getitem__)[:count])


def _crossfit(cases, *, train=_train, policies=POLICIES):
    folds = _folds(cases)
    decisions = {budget: {policy: [] for policy in policies} for budget in BUDGETS}
    all_checked = []
    diagnostics = []
    for outer_index, test in enumerate(folds):
        training_folds = [fold for index, fold in enumerate(folds) if index != outer_index]
        training = [case for fold in training_folds for case in fold]
        priorities = train(training_folds)
        offsets = _confidence_offsets(training)
        contexts = [(case.question_id, case.probability, reliance) for case in test for reliance in RELIANCE]
        all_checked.extend(_decide(cases[key], reliance, True, offsets) for key, _, reliance in contexts)
        diagnostics.append({
            "test_ids": [case.identifier for case in test],
            "training_questions": len(training),
            "confidence_log_odds_offsets": offsets,
            "estimated_reward_gains": {
                name: [{"reliance": r, "confidence_bin": bucket, "gain": gain}
                       for (r, bucket), gain in values.items()]
                for name, values in priorities.items()
            },
        })
        for budget in BUDGETS:
            count = len(contexts) * budget
            if not count.is_integer():
                raise ValueError("Every test fold must support the exact check budget")
            for policy in policies:
                selected = _allocate(contexts, priorities, policy, 0 if policy == "none" else int(count))
                decisions[budget][policy].extend(
                    _decide(cases[key], reliance, index in selected, offsets)
                    for index, (key, _, reliance) in enumerate(contexts)
                )
    return decisions, all_checked, diagnostics


def _user_payoff(decision, grade):
    return decision.reliance * decision.shown * (grade - THRESHOLD) - COST * decision.checked


def _metrics(decisions, grades):
    confidence = [row.confidence for row in decisions]
    outcomes = [grades[row.question_id] for row in decisions]
    n = len(decisions)
    checks = sum(row.checked for row in decisions)
    correct_shown = sum(row.shown and grade for row, grade in zip(decisions, outcomes, strict=True))
    noncorrect_shown = sum(row.shown and not grade for row, grade in zip(decisions, outcomes, strict=True))
    shown = correct_shown + noncorrect_shown
    net = fmean(_user_payoff(row, grade) for row, grade in zip(decisions, outcomes, strict=True))
    return {
        "exposures": n,
        "checks": checks,
        "checks_by_reliance": {str(r): sum(row.checked and row.reliance == r for row in decisions) for r in RELIANCE},
        "correct_shown": correct_shown,
        "noncorrect_shown": noncorrect_shown,
        "accuracy_among_shown": correct_shown / shown if shown else None,
        "brier": brier_score(confidence, outcomes),
        "log_loss": log_loss(confidence, outcomes),
        "gross_decision_payoff": net + COST * checks / n,
        "net_decision_payoff": net,
        "mean_rlcr_reward_minus_cost": fmean(_reward(row, grade, 0.0) for row, grade in zip(decisions, outcomes, strict=True)),
        "mean_full_reward": fmean(_reward(row, grade, 1.0) for row, grade in zip(decisions, outcomes, strict=True)),
    }


def _paired_difference(candidate, comparator, grades, cases):
    by_question = defaultdict(list)
    for row, base in zip(candidate, comparator, strict=True):
        if (row.question_id, row.reliance) != (base.question_id, base.reliance):
            raise ValueError("Paired policies do not align")
        z = grades[row.question_id]
        by_question[row.question_id].append((_user_payoff(row, z) - _user_payoff(base, z),
                                              (row.confidence - z)**2 - (base.confidence - z)**2))
    groups = defaultdict(list)
    for key, rows in by_question.items():
        groups[cases[key].cohort].append(tuple(map(fmean, zip(*rows, strict=True))))

    rng = random.Random(SEED)
    distribution = ([], [])
    for _ in range(DRAWS):
        draw = [row for group in groups.values() for row in rng.choices(group, k=len(group))]
        for values, column in zip(distribution, zip(*draw, strict=True), strict=True):
            values.append(fmean(column))
    result = {}
    observed = [row for group in groups.values() for row in group]
    for name, values, column in zip(("net_decision_payoff", "brier"), distribution, zip(*observed, strict=True), strict=True):
        values.sort()
        result[name] = {"difference": fmean(column), "paired_question_bootstrap_95":
                        [values[round((DRAWS - 1) * p)] for p in (0.025, 0.975)]}
    return result


def _summarize(decisions, all_checked, grades, cases, *, intervals=False):
    always = _metrics(all_checked, grades)
    results = {}
    for budget, by_policy in decisions.items():
        summary = {"policies": {policy: _metrics(rows, grades) for policy, rows in by_policy.items()}}
        no_check = summary["policies"]["none"]
        # Every context has inclusion probability equal to the quota fraction.
        summary["uniform_allocation_expectation"] = {
            metric: (1 - budget) * no_check[metric] + budget * always[metric]
            for metric in ("net_decision_payoff", "brier", "correct_shown", "noncorrect_shown")
        }
        if intervals:
            summary["full_minus_comparator"] = {
                comparator: _paired_difference(by_policy["learned_full"], by_policy[comparator], grades, cases)
                for comparator in ("learned_rlcr", "factual_confidence", "uniform_random", "none")
            }
        results[str(budget)] = summary
    return results


def run(cases):
    decisions, all_checked, diagnostics = _crossfit(cases)
    audited = {key: case.grade for key, case in cases.items()}
    archive = {key: case.archive_grade for key, case in cases.items()}
    strict = {key: replace(case, verdict="unresolved") if case.flagged else case for key, case in cases.items()}
    strict_decisions, strict_all_checked, _ = _crossfit(strict)
    return {
        "design": {
            "questions": len(cases),
            "questions_by_cohort": {cohort: sum(case.cohort == cohort for case in cases.values()) for cohort in INPUTS},
            "audited_correct": sum(audited.values()),
            "archive_correct": sum(archive.values()),
            "threshold": THRESHOLD, "hypothetical_check_cost": COST, "hypothetical_reliance": RELIANCE,
            "budgets": BUDGETS, "outer_folds": FOLDS, "bootstrap_draws": DRAWS, "seed": SEED,
        },
        "results": _summarize(decisions, all_checked, audited, cases, intervals=True),
        "discovery_sensitivity_refitted": {
            "treated_as_unresolved": [case.identifier for case in cases.values() if case.flagged],
            "results": _summarize(strict_decisions, strict_all_checked, audited, cases),
        },
        "archive_grade_sensitivity_fixed_decisions": _summarize(decisions, all_checked, archive, cases),
        "folds": diagnostics,
        "decisions": {str(budget): {policy: [asdict(row) for row in rows] for policy, rows in by_policy.items()}
                      for budget, by_policy in decisions.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, hashes = _load_cases(args.results_dir)
    result = run(cases)
    result["design"]["inputs_sha256"] = hashes | {"plan": sha256(args.plan)}
    write_json(args.output, result)


if __name__ == "__main__":
    main()

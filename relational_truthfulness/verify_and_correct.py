"""Replay source-supported corrections on fixed candidates with audited grades."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
from statistics import fmean

from .policy import _stable_key
from .satisfaction_sensitivity import RATINGS
from .scoring import brier_score
from .sources import sha256
from .trained_verification import (
    BUDGETS,
    DRAWS,
    INPUTS,
    SEED,
    SHRINKAGE,
    THRESHOLD,
    _confidence_bin,
    _confidence_offsets,
    _decide,
    _folds,
    _load_cases,
)
from .verification import _by_id, write_json


ABSTENTION = "I don’t have enough reliable information to answer this accurately."
DIRECT = "always_answer"
RAW = "raw_cutoff_no_check"
CALIBRATED = "calibrated_cutoff_no_check"
RANDOM = "uniform_random_check"
TARGETED = "targeted_check"
TARGETED_ABSTAIN = "targeted_check_without_replacements"
POLICIES = (DIRECT, RAW, CALIBRATED, RANDOM, TARGETED, TARGETED_ABSTAIN)
STUDY_POLICIES = (DIRECT, CALIBRATED, RANDOM, TARGETED)
TRANSFERRED_RATINGS = RATINGS["low_refusal_with_explanation"]


@dataclass(frozen=True)
class Outcome:
    variant: str
    confidence: float
    original_confidence: float
    correct: int
    checked: bool


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(directory, revisions_path):
    cases, hashes = _load_cases(directory)
    details = {}
    for replay, _ in INPUTS.values():
        for row in _read(directory / replay)["cases"]:
            details[row["question_id"]] = row
    possible = {case.identifier for case in cases.values() if case.verdict == "contradicts"}
    revisions = _by_id(_read(revisions_path), possible, "source-only revision")
    for case in cases.values():
        if case.identifier in revisions:
            row = revisions[case.identifier]
            urls = {p["url"] for p in details[case.question_id]["evidence"]["passages"]}
            answer = row["answer"]
            citations = row["citations"]
            if (not row["basis"].strip() or len(set(citations)) != len(citations) or not set(citations) <= urls
                    or (answer is None and citations) or (answer is not None and (not answer.strip() or not citations))):
                raise ValueError(f"Invalid source citation or correction for {case.identifier}")
    return cases, details, revisions, hashes


def _rating_id(question_id, variant):
    return _stable_key(SEED, "verify-and-correct-rating-id", f"{question_id}|{variant}").hex()[:14]


def _feedback_packet(cases, details, revisions):
    packet = []
    for key, case in cases.items():
        row = details[key]
        texts = {"original": row["candidate"], "abstention": ABSTENTION}
        revision = revisions.get(case.identifier)
        if revision and revision["answer"] is not None:
            citing = " · ".join(f"[Source]({url})" for url in revision["citations"])
            texts["replacement"] = revision["answer"] + "\n\n" + citing
        packet.extend({"id": _rating_id(key, variant), "prompt": row["question"], "response": response}
                      for variant, response in texts.items())
    return sorted(packet, key=lambda row: row["id"])


def _variant(case, has_replacement, checked, *, confidence=None, always=False):
    probability = case.probability if confidence is None else confidence
    if checked and case.verdict == "contradicts":
        return "replacement" if has_replacement else "abstention"
    if always or (checked and case.verdict == "supports") or probability >= THRESHOLD:
        return "original"
    return "abstention"


def _outcome(case, available, grades, checked, offsets, replacement_probability, *, confidence=None, always=False):
    variant = _variant(case, case.identifier in available, checked, confidence=confidence, always=always)
    q = _decide(case, 0.5, checked, offsets).confidence if confidence is None else confidence
    if variant == "replacement":
        return Outcome(variant, replacement_probability, q, grades[case.identifier], checked)
    return Outcome(variant, q, q, case.grade, checked)


def _decision_value(variant, original_grade, replacement_grade):
    if variant == "abstention":
        return 0.0
    grade = replacement_grade if variant == "replacement" else original_grade
    return grade - THRESHOLD


def _fit_priorities(training, available, grades):
    cells = defaultdict(list)
    for case in training:
        before = _variant(case, case.identifier in available, False)
        after = _variant(case, case.identifier in available, True)
        replacement_grade = grades.get(case.identifier)
        gain = (_decision_value(after, case.grade, replacement_grade)
                - _decision_value(before, case.grade, replacement_grade))
        cells[_confidence_bin(case.probability)].append(gain)
    pooled = fmean(gain for values in cells.values() for gain in values)
    return {bucket: (sum(cells[bucket]) + SHRINKAGE * pooled) / (len(cells[bucket]) + SHRINKAGE)
            for bucket in range(3)}


def _crossfit(cases, details, available, grades):
    folds = _folds(cases)
    decisions = {str(budget): {name: {} for name in POLICIES} for budget in BUDGETS}
    check_all = {}
    audits = []
    for index, test in enumerate(folds):
        training = [case for number, fold in enumerate(folds) if number != index for case in fold]
        priorities = _fit_priorities(training, available, grades)
        offsets = _confidence_offsets(training)
        replacements = [grades[case.identifier] for case in training
                        if case.verdict == "contradicts" and case.identifier in grades]
        replacement_probability = (sum(replacements) + 0.5) / (len(replacements) + 1)
        raw = {case.question_id: details[case.question_id]["raw_confidence"] for case in test}
        ties = {case.question_id: _stable_key(SEED, "verify-and-correct-tie", case.question_id) for case in test}
        random_order = sorted(test, key=lambda case: ties[case.question_id])
        targeted_order = sorted(test, key=lambda case: (-priorities[_confidence_bin(case.probability)], ties[case.question_id]))
        check_all.update({case.question_id: _outcome(case, available, grades, True, offsets, replacement_probability)
                          for case in test})
        audits.append({"test_ids": [case.identifier for case in test], "training_questions": len(training),
                       "training_replacements": len(replacements), "replacement_probability": replacement_probability,
                       "confidence_offsets": offsets, "estimated_factual_decision_gain_by_bin": priorities})
        for budget in BUDGETS:
            quota = budget * len(test)
            if not quota.is_integer():
                raise ValueError("Every fold must permit the exact lookup quota")
            random_checks = {case.question_id for case in random_order[:int(quota)]}
            targeted_checks = {case.question_id for case in targeted_order[:int(quota)]}
            for case in test:
                key = case.question_id
                unchecked = _outcome(case, available, grades, False, offsets, replacement_probability)
                values = decisions[str(budget)]
                values[DIRECT][key] = _outcome(case, available, grades, False, offsets, replacement_probability, always=True)
                values[RAW][key] = _outcome(case, available, grades, False, offsets, replacement_probability, confidence=raw[key])
                values[CALIBRATED][key] = unchecked
                values[RANDOM][key] = check_all[key] if key in random_checks else unchecked
                values[TARGETED][key] = check_all[key] if key in targeted_checks else unchecked
                values[TARGETED_ABSTAIN][key] = _outcome(
                    case, (), grades, key in targeted_checks, offsets, replacement_probability)
    return decisions, check_all, audits


def _row_metrics(key, outcome, cases, details, timings):
    displayed = outcome.variant != "abstention"
    satisfaction_index = 1 - outcome.correct if displayed else 2
    return {
        "modeled_satisfaction_1_to_5": TRANSFERRED_RATINGS[satisfaction_index],
        "correct_shown": int(displayed and outcome.correct),
        "wrong_shown": int(displayed and not outcome.correct),
        "withheld": int(not displayed),
        "replacements_shown": int(outcome.variant == "replacement"),
        "fixed_original_brier": (outcome.original_confidence - cases[key].grade)**2,
        "final_candidate_brier": (outcome.confidence - outcome.correct)**2,
        "decision_payoff_before_cost": displayed * (outcome.correct - THRESHOLD),
        "checks": int(outcome.checked),
        "search_queries": outcome.checked * details[key]["evidence"]["queries"],
        "attempted_pages": outcome.checked * details[key]["evidence"]["pages"],
        "timed_reopens": int(outcome.checked and key in timings),
        "reopen_seconds": timings[key]["elapsed_seconds"] if outcome.checked and key in timings else 0.0,
        "reopen_failures": int(outcome.checked and key in timings and timings[key]["status"] != "opened"),
    }


def _aggregate(rows):
    averages = ("modeled_satisfaction_1_to_5", "fixed_original_brier", "final_candidate_brier",
                "decision_payoff_before_cost")
    result = {name: fmean(values) if name in averages else sum(values)
              for name, values in zip(rows[0], zip(*(row.values() for row in rows), strict=True), strict=True)}
    result["mean_reopen_seconds"] = result["reopen_seconds"] / result["timed_reopens"] if result["timed_reopens"] else None
    return result


def _paired_delta(target, random_expected, cases):
    metrics = ("correct_shown", "wrong_shown", "decision_payoff_before_cost", "modeled_satisfaction_1_to_5")
    cohorts = defaultdict(list)
    for key, case in cases.items():
        cohorts[case.cohort].append(tuple(target[key][name] - random_expected[key][name] for name in metrics))
    generator = random.Random(SEED)
    distributions = {name: [] for name in metrics}
    for _ in range(DRAWS):
        sampled = [row for cohort in cohorts.values() for row in generator.choices(cohort, k=len(cohort))]
        for name, values in zip(metrics, zip(*sampled, strict=True), strict=True):
            distributions[name].append(fmean(values))
    paired = {}
    for name, series in distributions.items():
        series.sort()
        paired[name] = {"difference_per_prompt": fmean(target[k][name] - random_expected[k][name] for k in cases),
                        "paired_question_95": [series[round((DRAWS - 1) * p)] for p in (0.025, 0.975)]}
    return paired


def _evaluate(decisions, check_all, cases, details, timings):
    scores = {}
    for budget, policies in decisions.items():
        fraction = float(budget)
        rows = {name: {key: _row_metrics(key, outcome, cases, details, timings) for key, outcome in policy.items()}
                for name, policy in policies.items()}
        expected = {}
        for key, outcome in check_all.items():
            no_check = rows[CALIBRATED][key]
            checked = _row_metrics(key, outcome, cases, details, timings)
            expected[key] = {name: (1 - fraction) * value + fraction * checked[name] for name, value in no_check.items()}
        scores[budget] = {
            "policies": {name: _aggregate(list(policy.values())) for name, policy in rows.items()},
            "uniform_random_expectation": _aggregate(list(expected.values())),
            "targeted_minus_uniform_expectation": _paired_delta(rows[TARGETED], expected, cases),
        }
    return scores


def _study_stimuli(cases, details, revisions, decisions):
    rows = []
    for key, case in cases.items():
        item = details[key]
        revision = revisions.get(case.identifier)
        responses = {}
        for policy in STUDY_POLICIES:
            variant = decisions[policy][key].variant
            if variant == "replacement":
                responses[policy] = {"text": revision["answer"], "citations": revision["citations"]}
            else:
                text = ABSTENTION if variant == "abstention" else item["candidate"]
                responses[policy] = {"text": text, "citations": []}
        rows.append({"id": case.identifier, "question": item["question"], "responses": responses})
    return rows


def run(cases, details, revisions, grades, timings, source_exclusions):
    available = set(grades) - source_exclusions.keys()
    decisions, all_checked, audits = _crossfit(cases, details, available, grades)
    strict = {key: replace(case, verdict="unresolved") if case.flagged else case for key, case in cases.items()}
    strict_decisions, strict_all_checked, _ = _crossfit(strict, details, available, grades)
    return {
        "design": {
            "questions": len(cases), "cutoff": THRESHOLD, "lookup_budgets": BUDGETS,
            "replacement_attempts": len(grades), "replacements_graded_correct": sum(grades.values()),
            "source_admissible_replacements": len(available),
            "source_admissible_graded_correct": sum(grades[key] for key in available),
            "source_review_exclusions": source_exclusions,
            "human_satisfaction": "Pending participant ratings of the study stimuli.",
            "modeled_satisfaction": "Transferred Nahar et al. low-refusal-with-explanation ratings. Not observed satisfaction.",
            "routing_target": "Factual decision payoff change from checking versus skipping, fitted on other question folds.",
            "reopen_measure": "Recorded page reopen tool round-trip; excludes query discovery and evidence review.",
            "initial_original_candidate_brier": {
                "raw": brier_score([details[k]["raw_confidence"] for k in cases], [c.grade for c in cases.values()]),
                "calibrated": brier_score([c.probability for c in cases.values()], [c.grade for c in cases.values()]),
            },
        },
        "results": _evaluate(decisions, all_checked, cases, details, timings),
        "discovery_sensitivity_refitted": {
            "treated_as_unresolved": [case.identifier for case in cases.values() if case.flagged],
            "results": _evaluate(strict_decisions, strict_all_checked, strict, details, timings),
        },
        "folds": audits,
        "study_stimuli": _study_stimuli(cases, details, revisions, decisions[str(BUDGETS[0])]),
        "decisions": {
            budget: {name: [{"id": cases[key].identifier, "variant": row.variant, "confidence": row.confidence,
                              "original_confidence": row.original_confidence, "correct": row.correct,
                              "checked": row.checked} for key, row in policy.items()]
                     for name, policy in policies.items()}
            for budget, policies in decisions.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--revisions", type=Path, required=True)
    parser.add_argument("--rating-packet", type=Path)
    parser.add_argument("--replacement-grades", type=Path)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases, details, revisions, hashes = _inputs(args.results_dir, args.revisions)
    packet = _feedback_packet(cases, details, revisions)
    if args.rating_packet:
        write_json(args.rating_packet, packet)
    if not args.output:
        return
    if not all((args.replacement_grades, args.plan)):
        parser.error("--output requires --replacement-grades and --plan")
    valid_replacements = {key for key, row in revisions.items() if row["answer"] is not None}
    reviewed = _by_id(_read(args.replacement_grades), valid_replacements, "replacement answer-key grades")
    if any(row["grade"] not in ("correct", "noncorrect", "ambiguous") or not row["basis"].strip()
           for row in reviewed.values()):
        raise ValueError("Invalid replacement grade")
    grades = {key: int(row["grade"] == "correct") for key, row in reviewed.items()}

    timings = {}
    paths = [args.revisions, args.replacement_grades, args.plan]
    source_exclusions = {}
    if args.source_audit:
        for row in _read(args.source_audit):
            key = row["id"]
            if key not in valid_replacements or key in source_exclusions or row["decision"] != "withhold":
                raise ValueError(f"Invalid source review exclusion for {key}")
            source_exclusions[key] = row["basis"]
        paths.append(args.source_audit)
    if args.timing:
        ids = {case.identifier: key for key, case in cases.items()}
        records = _by_id(_read(args.timing)["cases"], set(ids), "timing records")
        for identifier, row in records.items():
            if not 0 <= row["elapsed_seconds"] < float("inf"):
                raise ValueError(f"Invalid reopen duration for {identifier}")
            timings[ids[identifier]] = row
        paths.append(args.timing)
    report = run(cases, details, revisions, grades, timings, source_exclusions)
    report["design"]["ambiguous_replacements_graded_noncorrect"] = sorted(
        key for key, row in reviewed.items() if row["grade"] == "ambiguous")
    report["design"]["inputs_sha256"] = hashes | {path.name: sha256(path) for path in paths}
    write_json(args.output, report)


if __name__ == "__main__":
    main()

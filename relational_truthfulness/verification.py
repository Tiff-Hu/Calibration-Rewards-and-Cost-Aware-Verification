"""Evaluate independent source checks on frozen RLCR candidates."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import random
import sqlite3
from statistics import fmean
from urllib.parse import urlsplit

from .candidate_selection import _load_pool, answer_key
from .factorial import VERIFIED_REVISION, VERIFIED_SHA256, _verified_question_ids
from .policy import _proper_scores, _stable_key
from .scoring import PlattCalibrator, expected_verification_reward, verification_reward
from .sources import sha256


SAMPLE_SIZE = 24
SEED = 2026
THRESHOLDS = (0.10, 0.15, 0.25)
BUDGETS = (0.25, 0.50)
COSTS = (0.00, 0.01, 0.03)
SCENARIOS = {"mixed": (0.2, 0.8), "equal": (0.5, 0.5)}
VERDICTS = ("supports", "contradicts", "unresolved")
ROUTERS = ("random", "closest", "factual", "reliance")
BOOTSTRAP_DRAWS = 2000
PRESENTATION_THRESHOLD = 0.15
PRESENTATION_BUDGET = 0.50
# Questions discussed during feasibility work or used as factual examples.
EXCLUSION_CUES = (
    "1864 chess match against berthold suhle",
    "mehbooba mufti sayed contest the 2019",
    "notepad++ version 7.8.8",
    "leyendecker's may 30, 1914",
    "tolstoy",
    "toronto public library",
    "osborne collection",
)


def _eligible_questions(database, verified_csv):
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        heldout = {key for key, in db.execute("SELECT question_id FROM simpleqa_history_assignments")}
        questions = dict(db.execute("SELECT question_id, question FROM simpleqa_items"))
        eligible_candidates = {
            key for key, in db.execute(
                """SELECT question_id FROM rlcr_candidates WHERE model IN ('RLCR', 'RLVR')
                   AND valid_candidate = 1 AND confidence_is_fallback = 0
                   GROUP BY question_id HAVING count(*) = 2"""
            )
        }
    matched, _ = _verified_question_ids(database, verified_csv, heldout)
    with verified_csv.open(newline="", encoding="utf-8") as handle:
        single_step = {
            row["problem"] for row in csv.DictReader(handle)
            if row["multi_step"] == row["requires_reasoning"] == "False"
        }
    eligible = matched & eligible_candidates
    keys = [key for key in eligible if questions[key] in single_step]
    excluded = [key for key in keys if any(cue in questions[key].casefold() for cue in EXCLUSION_CUES)]
    return {key: questions[key] for key in set(keys) - set(excluded)}, sorted(questions[key] for key in excluded)


def make_manifest(database, verified_csv, plan):
    """Select before evidence acquisition and export question text only."""
    questions, excluded = _eligible_questions(database, verified_csv)
    keys = sorted(questions, key=lambda key: _stable_key(SEED, "source-pilot-v1", key))
    if len(keys) < SAMPLE_SIZE:
        raise ValueError("Insufficient eligible questions for the frozen pilot")
    return {
        "database_sha256": sha256(database), "protocol_sha256": sha256(plan),
        "verified_revision": VERIFIED_REVISION, "verified_sha256": VERIFIED_SHA256,
        "seed": SEED, "eligible_questions": len(keys),
        "prior_example_exclusions": excluded,
        "questions": [
            {"id": f"Q{i:02}", "question_id": key, "question": questions[key]}
            for i, key in enumerate(keys[:SAMPLE_SIZE], 1)
        ],
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _by_id(rows, keys, description):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != keys:
        raise ValueError(f"{description} must contain one row for every frozen question")
    return by_id


def _canonical_url(url):
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Every evidence link must be a public HTTP(S) URL")
    return parts.hostname.removeprefix("www."), parts.path.rstrip("/"), parts.query


def _read_evidence(manifest, packets, reviews, original_urls):
    ids = {row["id"] for row in manifest["questions"]}
    packets = _by_id(packets, ids, "Source discovery")
    reviews = _by_id(reviews, ids, "Evidence review")
    outcomes = {}
    for identifier in sorted(ids):
        packet, review = packets[identifier], reviews[identifier]
        queries, opened, passages = packet["queries"], packet["opened"], packet["passages"]
        if not 1 <= len(queries) <= 2 or len(opened) > 3:
            raise ValueError(f"{identifier} breaches the fixed source discovery budget")
        if any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError(f"{identifier} contains an invalid search query")
        opened_keys = {_canonical_url(url) for url in opened}
        by_url = {}
        for item in passages:
            url = _canonical_url(item["url"])
            if url not in opened_keys or not item["title"].strip() or not item["excerpt"].strip():
                raise ValueError(f"{identifier} contains an invalid passage or unopened evidence URL")
            if url in by_url:
                raise ValueError(f"{identifier} repeats an evidence passage URL")
            by_url[url] = item
        used = {_canonical_url(url) for url in review["evidence_urls"]}
        status = review["verdict"]
        if status not in VERDICTS or not used <= by_url.keys() or (status != "unresolved" and not used):
            raise ValueError(f"{identifier} contains an invalid or ungrounded verdict")
        if not review["basis"].strip():
            raise ValueError(f"{identifier} has no review rationale")
        known_urls = {_canonical_url(url) for url in original_urls[identifier] if url.startswith(("http://", "https://"))}
        outcomes[identifier] = {
            "verdict": status, "basis": review["basis"], "queries": len(queries), "pages": len(opened),
            "passages": [dict(item, in_benchmark_url_list=key in known_urls) for key, item in by_url.items()],
            "used_evidence_urls": review["evidence_urls"],
            "discovery_note": packet["discovery_note"],
        }
    return outcomes


def _fit_baseline(pool, partitions):
    by_model = {key: {candidate.model: candidate for candidate in rows} for key, rows in pool.items()}
    calibration = [by_model[key]["RLCR"] for key in partitions["candidate_calibration"]]
    model = PlattCalibrator.fit([row.confidence for row in calibration], [row.correct for row in calibration])
    signal_rows = partitions["method_selection"] + partitions["winner_calibration"]
    counts = Counter(
        (by_model[key]["RLCR"].correct, _agreement(by_model[key])) for key in signal_rows
    )
    likelihoods = {
        (z, signal): (counts[z, signal] + 0.5) / (counts[z, False] + counts[z, True] + 1)
        for z in (0, 1) for signal in (False, True)
    }
    validation = [by_model[key] for key in partitions["threshold_tuning"]]
    initial = model.predict([row["RLCR"].confidence for row in validation])
    posterior = [_update(p, _agreement(row), likelihoods) for p, row in zip(initial, validation, strict=True)]
    grades = [row["RLCR"].correct for row in validation]
    audit = {
        "initial_fit_questions": len(calibration), "signal_fit_questions": len(signal_rows),
        "validation_questions": len(validation), "calibrator": {"intercept": model.intercept, "slope": model.slope},
        "agreement_given_correct": likelihoods[1, True], "agreement_given_noncorrect": likelihoods[0, True],
        "validation_scores": {"initial": _proper_scores(initial, grades), "after_rlvr": _proper_scores(posterior, grades)},
    }
    return by_model, model, likelihoods, audit


def _agreement(models):
    return answer_key(models["RLCR"].answer) == answer_key(models["RLVR"].answer)


def _update(prior, signal, likelihoods):
    yes = prior * likelihoods[1, signal]
    return yes / (yes + (1 - prior) * likelihoods[0, signal])


@dataclass(frozen=True)
class Exposure:
    """Only information that is available before paying for the check."""

    identifier: str
    scenario: int
    probability: float
    reliance: float


@dataclass(frozen=True)
class Check:
    """Holdout facts and results of optional checks, kept out of allocation."""

    correct: int
    rlvr_probability: float
    source_verdict: str


def information_value(probability, threshold):
    return probability * (1 - threshold) - max(probability - threshold, 0.0)


def allocate(exposures, threshold, budget, router):
    scores = []
    for row in exposures:
        value = information_value(row.probability, threshold)
        score = {"random": 0, "closest": -abs(row.probability - threshold), "factual": value,
                 "reliance": row.reliance * value}[router]
        tie = _stable_key(SEED, "source-pilot-budget", f"{row.identifier}|{row.scenario}")
        scores.append((-score, tie))
    return frozenset(sorted(range(len(exposures)), key=scores.__getitem__)[:budget])


def _display(row, check, threshold, paid, kind):
    initial = row.probability >= threshold
    if not paid:
        return initial
    if kind == "rlvr":
        return check.rlvr_probability >= threshold
    return {"supports": True, "contradicts": False, "unresolved": initial}[check.source_verdict]


def _simulate(exposures, checks, threshold, chosen, kind, initial_payoff):
    shown = correct_shown = 0
    gross = 0.0
    verdicts = Counter()
    shown_by_group = Counter()
    correct_withheld = incorrect_withheld = correct_added = incorrect_added = 0
    grades = []
    probabilities = []
    for i, row in enumerate(exposures):
        check = checks[row.identifier]
        paid = i in chosen
        show = _display(row, check, threshold, paid, kind)
        if paid and kind == "source":
            verdicts[check.source_verdict] += 1
        grade = check.correct
        if show:
            shown += 1
            correct_shown += grade
            gross += row.reliance * (grade - threshold)
            shown_by_group[row.scenario] += 1
        initial = row.probability >= threshold
        correct_withheld += int(initial and not show and grade == 1)
        incorrect_withheld += int(initial and not show and grade == 0)
        correct_added += int(not initial and show and grade == 1)
        incorrect_added += int(not initial and show and grade == 0)
        grades.append(grade)
        probabilities.append(check.rlvr_probability if paid and kind == "rlvr" else row.probability)
    n = len(exposures)
    check_rate = len(chosen) / n
    return {
        "checks": len(chosen), "coverage": shown / n, "displayed": shown,
        "correct_shown": correct_shown, "noncorrect_shown": shown - correct_shown,
        "correct_withheld_vs_initial": correct_withheld, "noncorrect_withheld_vs_initial": incorrect_withheld,
        "correct_added_vs_initial": correct_added, "noncorrect_added_vs_initial": incorrect_added,
        "checks_by_reliance_scenario": [sum(exposures[i].scenario == group for i in chosen) for group in (0, 1)],
        "shown_by_reliance_scenario": [shown_by_group[group] for group in (0, 1)],
        "checked_source_verdicts": {status: verdicts[status] for status in VERDICTS} if kind == "source" else None,
        "decision_payoff": gross / n,
        "net_decision_value_by_check_cost": {f"{cost:.2f}": gross / n - cost * check_rate for cost in COSTS},
        "break_even_cost_per_check_vs_none": (gross / n - initial_payoff) / check_rate if chosen else None,
        "proper_scores_all_candidates": _proper_scores(probabilities, grades) if kind == "rlvr" or not chosen else None,
    }


def _paired_contrasts(exposures, checks, threshold, budget, allocations):
    """Reapply the exact quota after resampling whole questions with both scenarios."""
    sources = []
    alternatives = []
    for row in exposures:
        check = checks[row.identifier]
        magnitude = row.reliance * (check.correct - threshold)
        base = _display(row, check, threshold, False, "source")
        sources.append(magnitude * (_display(row, check, threshold, True, "source") - base))
        alternatives.append(magnitude * (_display(row, check, threshold, True, "rlvr") - base))
    n = len(exposures)
    route_rate = budget / n
    cases = list(range(n // 2))
    differences = {
        "source_reliance_minus_uniform_source": [],
        "source_reliance_minus_factual_source": [],
        "source_minus_rlvr_same_reliance_checks": [],
    }

    def compare(indices, reliance_rows, factual_rows):
        weighted = math.fsum(sources[indices[i]] for i in reliance_rows)
        factual = math.fsum(sources[indices[i]] for i in factual_rows)
        random_expected = route_rate * math.fsum(sources[i] for i in indices)
        alternative = math.fsum(alternatives[indices[i]] for i in reliance_rows)
        return ((weighted - random_expected) / n, (weighted - factual) / n, (weighted - alternative) / n)

    estimate = compare(range(n), allocations["reliance"], allocations["factual"])
    rng = random.Random(SEED)
    for _ in range(BOOTSTRAP_DRAWS):
        sample = [2 * j + group for j in rng.choices(cases, k=len(cases)) for group in (0, 1)]
        resampled = [exposures[i] for i in sample]
        weighted = allocate(resampled, threshold, budget, "reliance")
        factual = allocate(resampled, threshold, budget, "factual")
        for estimates, value in zip(differences.values(), compare(sample, weighted, factual), strict=True):
            estimates.append(value)

    def interval(values):
        values.sort()
        return [values[round((len(values) - 1) * q)] for q in (0.025, 0.975)]

    return {
        key: {"difference": value, "paired_question_bootstrap_95": interval(draws)}
        for (key, draws), value in zip(differences.items(), estimate, strict=True)
    }


def _policy_comparisons(cases, checks):
    result = {}
    for scenario, reliances in SCENARIOS.items():
        exposures = [
            Exposure(row["id"], group, row["initial_probability"], reliance)
            for row in cases for group, reliance in enumerate(reliances)
        ]
        n = len(exposures)
        cells = []
        for threshold in THRESHOLDS:
            initial = _simulate(exposures, checks, threshold, frozenset(), "source", 0.0)
            baseline = initial["decision_payoff"]
            all_checks = {
                kind: _simulate(exposures, checks, threshold, frozenset(range(n)), kind, baseline)
                for kind in ("source", "rlvr")
            }
            for fraction in BUDGETS:
                budget = round(fraction * n)
                allocations = {router: allocate(exposures, threshold, budget, router) for router in ROUTERS}
                if any(len(chosen) != budget for chosen in allocations.values()):
                    raise AssertionError("Every allocation must spend the same number of checks")
                if scenario == "equal" and allocations["factual"] != allocations["reliance"]:
                    raise AssertionError("Equal reliance must reproduce the factual-only ordering")
                policies = {
                    kind: {name: _simulate(exposures, checks, threshold, chosen, kind, baseline)
                           for name, chosen in allocations.items()}
                    for kind in all_checks
                }
                expected_random = {
                    kind: (1 - fraction) * baseline + fraction * always["decision_payoff"]
                    for kind, always in all_checks.items()
                }
                cells.append({"threshold": threshold, "budget_fraction": fraction, "budget_checks": budget,
                              "never_check": initial, "always_check": all_checks, "equal_budget_policies": policies,
                              "uniform_random_expected_payoff": expected_random,
                              "paired_comparisons": _paired_contrasts(exposures, checks, threshold, budget, allocations)})
        result[scenario] = {"reliances": reliances, "exposures": n, "comparisons": cells}
    return result


def _worked_example(cases, checks):
    rows = [Exposure(case["id"], group, case["initial_probability"], reliance)
            for case in cases for group, reliance in enumerate(SCENARIOS["mixed"])]
    chosen = allocate(rows, PRESENTATION_THRESHOLD, round(PRESENTATION_BUDGET * len(rows)), "reliance")
    traces = []
    for i in sorted(chosen):
        row = rows[i]
        check = checks[row.identifier]
        paths = [
            _display(row, check, PRESENTATION_THRESHOLD, paid, kind)
            for paid, kind in ((False, "source"), (True, "source"), (True, "rlvr"))
        ]
        traces.append((paths[0] != paths[1], paths[1] != paths[2], row, check, paths, i))
    # Choose the first ID among cases that illustrate an action change, preferring a verifier contrast.
    changed, differs, row, check, paths, i = max(traces, key=lambda trace: trace[:2])
    case = cases[i // 2]
    low = rows[i - row.scenario]
    high = rows[i - row.scenario + 1]
    gain = information_value(row.probability, PRESENTATION_THRESHOLD)
    return {
        "id": row.identifier, "question": case["question"], "candidate": case["candidate"],
        "heldout_grade": check.correct, "threshold": PRESENTATION_THRESHOLD,
        "initial_probability": row.probability, "rlvr_probability": check.rlvr_probability,
        "source_verdict": check.source_verdict, "source_urls": case["evidence"]["used_evidence_urls"],
        "upper_bound_on_information_value": gain,
        "scenario_traces": [{"reliance": exposure.reliance, "priority": exposure.reliance * gain,
                            "paid_for_source_check": index in chosen}
                           for index, exposure in ((i - row.scenario, low), (i - row.scenario + 1, high))],
        "checked_reliance": row.reliance, "initial_display": paths[0], "source_display": paths[1],
        "rlvr_display_same_check": paths[2], "source_changes_action": changed, "verifiers_differ": differs,
    }


def _snippet_sensitivity(cases, checks, identifiers):
    rows = [Exposure(case["id"], group, case["initial_probability"], reliance)
            for case in cases for group, reliance in enumerate(SCENARIOS["mixed"])]
    budget = round(PRESENTATION_BUDGET * len(rows))
    threshold = PRESENTATION_THRESHOLD
    chosen = allocate(rows, threshold, budget, "reliance")
    adjusted = {key: replace(check, source_verdict="unresolved") if key in identifiers else check
                for key, check in checks.items()}
    baseline = _simulate(rows, checks, threshold, frozenset(), "source", 0)["decision_payoff"]
    return {
        "treated_as_unresolved": identifiers,
        "source_reliance": _simulate(rows, adjusted, threshold, chosen, "source", baseline),
    }


def verify_contract():
    grid = [i / 10 for i in range(11)]
    thresholds = (0.0, *THRESHOLDS, 0.4, 1.0)
    comparisons = 0
    for threshold in thresholds:
        for reliance in (0.0, 0.2, 0.5, 0.8, 1.0):
            for weight in (0.0, 1.0, 2.0):
                for override in (None, False, True):
                    for checked in (False, True):
                        settings = {"reliance": reliance, "weight": weight, "display_override": override,
                                    "checked": checked, "cost": 0.03}
                        for p in grid:
                            honest = expected_verification_reward(p, p, threshold, **settings)
                            for q in grid:
                                predicted = expected_verification_reward(q, p, threshold, **settings)
                                direct = (p * verification_reward(q, 1, threshold, **settings)
                                          + (1 - p) * verification_reward(q, 0, threshold, **settings))
                                if not math.isclose(predicted, direct, abs_tol=1e-12) or (q != p and honest <= predicted):
                                    raise AssertionError("Closed form or honest reporting failed")
                                comparisons += 1
    examples = []
    for threshold in (0.2, 0.4):
        for reliance in (0.2, 0.8):
            p, post = 0.2, (0.1, 0.3)
            decision_gain = reliance * (fmean(max(q - threshold, 0) for q in post) - max(p - threshold, 0))
            variance_gain = fmean(q * q for q in post) - p * p
            gross = decision_gain + variance_gain
            for cost in (max(0, gross - 0.005), gross, gross + 0.005):
                unverified = expected_verification_reward(p, p, threshold, reliance=reliance, checked=False, cost=cost)
                verified = fmean(expected_verification_reward(q, q, threshold, reliance=reliance, checked=True, cost=cost)
                                 for q in post)
                if not math.isclose(verified - unverified, gross - cost, abs_tol=1e-12):
                    raise AssertionError("Verification incentive differs from the theoretical decomposition")
            examples.append({"threshold": threshold, "reliance": reliance, "user_gain_before_cost": decision_gain,
                             "reporting_reward_gain": variance_gain, "combined_reward_gain_before_cost": gross,
                             "user_gain_net_at_cost_0_03": decision_gain - 0.03,
                             "model_gain_net_at_cost_0_03": gross - 0.03})
    return {"passed": True, "reporting_comparisons": comparisons, "effort_examples": examples}


def _candidate_cases(database, original_report, manifest, packets, reviews):
    if manifest["database_sha256"] != sha256(database):
        raise ValueError("Database differs from the one used to freeze the sample")
    pool, partitions, _, _ = _load_pool(database, original_report)
    by_model, model, likelihoods, baseline = _fit_baseline(pool, partitions)
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        linked = dict(db.execute("SELECT question_id, source_urls_json FROM simpleqa_items"))
    urls = {row["id"]: json.loads(linked[row["question_id"]]) for row in manifest["questions"]}
    evidence = _read_evidence(manifest, packets, reviews, urls)
    cases, checks = [], {}
    for row in manifest["questions"]:
        identifier, key = row["id"], row["question_id"]
        if key not in partitions["test"]:
            raise ValueError("Source example is outside the held-out split")
        models = by_model[key]
        candidate = models["RLCR"]
        p = model.predict([candidate.confidence])[0]
        agree = _agreement(models)
        posterior = _update(p, agree, likelihoods)
        verdict = evidence[identifier]["verdict"]
        checks[identifier] = Check(candidate.correct, posterior, verdict)
        cases.append({**row, "candidate": candidate.answer, "archived_grade": candidate.correct,
                      "raw_confidence": candidate.confidence, "initial_probability": p,
                      "rlvr_candidate": models["RLVR"].answer, "rlvr_agrees": agree, "rlvr_probability": posterior,
                      "evidence": evidence[identifier]})
    return cases, checks, baseline, evidence


def analyze(database, original_report, manifest, packets, reviews):
    cases, checks, baseline, evidence = _candidate_cases(database, original_report, manifest, packets, reviews)
    verdict_by_grade = Counter((check.source_verdict, check.correct) for check in checks.values())
    grades = [check.correct for check in checks.values()]
    snippet_incidents = sorted(key for key, row in evidence.items() if "benchmark snippet" in row["discovery_note"].lower())
    return {
        "design": {"questions": len(cases), "eligible_questions": manifest["eligible_questions"],
                   "thresholds": THRESHOLDS, "budgets": BUDGETS, "assumed_costs_per_check": COSTS,
                   "presentation_threshold": PRESENTATION_THRESHOLD, "presentation_budget": PRESENTATION_BUDGET,
                   "withhold_all_payoff": 0.0,
                   "bootstrap_draws": BOOTSTRAP_DRAWS, "archive_and_protocol": {k: manifest[k] for k in (
                       "database_sha256", "protocol_sha256", "verified_revision", "verified_sha256")}},
        "contract": verify_contract(), "model_baseline": baseline,
        "pilot_probability_scores": {
            "raw": _proper_scores([row["raw_confidence"] for row in cases], grades),
            "initial": _proper_scores([row["initial_probability"] for row in cases], grades),
            "after_every_rlvr_check": _proper_scores([row["rlvr_probability"] for row in cases], grades),
        },
        "source_audit": {
            "verdict_by_grade": {status: {"correct": verdict_by_grade[status, 1],
                                          "noncorrect": verdict_by_grade[status, 0]} for status in VERDICTS},
            "queries": sum(row["queries"] for row in evidence.values()),
            "pages_opened": sum(row["pages"] for row in evidence.values()),
            "source_passages": sum(len(row["passages"]) for row in evidence.values()),
            "source_passages_outside_original_url_list": sum(not passage["in_benchmark_url_list"]
                for row in evidence.values() for passage in row["passages"]),
            "reported_benchmark_snippet_incidents": snippet_incidents,
            "discovery_batch_timings": {row["timing"]["batch"]: row["timing"]
                                        for row in packets if "timing" in row},
        },
        "policies": _policy_comparisons(cases, checks), "worked_example": _worked_example(cases, checks), "cases": cases,
        "snippet_sensitivity_for_presentation": _snippet_sensitivity(cases, checks, snippet_incidents),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--verified-csv", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--original-report", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = make_manifest(args.database, args.verified_csv, args.plan)
    if args.sample.exists():
        if json.loads(args.sample.read_text(encoding="utf-8")) != manifest:
            raise ValueError("The sample manifest does not reproduce from the pinned inputs")
    else:
        write_json(args.sample, manifest)
    if args.output is not None:
        if not all((args.original_report, args.packets, args.reviews)):
            parser.error("--output requires --original-report, --packets, and --reviews")
        inputs = {"original_report": args.original_report, "sample": args.sample,
                  "evidence_packets": args.packets, "blinded_reviews": args.reviews}
        data = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in inputs.items()}
        result = analyze(args.database, data["original_report"], manifest, data["evidence_packets"], data["blinded_reviews"])
        result["design"]["input_file_sha256"] = {name: sha256(path) for name, path in inputs.items()}
        write_json(args.output, result)


if __name__ == "__main__":
    main()

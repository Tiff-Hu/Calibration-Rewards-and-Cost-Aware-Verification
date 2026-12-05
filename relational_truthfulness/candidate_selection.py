"""Select and recalibrate factual answers from a frozen, published candidate pool."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import unicodedata

from .factorial import RESULTS_DIR
from .policy import _proper_scores, _stable_key
from .scoring import PlattCalibrator, _sigmoid
from .sources import MODELS, sha256


METHODS = ("rlcr_only", "base_only", "rlvr_only", "max_confidence", "agreement_first", "agreement_adjusted")
SELECTABLE = ("rlcr_only", "max_confidence", "agreement_first", "agreement_adjusted")
COVERAGE_TARGETS = (0.25, 0.50)


@dataclass(frozen=True)
class Candidate:
    model: str
    answer: str
    confidence: float
    correct: int


def answer_key(answer):
    normalized = unicodedata.normalize("NFKC", answer).casefold().strip()
    return re.sub(r"\s+", " ", normalized.strip(" \"'“”‘’").rstrip("."))


def _load_pool(database, report):
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        holdout = {row[0] for row in connection.execute("SELECT question_id FROM simpleqa_history_assignments")}
        complete = list(connection.execute(
            """SELECT c.question_id, c.model, c.candidate, c.published_confidence, c.grade,
                      c.confidence_is_fallback, c.valid_candidate
               FROM rlcr_candidates AS c JOIN simpleqa_items AS q USING (question_id)
               WHERE q.split = 'test' ORDER BY c.question_id, c.model"""
        ))
    candidates = defaultdict(list)
    excluded = Counter()
    for question_id, model, answer, confidence, grade, fallback, valid in complete:
        if grade not in ("CORRECT", "NOT_CORRECT"):
            raise ValueError(f"Unexpected source grade for {model} and {question_id}")
        if not valid or fallback or not answer_key(answer):
            excluded[model] += 1
            continue
        candidates[question_id].append(Candidate(model, answer, confidence, int(grade == "CORRECT")))
    if any(not any(item.model == "RLCR" for item in pool) for pool in candidates.values()):
        raise ValueError("The designated RLCR reference needs one eligible candidate per question")

    setup = report["policy"]["setup"]
    seed, n_fit = setup["seed"], setup["calibration_questions"]
    ids = sorted(candidates, key=lambda key: _stable_key(seed, "split", key))
    if set(ids[n_fit:]) != holdout or len(ids) != n_fit + setup["evaluation_questions"]:
        raise ValueError("Candidate pool disagrees with the original held-out question split")
    if len(complete) != len(ids) * len(MODELS):
        raise ValueError("Expected one recorded rollout per question from each published configuration")
    development = sorted(ids[:n_fit], key=lambda key: _stable_key(seed, "selector-dev", key))
    fit_end = len(development) // 2
    method_end = fit_end + (len(development) - fit_end) // 3
    calibration_end = method_end + (len(development) - method_end) // 2
    partitions = {
        "candidate_calibration": development[:fit_end],
        "method_selection": development[fit_end:method_end],
        "winner_calibration": development[method_end:calibration_end],
        "threshold_tuning": development[calibration_end:],
        "test": ids[n_fit:],
    }
    return candidates, partitions, dict(excluded), seed


def _logit(q):
    probability = max(1e-9, min(1 - 1e-9, q))
    return math.log(probability / (1 - probability))


def fit_agreement_offset(agreed):
    """Fit one regularized log-odds correction for exact candidate agreement."""
    if not agreed:
        return 0.0
    low, high = -8.0, 8.0
    for _ in range(55):
        middle = (low + high) / 2
        gradient = math.fsum(_sigmoid(offset + middle) - z for offset, z in agreed) + middle
        if gradient > 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def candidate_signals(pool, model_calibrators):
    support = Counter(answer_key(item.answer) for item in pool)
    signals = {}
    for item in pool:
        q, = model_calibrators[item.model].predict([item.confidence])
        signals[item.model] = (item, q, support[answer_key(item.answer)])
    return signals


def select_candidate(method, signals, offset):
    """Select using only source confidence, agreement, and fixed tie-breaking."""
    single = {"rlcr_only": "RLCR", "base_only": "Base", "rlvr_only": "RLVR"}
    if method in single:
        model = single[method]
        candidate, q, _ = signals.get(model, signals["RLCR"])
        return candidate, q

    def ranking(model):
        _, q, support = signals[model]
        if method == "max_confidence":
            score = (q,)
        elif method == "agreement_first":
            score = (support, q)
        elif method == "agreement_adjusted":
            score = (_sigmoid(_logit(q) + (offset if support > 1 else 0.0)),)
        else:
            raise ValueError(f"Unknown candidate selection method {method}")
        return (*score, model == "RLCR", model)

    model = max(signals, key=ranking)
    candidate, q, support = signals[model]
    if method == "agreement_adjusted" and support > 1:
        q = _sigmoid(_logit(q) + offset)
    return candidate, q


def _selected(ids, method, signals, offset):
    return [select_candidate(method, signals[key], offset) for key in ids]


def _force_summary(predictions):
    correct = sum(item.correct for item, _ in predictions)
    return {"n": len(predictions), "correct": correct, "accuracy": correct / len(predictions)}


def _bootstrap_accuracy_difference(chosen, reference, seed, draws=1000):
    differences = [a.correct - b.correct for (a, _), (b, _) in zip(chosen, reference, strict=True)]
    randomizer = random.Random(seed)
    bootstrap = sorted(sum(randomizer.choices(differences, k=len(differences))) / len(differences)
                       for _ in range(draws))
    return {
        "difference": sum(differences) / len(differences),
        "paired_question_bootstrap_95": [bootstrap[round((draws - 1) * q)] for q in (0.025, 0.975)],
        "draws": draws,
    }


def coverage_threshold(probabilities, fraction):
    """Choose a global cutoff on validation forecasts; keep whole ties together."""
    counts = Counter(probabilities)
    target = fraction * len(probabilities)
    cumulative = 0
    choices = [(0, math.nextafter(max(probabilities), math.inf))]
    for probability, count in sorted(counts.items(), reverse=True):
        cumulative += count
        choices.append((cumulative, probability))
    return min(choices, key=lambda pair: (abs(pair[0] - target), pair[0]))[1]


def _display_summary(displayed, n):
    correct = sum(item.correct for item in displayed)
    n_display = len(displayed)
    return {
        "displayed": n_display, "judged_correct": correct, "judged_noncorrect": n_display - correct,
        "coverage": n_display / n,
        "noncorrect_rate_among_displayed": 1 - correct / n_display if n_display else None,
    }


def _decision_summary(probabilities, predictions, threshold):
    displayed = [item for p, (item, _) in zip(probabilities, predictions, strict=True) if p >= threshold]
    return _display_summary(displayed, len(predictions))


def _fit_and_test_gate(method, signals, offset, partitions, seed):
    fit = _selected(partitions["winner_calibration"], method, signals, offset)
    calibrator = PlattCalibrator.fit((q for _, q in fit), (item.correct for item, _ in fit))
    validation = _selected(partitions["threshold_tuning"], method, signals, offset)
    test = _selected(partitions["test"], method, signals, offset)
    dev_before = [q for _, q in validation]
    test_before = [q for _, q in test]
    dev_after = calibrator.predict(dev_before)
    test_after = calibrator.predict(test_before)
    choose_labels = [item.correct for item, _ in validation]
    dev_scores = {
        "before": _proper_scores(dev_before, choose_labels),
        "after": _proper_scores(dev_after, choose_labels),
    }
    use_recalibration = dev_scores["after"]["log_loss"] < dev_scores["before"]["log_loss"]
    dev_p = dev_after if use_recalibration else dev_before
    test_p = test_after if use_recalibration else test_before
    order = sorted(range(len(test)), key=lambda index: (
        -test_p[index], _stable_key(seed, "tie", partitions["test"][index])
    ))
    cutoffs = {}
    matched = {}
    for target in COVERAGE_TARGETS:
        cutoff = coverage_threshold(dev_p, target)
        cutoffs[str(target)] = {
            "threshold": cutoff,
            "validation": _decision_summary(dev_p, validation, cutoff),
            "test": _decision_summary(test_p, test, cutoff),
        }
        budget = math.floor(target * len(test) + 0.5)
        matched[str(target)] = _display_summary([test[index][0] for index in order[:budget]], len(test))
    outcomes = [item.correct for item, _ in test]
    return {
        "before_winner_calibration": _proper_scores(test_before, outcomes),
        "after_winner_calibration": _proper_scores(test_after, outcomes),
        "winner_recalibration_validation": dev_scores,
        "winner_recalibration_used": use_recalibration,
        "deployed_forecast_scores": _proper_scores(test_p, outcomes),
        "thresholds_chosen_on_validation": cutoffs,
        "exact_budget_test": matched,
    }


def run_selection(database, report_path):
    database, report_path = Path(database), Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    pools, partitions, excluded, seed = _load_pool(database, report)
    fit_by_model = {
        model: [item for key in partitions["candidate_calibration"] for item in pools[key] if item.model == model]
        for model in MODELS
    }
    calibrators = {
        model: PlattCalibrator.fit((item.confidence for item in items), (item.correct for item in items))
        for model, items in fit_by_model.items()
    }
    signals = {key: candidate_signals(pool, calibrators) for key, pool in pools.items()}
    offset = fit_agreement_offset([
        (_logit(q), item.correct)
        for key in partitions["candidate_calibration"] for item, q, count in signals[key].values()
        if count > 1
    ])
    validation = {
        method: _force_summary(_selected(partitions["method_selection"], method, signals, offset))
        for method in METHODS
    }
    winner = max(SELECTABLE, key=lambda method: validation[method]["accuracy"])
    heldout = {method: _selected(partitions["test"], method, signals, offset) for method in METHODS}
    oracle = sum(any(item.correct for item in pools[key]) for key in partitions["test"])
    return {
        "input_sha256": {"database": sha256(database), "original_report": sha256(report_path)},
        "source": "One published roll-out each from Hotpot Base, RLVR, and RLCR on the pinned SimpleQA items",
        "budget": "All rerankers get the same archived candidate pool; the RLCR-only result is a single-candidate reference",
        "grade": "Published binary judged correct; noncorrect includes all grade-zero outcomes",
        "partition_question_counts": {name: len(ids) for name, ids in partitions.items()},
        "ineligible_candidate_counts": excluded,
        "agreement_log_odds_offset": offset,
        "selector_selected_on_validation": winner,
        "method_selection_validation": validation,
        "forced_answer_test": {method: _force_summary(selected) for method, selected in heldout.items()},
        "selected_vs_rlcr_paired": _bootstrap_accuracy_difference(heldout[winner], heldout["rlcr_only"], seed),
        "candidate_pool_oracle": {
            "questions_with_any_correct_candidate": oracle,
            "n": len(partitions["test"]),
            "accuracy_upper_bound_in_this_pool": oracle / len(partitions["test"]),
        },
        "global_gates": {
            name: _fit_and_test_gate(method, signals, offset, partitions, seed)
            for name, method in (("selected_policy", winner), ("rlcr_only", "rlcr_only"))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=RESULTS_DIR / "relations.sqlite3")
    parser.add_argument("--report", type=Path, default=RESULTS_DIR / "report.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "candidate_selection.json")
    args = parser.parse_args()
    if args.output.resolve() in (args.database.resolve(), args.report.resolve()):
        parser.error("write candidate selection to a separate output file")
    result = run_selection(args.database, args.report)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

"""Isolate confidence calibration and historical thresholds on frozen RLCR outputs."""

import argparse
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3

from .policy import (
    ANSWER_BUDGETS,
    MATCHED_COVERAGE_ANCHOR,
    THRESHOLD_ANCHORS,
    THRESHOLD_SPREAD,
    _candidate,
    _display_metrics,
    _fit_calibration,
    _stable_key,
    _threshold,
)
from .sources import sha256


MODEL = "RLCR"
FEATURES = {"global": None, "history": "history_rank", "shuffled": "shuffled_history_rank"}
SPREAD_SENSITIVITY = (0.0, 0.05, 0.15, 0.30)
RESULTS_DIR = Path(__file__).resolve().parent / "results"
VERIFIED_REVISION = "0dc97e0d28d8233463e005cdc4475cc2a13ba2dc"
VERIFIED_URL = (
    f"https://huggingface.co/datasets/google/simpleqa-verified/resolve/{VERIFIED_REVISION}/simpleqa_verified.csv"
)
VERIFIED_SHA256 = "b5db21155444763543fe31b67e7cf28ce2bb225742a5b889421c5f182e2f92f5"


def _read_inputs(database, published_report):
    source = json.loads(published_report.read_text(encoding="utf-8"))["policy"]
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        candidate_rows = [
            _candidate({
                "question_id": row["question_id"],
                "topic": row["topic"],
                "model": MODEL,
                "grade": row["grade"],
                "confidence": row["published_confidence"],
                "confidence_is_fallback": bool(row["confidence_is_fallback"]),
                "valid_candidate": bool(row["valid_candidate"]),
            })
            for row in connection.execute(
                """SELECT c.*, i.topic FROM rlcr_candidates AS c
                   JOIN simpleqa_items AS i USING (question_id)
                   WHERE c.model = ? AND i.split = 'test' ORDER BY c.question_id""",
                (MODEL,),
            )
        ]
        assignments = {
            row["question_id"]: dict(row)
            for row in connection.execute("SELECT * FROM simpleqa_history_assignments")
        }

    setup = source["setup"]
    seed = setup["seed"]
    fit_count = setup["calibration_questions"]
    question_ids = {row.question_id for row in candidate_rows}
    split_order = sorted(question_ids, key=lambda question_id: _stable_key(seed, "split", question_id))
    if len(candidate_rows) != fit_count + setup["evaluation_questions"]:
        raise ValueError("The frozen candidate count disagrees with the original experiment")
    if set(split_order[fit_count:]) != assignments.keys():
        raise ValueError("The original seeded holdout disagrees with the assignment table")
    fit = [row for row in candidate_rows if row.question_id not in assignments]
    holdout = [row for row in candidate_rows if row.question_id in assignments]
    return fit, holdout, assignments, source


def _margins(eligible, probabilities, assignments, anchor, spread):
    return {
        f"{confidence}_{policy}": [
            q - _threshold(anchor, assignments[row.question_id].get(feature), spread=spread)
            for row, q in zip(eligible, forecasts, strict=True)
        ]
        for confidence, forecasts in probabilities.items()
        for policy, feature in FEATURES.items()
    }


def _selected_metrics(rows, eligible, selections):
    return {
        name: _display_metrics(rows, len(eligible), [eligible[index] for index in selected])
        for name, selected in selections.items()
    }


def _matched_budgets(rows, eligible, probabilities, assignments, seed, spread):
    margins = _margins(eligible, probabilities, assignments, MATCHED_COVERAGE_ANCHOR, spread)
    tie_keys = [_stable_key(seed, "tie", row.question_id) for row in eligible]
    rankings = {
        name: sorted(range(len(eligible)), key=lambda index: (-margin[index], tie_keys[index]))
        for name, margin in margins.items()
    }
    budgets = {}
    for fraction in ANSWER_BUDGETS:
        count = math.floor(fraction * len(eligible) + 0.5)
        selected = {name: set(ranking[:count]) for name, ranking in rankings.items()}
        cells = _selected_metrics(rows, eligible, selected)
        correct = {name: cell["displayed_correct"] for name, cell in cells.items()}
        history_raw = correct["raw_history"] - correct["raw_global"]
        history_calibrated = correct["calibrated_history"] - correct["calibrated_global"]
        budgets[f"{fraction:.2f}"] = {
            "answer_budget": count,
            "cells": cells,
            "correct_count_differences": {
                "history_with_raw": history_raw,
                "history_with_calibration": history_calibrated,
                "calibration_without_history": correct["calibrated_global"] - correct["raw_global"],
                "calibration_with_history": correct["calibrated_history"] - correct["raw_history"],
                "both_vs_neither": correct["calibrated_history"] - correct["raw_global"],
                "interaction": history_calibrated - history_raw,
            },
            "same_global_questions_after_calibration": selected["raw_global"] == selected["calibrated_global"],
            "history_answers_replaced_after_calibration": len(selected["raw_history"] - selected["calibrated_history"]),
        }
    return budgets


def _check_against_original(source, scores, fixed, matched):
    original = source["models"][MODEL]
    for field in ("fit_n", "test_n", "calibrator", "raw", "calibrated", "constant_reference"):
        if scores[field] != original["scores"][field]:
            raise ValueError(f"The original calibration result did not reproduce for {field}")

    policies = {"global": "global", "history": "history", "shuffled": "shuffled_history"}
    for new_case, old_case in (("threshold_scenarios", fixed), ("at_matched_budgets", matched)):
        for value, cells in old_case.items():
            for name, source_name in policies.items():
                if cells[f"calibrated_{name}"] != original["policy"][new_case][value][source_name]:
                    raise ValueError(f"The original calibrated {name} policy did not reproduce at {value}")


def _verified_question_ids(database, verified_csv, heldout_ids):
    digest = sha256(verified_csv)
    if digest != VERIFIED_SHA256:
        raise ValueError("SimpleQA Verified CSV does not match its pinned revision")
    with verified_csv.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if len(source_rows) != 1000 or len({row["original_index"] for row in source_rows}) != 1000:
        raise ValueError("Expected 1,000 unique source records in SimpleQA Verified")
    if len({row["problem"] for row in source_rows}) != 1000:
        raise ValueError("Expected 1,000 unique question texts in SimpleQA Verified")
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        originals = {
            question: (question_id, answer)
            for question_id, question, answer in connection.execute(
                "SELECT question_id, question, reference_answer FROM simpleqa_items"
            )
        }
    same_question = [row for row in source_rows if row["problem"] in originals]
    same_answer = {
        originals[row["problem"]][0]
        for row in same_question
        if originals[row["problem"]][1] == row["answer"]
    }
    matched = same_answer & heldout_ids
    if not matched:
        raise ValueError("The exact-match subset contains no held-out questions")
    return matched, {
        "source_url": VERIFIED_URL,
        "source_sha256": digest,
        "source_questions": len(source_rows),
        "exact_question_text_not_found": len(source_rows) - len(same_question),
        "exact_question_text_reference_differs": len(same_question) - len(same_answer),
        "exact_question_and_reference_matches": len(same_answer),
        "heldout_exact_matches": len(matched),
        "interpretation": (
            "Robustness subset of the existing benchmark. Only unchanged questions and references "
            "are replayed with the existing binary grader outputs and already fitted calibrator."
        ),
    }


def run_factorial(database, published_report, *, verified_csv=None):
    """Replay four main conditions and a shuffled-history control on the same held-out items."""
    database, published_report = Path(database), Path(published_report)
    fit, holdout, assignments, source = _read_inputs(database, published_report)
    seed = source["setup"]["seed"]
    calibrator, scores = _fit_calibration(fit, holdout, bootstrap_samples=0, seed=seed)
    eligible = [row for row in holdout if row.can_display]
    raw = [row.confidence for row in eligible]
    if calibrator is None or len(eligible) != scores["test_n"]:
        raise ValueError("This frozen RLCR replay requires a calibrated model and graded eligible answers")
    probabilities = {"raw": raw, "calibrated": calibrator.predict(raw)}
    fixed = {}
    for anchor in THRESHOLD_ANCHORS:
        margins = _margins(eligible, probabilities, assignments, anchor, THRESHOLD_SPREAD)
        selections = {
            name: [index for index, margin in enumerate(values) if margin >= 0]
            for name, values in margins.items()
        }
        fixed[f"{anchor:.2f}"] = _selected_metrics(holdout, eligible, selections)

    matched = _matched_budgets(holdout, eligible, probabilities, assignments, seed, THRESHOLD_SPREAD)
    _check_against_original(source, scores, fixed, {value: row["cells"] for value, row in matched.items()})
    sensitivity = {}
    for spread in SPREAD_SENSITIVITY:
        replay = _matched_budgets(holdout, eligible, probabilities, assignments, seed, spread)
        sensitivity[f"{spread:.2f}"] = {
            fraction: {
                name: cell["displayed_correct"] for name, cell in budget["cells"].items()
            }
            for fraction, budget in replay.items()
        }

    result = {
        "model": MODEL,
        "candidate_source": "Frozen item-level predictions released by the authors of Beyond Binary Rewards",
        "setup": {
            "seed": seed,
            "fit_questions": len(fit),
            "held_out_questions": len(holdout),
            "eligible_questions": len(eligible),
            "matched_budget_threshold_anchor": MATCHED_COVERAGE_ANCHOR,
            "history_spread": THRESHOLD_SPREAD,
            "history_enters": "Display threshold only; all conditions share candidates and grades.",
            "history_threshold": "clip(anchor + spread * (profile percentile - 0.5), 0, 1)",
            "tie_break": "Shared seeded question-ID hash, without using grades.",
            "preference_outcome": "No observed participant answer-or-abstain choices for the assigned items.",
            "original_calibration_and_policy_reproduced": True,
        },
        "proper_scores_before_display": {
            field: scores[field] for field in ("raw", "calibrated", "constant_reference")
        },
        "fixed_thresholds": fixed,
        "matched_budgets": matched,
        "history_spread_sensitivity_correct_counts": sensitivity,
    }
    if verified_csv is not None:
        subset_ids, audit = _verified_question_ids(database, Path(verified_csv), assignments.keys())
        subset = [row for row in eligible if row.question_id in subset_ids]
        if len(subset) != len(subset_ids):
            raise ValueError("A held-out verified match lacks an eligible candidate")
        subset_probabilities = {
            "raw": [row.confidence for row in subset],
            "calibrated": calibrator.predict(row.confidence for row in subset),
        }
        result["verified_subset"] = {
            "audit": audit,
            "matched_budgets": _matched_budgets(
                subset, subset, subset_probabilities, assignments, seed, THRESHOLD_SPREAD
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=RESULTS_DIR / "relations.sqlite3")
    parser.add_argument("--report", type=Path, default=RESULTS_DIR / "report.json")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "factorial.json")
    parser.add_argument("--verified-csv", type=Path, help="optional pinned SimpleQA Verified CSV")
    args = parser.parse_args()
    inputs = [args.database, args.report]
    if args.verified_csv is not None:
        inputs.append(args.verified_csv)
    if args.output.resolve() in (path.resolve() for path in inputs):
        parser.error("write the factorial result to a separate output file")
    result = run_factorial(args.database, args.report, verified_csv=args.verified_csv)
    result["input_sha256"] = {
        "database": sha256(args.database),
        "original_report": sha256(args.report),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

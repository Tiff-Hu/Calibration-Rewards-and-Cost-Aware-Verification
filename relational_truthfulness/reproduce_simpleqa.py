"""Reproduce the archived SimpleQA proper scores from a minimal CSV."""

import argparse
import csv
import json
from pathlib import Path

from .policy import _confidence_comparison, _proper_scores
from .scoring import PlattCalibrator


def read_split(path):
    splits = {"calibration": [], "test": []}
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            splits[row["split"]].append((float(row["raw_confidence"]), int(row["archived_grade"])))
    if tuple(map(len, splits.values())) != (2160, 2161):
        raise ValueError("Expected the archived 2,160 calibration and 2,161 test records")
    return splits


def run_recalibration(path):
    splits = read_split(path)
    fit_confidence, fit_grade = zip(*splits["calibration"])
    test_confidence, test_grade = zip(*splits["test"])
    calibrator = PlattCalibrator.fit(fit_confidence, fit_grade)
    adjusted = calibrator.predict(test_confidence)
    base_rate = (sum(fit_grade) + 0.5) / (len(fit_grade) + 1)
    constant = [base_rate] * len(test_grade)
    scores = {
        "raw": _proper_scores(test_confidence, test_grade),
        "calibrated": _proper_scores(adjusted, test_grade),
        "constant_reference": _proper_scores(constant, test_grade),
    }
    contrasts = {
        name: _confidence_comparison(forecast, adjusted, test_grade, 2000, 2026)
        for name, forecast in (("raw", test_confidence), ("prevalence", constant))
    }
    return {
        "fit_questions": len(fit_grade),
        "test_questions": len(test_grade),
        "calibrator": {"intercept": calibrator.intercept, "slope": calibrator.slope},
        "prevalence_forecast": base_rate,
        "proper_scores": scores,
        "calibrated_minus_proper_score_comparison": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV of frozen confidence reports and grades")
    parser.add_argument("--output", type=Path, required=True, help="JSON destination for the recalibration results")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Use a separate path for the output")
    result = run_recalibration(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

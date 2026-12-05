"""Rescore fixed SimpleQA decisions under externally observed satisfaction weights."""

import argparse
import json
from pathlib import Path

from .sources import sha256
from .verification import write_json


# Nahar et al., arXiv:2609.16191v1, Table 6 panel A. Estimated marginal means
# on the study's 1–5 response satisfaction scale, rounded as published.
RATING_SOURCE = "https://arxiv.org/html/2609.16191v1"
RATINGS = {
    "low_refusal_with_explanation": (3.769, 2.986, 1.908),
    "high_refusal_with_explanation": (3.776, 3.090, 1.413),
    "low_refusal_without_explanation": (3.753, 2.981, 1.225),
    "high_refusal_without_explanation": (3.745, 3.029, 1.238),
}
OUTCOMES = ("correct_shown", "noncorrect_shown", "withheld")
POLICIES = ("none", "factual_confidence", "decision_assigned", "combined_assigned")


def _score(counts, ratings, always_answer):
    correct, wrong, withheld = counts
    good, bad, no_answer = ratings
    exposures = sum(counts)
    shown_points = correct * good + wrong * bad
    always_points = always_answer[0] * good + always_answer[1] * bad
    return {
        "counts": dict(zip(OUTCOMES, counts, strict=True)),
        "modeled_mean_satisfaction": (shown_points + withheld * no_answer) / exposures,
        "difference_from_always_answer": (shown_points + withheld * no_answer - always_points) / exposures,
        "break_even_withheld_rating": (always_points - shown_points) / withheld if withheld else None,
    }


def analyze(replay):
    design = replay["design"]
    scenarios = len(design["evaluation_reliance"])
    correct = design["audited_correct"] * scenarios
    exposures = design["questions"] * scenarios
    if exposures < 1 or not 0 <= correct <= exposures:
        raise ValueError("The replay must contain exposures and a valid audited count")
    always_answer = (correct, exposures - correct, 0)
    results = {}
    for budget, summary in replay["results"].items():
        counts = {"always_answer_original_candidate": always_answer}
        for name in POLICIES:
            row = summary["policies"][name]
            shown_correct, shown_wrong = row["correct_shown"], row["noncorrect_shown"]
            if (row["exposures"] != exposures or not 0 <= shown_correct <= correct
                    or not 0 <= shown_wrong <= always_answer[1]):
                raise ValueError(f"Unexpected display counts for {name} at budget {budget}")
            counts[name] = (shown_correct, shown_wrong, exposures - shown_correct - shown_wrong)
        results[budget] = {
            arm: {name: _score(values, ratings, always_answer) for name, values in counts.items()}
            for arm, ratings in RATINGS.items()
        }
    return {
        "design": {
            "questions": design["questions"], "scenario_exposures": exposures,
            "source": RATING_SOURCE, "source_table": "Table 6, panel A, estimated marginal means",
            "scale": [1, 5],
            "weights": {arm: dict(zip(OUTCOMES, ratings, strict=True)) for arm, ratings in RATINGS.items()},
            "estimand": "Response-frequency-weighted scenario under a common external rating per response type",
            "limitations": [
                "No participant rated the SimpleQA policy outputs. The ratings transfer from TruthfulQA study stimuli.",
                "Reliance affects the policies' choices. The external satisfaction score counts each exposure once.",
                "The rating scenarios do not model delay, confidence wording, response revision, or session-level effects.",
                "The replay's refusal rates exceed the experimental refusal rates in the external study.",
            ],
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    report = analyze(replay)
    report["design"]["input_sha256"] = sha256(args.replay)
    write_json(args.output, report)


if __name__ == "__main__":
    main()

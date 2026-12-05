"""Compare equal-budget lookup rules with staged confidence forecasts."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from relational_truthfulness.evidence_lookup_cases import (
    agreement_probability,
    candidate_after,
    generate_cases,
    posterior_first,
)
from relational_truthfulness.evidence_lookup_model import train_staged
from relational_truthfulness.evidence_training import ARMS, metrics, pair_uncertainty


DATA_SEED = 20261202
SPLITS = {"train": (48, 120), "calibration": (30, 40), "test": (60, 40)}
LOOKUP_FEE = 0.05
PRIMARY = (0.75, 10)
SETTINGS = (PRIMARY, (0.65, 10), (0.85, 10), (0.75, 5), (0.75, 20))
RULES = ("no_check", "confidence", "source_strength", "expected_payoff", "exact_gain")


def fixed_quota(priority, families, tie_order, per_family):
    """Purchase the same number of checks in each family, with shared ties."""
    selected = np.zeros(len(priority), dtype=bool)
    for family in np.unique(families):
        indices = np.flatnonzero(families == family)
        if not 0 <= per_family <= len(indices):
            raise ValueError("Lookup quota exceeds family size")
        ranking = np.lexsort((tie_order[indices], -priority[indices]))
        selected[indices[ranking[:per_family]]] = True
    return selected


def hypothetical_reports(visible):
    agree = visible.first_is_b
    disagree = np.where(visible.independent, ~agree, agree)
    return agree, disagree


def report_probabilities(visible, belief):
    """Forecast both possible lookup results using only public information."""
    agrees = agreement_probability(belief, visible.second_reliability, visible.independent)
    hypotheses = hypothetical_reports(visible)
    posterior = []
    for report, agreement in zip(hypotheses, (True, ~visible.independent), strict=True):
        first_p = posterior_first(
            belief, visible.second_reliability, visible.independent, agreement
        )
        answer_b = candidate_after(visible, report)
        posterior.append(np.where(answer_b == visible.first_is_b, first_p, 1 - first_p))
    return agrees, posterior


def policy_forecasts(model, visible, *, calibrated):
    """Forecast confidence before looking and under both possible revelations."""
    before = model.pre_confidence(visible, calibrated=calibrated)
    candidates, after = [], []
    for report in hypothetical_reports(visible):
        candidate = candidate_after(visible, report)
        confidence = model.post_confidence(visible, report, candidate, calibrated=calibrated)
        candidates.append(candidate)
        # A known copy repeats the first observation. Keep the pre-check forecast.
        after.append(np.where(visible.independent, confidence, before))
    return before, candidates, after


def response_probabilities(before_show, after_show, prior, agrees, posterior):
    """Analytic probability of correct/noncorrect displays for either action."""
    agree_show, disagree_show = after_show
    correct_pre = before_show * prior
    wrong_pre = before_show * (1 - prior)
    correct_post = agrees * agree_show * posterior[0] + (1 - agrees) * disagree_show * posterior[1]
    wrong_post = (
        agrees * agree_show * (1 - posterior[0])
        + (1 - agrees) * disagree_show * (1 - posterior[1])
    )
    return correct_pre, wrong_pre, correct_post, wrong_post


def allocate(visible, belief, before_show, after_show, threshold, quota, tie_order, exact_gain):
    """Choose purchases without access to realized reports or correctness."""
    weight = threshold / (1 - threshold)
    predicted = response_probabilities(
        before_show, after_show, belief, *report_probabilities(visible, belief)
    )
    c_pre, w_pre, c_post, w_post = predicted
    payoff_gain = c_post - c_pre - weight * (w_post - w_pre) - LOOKUP_FEE
    # Original confidence priority: value of learning a fixed candidate's correctness perfectly.
    confidence_value = belief * (1 - threshold) - np.maximum(belief - threshold, 0)
    scores = {
        "confidence": confidence_value,
        "source_strength": visible.second_reliability,
        "expected_payoff": payoff_gain,
        "exact_gain": exact_gain,
    }
    selected = {"no_check": np.zeros(len(visible), dtype=bool)}
    for name, priority in scores.items():
        # Every allocator sees the same metadata and gives known copies last priority.
        screened = np.where(visible.independent, priority, -np.inf)
        selected[name] = fixed_quota(screened, visible.families, tie_order, quota)
    return selected


def evaluate_purchases(cases, selected, before_show, after_show, candidates,
                       expected_response, wrong_weight):
    """Reveal reports at their selected rows and score expected and realized outcomes."""
    visible = cases.visible
    indices = np.flatnonzero(selected)
    agrees = cases.second_is_b[indices] == visible.first_is_b[indices]
    display = before_show.copy()
    display[indices] = np.where(agrees, after_show[0][indices], after_show[1][indices])
    answer = visible.first_is_b.copy()
    answer[indices] = np.where(agrees, candidates[0][indices], candidates[1][indices])
    correct = display & (answer == cases.truth_is_b)
    wrong = display & (answer != cases.truth_is_b)
    revised = selected & display & (answer != visible.first_is_b)
    replaced_wrong = revised & before_show & correct
    first_wrong = visible.first_is_b != cases.truth_is_b
    withheld_wrong = selected & before_show & ~display & first_wrong
    c_pre, w_pre, c_post, w_post = expected_response
    exact_correct = np.where(selected, c_post, c_pre)
    exact_wrong = np.where(selected, w_post, w_pre)
    realized_net = correct - wrong_weight * wrong - LOOKUP_FEE * selected
    expected_net = exact_correct - wrong_weight * exact_wrong - LOOKUP_FEE * selected
    result = {
        "checks": int(selected.sum()),
        "copied_checks": int((selected & ~visible.independent).sum()),
        "mean_checked_reliability": float(visible.second_reliability[selected].mean()) if indices.size else None,
        "correct_shown": int(correct.sum()),
        "noncorrect_shown": int(wrong.sum()),
        "abstentions": int((~display).sum()),
        "revised_shown": int(revised.sum()),
        "correct_replacements_of_otherwise_displayed_wrong": int(replaced_wrong.sum()),
        "wrong_withheld": int(withheld_wrong.sum()),
        "expected_correct_shown": float(exact_correct.sum()),
        "expected_noncorrect_shown": float(exact_wrong.sum()),
        "expected_net_per_question": float(expected_net.mean()),
        "realized_net_per_question": float(realized_net.mean()),
        "purchases_sha256": hashlib.sha256(np.packbits(selected).tobytes()).hexdigest(),
    }
    return result, expected_net, realized_net


def evaluate_policy(cases, forecasts, threshold, quota, tie_order, *, allocation_belief=None):
    visible = cases.visible
    before, candidates, after = forecasts
    before_show = before >= threshold
    after_show = [confidence >= threshold for confidence in after]
    expected = response_probabilities(
        before_show, after_show, visible.first_reliability,
        *report_probabilities(visible, visible.first_reliability)
    )
    c_pre, w_pre, c_post, w_post = expected
    wrong_weight = threshold / (1 - threshold)
    # Benchmark the best allocation for this model's display choices from the
    # known generator. This calculation averages over possible lookup results.
    exact_gain = c_post - c_pre - wrong_weight * (w_post - w_pre) - LOOKUP_FEE
    belief = before if allocation_belief is None else allocation_belief
    purchases = allocate(visible, belief, before_show, after_show, threshold, quota, tie_order, exact_gain)
    evaluations = {
        name: evaluate_purchases(
            cases, selected, before_show, after_show, candidates, expected, wrong_weight
        )
        for name, selected in purchases.items()
    }
    overlap = int((purchases["confidence"] & purchases["expected_payoff"]).sum())
    selection = {"confidence_payoff_overlap": overlap,
                 "confidence_checks_changed_by_payoff": int(purchases["confidence"].sum()) - overlap}
    return evaluations, selection


def diagnostics(cases, forecasts):
    visible = cases.visible
    before, candidates, after = forecasts
    agrees = visible.first_is_b == cases.second_is_b
    answer = np.where(agrees, candidates[0], candidates[1])
    posterior = posterior_first(
        visible.first_reliability, visible.second_reliability, visible.independent, agrees
    )
    return {
        "first_report": metrics(
            before, visible.first_is_b == cases.truth_is_b, visible.first_reliability
        ),
        "both_reports_if_all_checked": metrics(
            np.where(agrees, after[0], after[1]), answer == cases.truth_is_b,
            np.where(answer == visible.first_is_b, posterior, 1 - posterior),
        ),
    }


def mean_records(records):
    return {
        field: float(np.mean([item[field] for item in records]))
        for field, value in records[0].items() if isinstance(value, (int, float))
    }


def summarize_setting(cases, forecasts, threshold, quota, tie_order):
    evaluations = {}
    selection = {}
    for seed, training_arms in forecasts.items():
        evaluations[seed], selection[seed] = {}, {}
        for arm, forecast in training_arms.items():
            evaluations[seed][arm], selection[seed][arm] = evaluate_policy(
                cases, forecast, threshold, quota, tie_order
            )
    averages = {
        arm: {
            rule: mean_records([run[arm][rule][0] for run in evaluations.values()])
            for rule in RULES
        }
        for arm in ARMS
    }
    contrasts = defaultdict(list)
    for run in evaluations.values():
        for arm in ARMS:
            for reference in ("confidence", "source_strength", "no_check"):
                contrasts[f"{arm}.expected_payoff_minus_{reference}"].append(
                    run[arm]["expected_payoff"][1] - run[arm][reference][1]
                )
        for rule in ("confidence", "expected_payoff"):
            contrasts[f"rlcr_minus_correctness_only.{rule}"].append(
                run["rlcr"][rule][1] - run["correctness_only"][rule][1]
            )
    contrasts["interaction_payoff_minus_confidence"] = [
        a - b for a, b in zip(contrasts["rlcr.expected_payoff_minus_confidence"],
                              contrasts["correctness_only.expected_payoff_minus_confidence"], strict=True)
    ]
    return {
        "cutoff": threshold, "wrong_answer_penalty": threshold / (1 - threshold),
        "checks_per_family": quota, "mean_across_seeds": averages,
        "selection": {arm: mean_records([value[arm] for value in selection.values()]) for arm in ARMS},
        "paired_expected_utility_differences": {
            name: pair_uncertainty(values, cases.visible.families, DATA_SEED)
            for name, values in contrasts.items()
        },
        "per_seed": {
            seed: {arm: {rule: value[0] for rule, value in policies.items()}
                   for arm, policies in arms.items()}
            for seed, arms in evaluations.items()
        },
    }


def compare_allocation_beliefs(cases, forecasts, tie_order):
    """Swap only the ranking belief while holding the RLCR response policy fixed."""
    differences = defaultdict(list)
    records = defaultdict(list)
    changes = []
    for models in forecasts.values():
        rlcr, control = models["rlcr"], models["correctness_only"]
        own, _ = evaluate_policy(cases, rlcr, *PRIMARY, tie_order)
        swapped, _ = evaluate_policy(cases, rlcr, *PRIMARY, tie_order, allocation_belief=control[0])
        if not np.array_equal(own["no_check"][1], swapped["no_check"][1]):
            raise RuntimeError("The allocation-only swap changed the no-check response")
        for rule in ("confidence", "expected_payoff"):
            differences[rule].append(own[rule][1] - swapped[rule][1])
            records[rule].append({
                "using_rlcr_for_ranking": own[rule][0]["expected_net_per_question"],
                "using_correctness_only_for_ranking": swapped[rule][0]["expected_net_per_question"],
            })
        changes.append(own["expected_payoff"][0]["purchases_sha256"] !=
                       swapped["expected_payoff"][0]["purchases_sha256"])
    return {
        "design": "Exploratory swap of only the pre-lookup confidence used for ranking; RLCR response gates are fixed",
        "expected_utility": {rule: mean_records(values) for rule, values in records.items()},
        "rlcr_belief_minus_correctness_only_belief": {
            rule: pair_uncertainty(values, cases.visible.families, DATA_SEED)
            for rule, values in differences.items()
        },
        "seeds_with_changed_payoff_selection": sum(changes),
    }


def case_records(cases):
    visible = cases.visible
    for index, identifier in enumerate(visible.ids):
        yield {
            "id": str(identifier), "family": str(visible.families[index]),
            "first_report": "B" if visible.first_is_b[index] else "A",
            "first_reliability": float(visible.first_reliability[index]),
            "lookup_provenance": "independent" if visible.independent[index] else "copy",
            "lookup_reliability": float(visible.second_reliability[index]),
            "lookup_report": "B" if cases.second_is_b[index] else "A",
            "hidden_truth": "B" if cases.truth_is_b[index] else "A",
        }


def run_experiment(checkpoints_path):
    splits = {split: generate_cases(DATA_SEED, split, *sizes) for split, sizes in SPLITS.items()}
    forecasters, training = train_staged(checkpoints_path, splits["train"], splits["calibration"])
    test = splits["test"]
    visible = test.visible
    tie_order = np.random.default_rng(DATA_SEED).permutation(len(test))
    diagnostics_by_version, evaluations, allocation_only = {}, {}, {}
    for version in ("recalibrated", "raw"):
        forecasts = {
            seed: {arm: policy_forecasts(model, visible, calibrated=version == "recalibrated")
                   for arm, model in models.items()}
            for seed, models in forecasters.items()
        }
        diagnostics_by_version[version] = {
            seed: {arm: diagnostics(test, forecast) for arm, forecast in models.items()}
            for seed, models in forecasts.items()
        }
        settings = SETTINGS if version == "recalibrated" else (PRIMARY,)
        evaluations[version] = [
            summarize_setting(test, forecasts, threshold, quota, tie_order) for threshold, quota in settings
        ]
        allocation_only[version] = compare_allocation_beliefs(test, forecasts, tie_order)
    test_file = "".join(json.dumps(row, sort_keys=True) + "\n" for row in case_records(test))
    return {
        "data_seed": DATA_SEED, "split_design": dict(SPLITS), "lookup_fee": LOOKUP_FEE,
        "test_pool_sha256": hashlib.sha256(test_file.encode()).hexdigest(),
        "test_pool": {
            "questions": len(test), "families": len(set(visible.families)),
            "independent_checks": int(visible.independent.sum()),
            "stronger_independent_checks": int((
                visible.independent & (visible.second_reliability > visible.first_reliability)
            ).sum()),
            "candidate_would_change_on_reveal": int((candidate_after(visible, test.second_is_b)
                                                     != visible.first_is_b).sum()),
        },
        "training": training, "confidence_diagnostics": diagnostics_by_version, "evaluations": evaluations,
        "allocation_only_check": allocation_only,
    }, test_file


def main():
    directory = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=directory / "evidence_training_checkpoints.json")
    parser.add_argument("--output", type=Path, default=directory / "evidence_lookup.json")
    parser.add_argument("--test-pool", type=Path, default=directory / "evidence_lookup_test.jsonl")
    args = parser.parse_args()
    result, test_file = run_experiment(args.checkpoints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.test_pool.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    args.test_pool.write_text(test_file)
    print(f"Wrote {args.output} and {args.test_pool}")


if __name__ == "__main__":
    main()

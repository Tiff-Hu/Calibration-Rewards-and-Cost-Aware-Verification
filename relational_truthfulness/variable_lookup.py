"""Paired factorial replay of lookup allocation with variable prices and quality."""

import argparse
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path

import numpy as np

from relational_truthfulness.evidence_lookup import DATA_SEED, SPLITS
from relational_truthfulness.evidence_lookup_cases import VisibleCases, generate_cases
from relational_truthfulness.evidence_lookup_model import train_staged
from relational_truthfulness.scoring import PlattCalibrator
from relational_truthfulness.variable_lookup_cases import (
    COST_TICK, FIRST_RELIABILITIES, FLAT_COST, MAX_SOURCES, READING_WORDS, generate_workload,
)

RESULTS = Path(__file__).resolve().parent / "results"
THRESHOLD = 0.75
WRONG_PENALTY = 3
BUDGET = 16 * FLAT_COST
REFERENCE_QUALITY = 0.78
CONDITIONS = {
    "flat_narrow": (False, False),
    "variable_narrow": (True, False),
    "flat_wide": (False, True),
    "variable_wide": (True, True),
}
RULES = ("confidence", "payoff", "oracle", "no_check")
DEVELOPMENT = range(21000, 21032)
PILOT = range(31000, 31032)
ONE_SOURCE = range(41000, 41032)
HOLDOUT_START = 51000
SEQUENTIAL_START = 61000
SEQUENTIAL_COUNT = 128
TARGET_HALF_WIDTH = 0.02
MIN_HOLDOUT = 96
MAX_HOLDOUT = 256
BOOTSTRAP_DRAWS = 4000
REVEALS = {
    count: np.asarray(list(product((False, True), repeat=count)), dtype=bool)
    for count in range(1, MAX_SOURCES + 1)
}


@dataclass(frozen=True)
class Option:
    sources: tuple[int, ...]
    ticks: int
    confidence_gain: float
    payoff_gain: float
    oracle_gain: float
    exact_gross: float


def response(p_first):
    """Return 1 for the initial answer, -1 for the alternative, 0 for abstention."""
    return np.where(p_first >= THRESHOLD, 1, np.where(p_first <= 1 - THRESHOLD, -1, 0))


def likelihoods(reports, reliability):
    """Likelihood for each branch under each of the two possible truths."""
    given_first = np.prod(np.where(reports, reliability, 1 - reliability), axis=-1)
    given_other = np.prod(np.where(reports, 1 - reliability, reliability), axis=-1)
    return given_first, given_other


def branches(prior, reliability, revealed):
    given_first, given_other = likelihoods(revealed, reliability)
    return prior * given_first, (1 - prior) * given_other


def gross_from_branches(decisions, joint_first, joint_other):
    return np.sum(np.where(
        decisions == 1,
        joint_first - WRONG_PENALTY * joint_other,
        np.where(decisions == -1, joint_other - WRONG_PENALTY * joint_first, 0.0),
    ))


def confidence_gross(prior, count, reference_quality):
    """Finite generic-report version of the original fixed-candidate verdict score."""
    if count == 0:
        return 0.0
    joint_first, joint_other = branches(prior, reference_quality, REVEALS[count])
    best_after = np.maximum(joint_first - WRONG_PENALTY * joint_other, 0.0).sum()
    best_now = max(prior - WRONG_PENALTY * (1 - prior), 0.0)
    return float(best_after - best_now)


def make_options(prior, truth_probability, forecast, exact, quotes, limit, reference_quality):
    """Enumerate prequoted bundles without looking at their actual votes or labels."""
    none = response(prior)
    estimated_now = gross_from_branches(none, prior, 1 - prior)
    exact_now = gross_from_branches(none, truth_probability, 1 - truth_probability)
    options = [Option((), 0, 0.0, 0.0, 0.0, float(exact_now))]
    for count in range(1, min(len(quotes), limit) + 1):
        confidence = confidence_gross(prior, count, reference_quality)
        for sources in combinations(range(len(quotes)), count):
            index = list(sources)
            reports = REVEALS[count]
            estimated = branches(prior, forecast[index], reports)
            decisions = response(estimated[0] / (estimated[0] + estimated[1]))
            exact_branches = branches(truth_probability, exact[index], reports)
            exact_gross = gross_from_branches(decisions, *exact_branches)
            ticks = int(quotes[index].sum())
            price = COST_TICK * ticks
            options.append(Option(
                sources, ticks,
                confidence - price,
                float(gross_from_branches(decisions, *estimated) - estimated_now - price),
                float(exact_gross - exact_now - price),
                float(exact_gross),
            ))
    return options


def budget_select(all_options, budget_ticks, score_field):
    """Exact multiple-choice knapsack. The zero-cost option is always available."""
    values = np.zeros(budget_ticks + 1)
    back = np.zeros((len(all_options), budget_ticks + 1), dtype=int)
    for case, options in enumerate(all_options):
        best = values.copy()
        for j, option in enumerate(options[1:], 1):
            ticks = option.ticks
            if ticks > budget_ticks:
                continue
            proposed = values[:budget_ticks + 1 - ticks] + getattr(option, score_field)
            improve = proposed > best[ticks:] + 1e-12
            best[ticks:][improve] = proposed[improve]
            back[case, ticks:][improve] = j
        values = best
    remaining = int(np.argmax(values))
    chosen = []
    for index in range(len(all_options) - 1, -1, -1):
        option = all_options[index][back[index, remaining]]
        chosen.append(option)
        remaining -= option.ticks
    return list(reversed(chosen))


def score_workload(workload, prior, forecast, selected):
    costs = np.asarray([option.ticks for option in selected])
    choices = response(prior)
    for i, option in enumerate(selected):
        if option.sources:
            indices = list(option.sources)
            first, other = branches(prior[i], forecast[i, indices], workload.votes[i, indices])
            choices[i] = response(first / (first + other))
    shown = choices != 0
    correct = shown & ((choices == 1) == workload.truth)
    wrong = shown & ~correct
    net = correct.astype(float) - WRONG_PENALTY * wrong - COST_TICK * costs
    expected_net = np.asarray([option.exact_gross for option in selected]) - COST_TICK * costs
    return {
        "net_per_question": float(net.mean()),
        "expected_net_per_question": float(expected_net.mean()),
        "correct_shown": int(correct.sum()),
        "wrong_shown": int(wrong.sum()),
        "abstentions": int((~shown).sum()),
        "spend_ticks": int(costs.sum()),
        "sources_bought": sum(len(option.sources) for option in selected),
        "cases_checked": sum(bool(option.sources) for option in selected),
        "bundles_bought": sum(len(option.sources) > 1 for option in selected),
    }, net


def fit_reliability(wide):
    signals, correct = [], []
    for seed in DEVELOPMENT:
        block = generate_workload(seed, variable_price=False, wide_quality=wide)
        signals.extend(block.quality_signal[block.active])
        grades = block.votes == block.truth[:, None]
        correct.extend(grades[block.active])
    return PlattCalibrator.fit(signals, correct)


def reliability_forecast(calibrator, workload):
    forecast = np.full(workload.active.shape, REFERENCE_QUALITY)
    probabilities = calibrator.predict(workload.quality_signal[workload.active])
    forecast[workload.active] = np.clip(probabilities, 0.5001, 0.9999)
    return forecast


def initial_forecasts(checkpoints):
    """Reuse the original staged RLCR fits, averaging across seeds and letter labels."""
    train = generate_cases(DATA_SEED, "train", *SPLITS["train"])
    calibration = generate_cases(DATA_SEED, "calibration", *SPLITS["calibration"])
    models, metadata = train_staged(checkpoints, train, calibration)
    levels = np.repeat(FIRST_RELIABILITIES, 2)
    letters = np.tile((False, True), len(FIRST_RELIABILITIES))
    visible = VisibleCases(
        letters, levels, np.repeat(REFERENCE_QUALITY, len(levels)), np.ones(len(levels), dtype=bool),
        np.repeat("forecast-reference", len(levels)), np.arange(len(levels)),
    )
    values = np.mean([pair["rlcr"].pre_confidence(visible) for pair in models.values()], axis=0)
    return dict(zip(FIRST_RELIABILITIES, values.reshape(-1, 2).mean(axis=1), strict=True)), metadata


def inputs_for(seed, flags, calibrators, priors):
    workload = generate_workload(seed, variable_price=flags[0], wide_quality=flags[1])
    prior = np.array([priors[float(level)] for level in workload.first_p])
    forecast = reliability_forecast(calibrators[flags[1]], workload)
    return workload, prior, forecast


def run_bundle_block(seed, flags, calibrators, priors, one_source=False):
    workload, prior, forecast = inputs_for(seed, flags, calibrators, priors)
    limit = 1 if one_source else MAX_SOURCES
    counts = np.minimum(workload.active.sum(axis=1), limit)
    options = [
        make_options(prior[i], workload.first_p[i], forecast[i, :count],
                     workload.true_reliability[i, :count], workload.quote[i, :count],
                     limit, REFERENCE_QUALITY)
        for i, count in enumerate(counts)
    ]
    metrics, net = {}, {}
    for rule in RULES:
        selected = (
            [case[0] for case in options] if rule == "no_check"
            else budget_select(options, BUDGET, f"{rule}_gain")
        )
        metrics[rule], net[rule] = score_workload(workload, prior, forecast, selected)
        if metrics[rule]["spend_ticks"] > BUDGET:
            raise RuntimeError("Exceeded workload budget")
    active = workload.active[:, :limit]
    votes = workload.votes[:, :limit]
    predicted_quality = forecast[:, :limit]
    first = prior[:, None] * np.where(votes, predicted_quality, 1 - predicted_quality)
    other = (1 - prior[:, None]) * np.where(votes, 1 - predicted_quality, predicted_quality)
    before = response(prior)[:, None]
    after = response(first / (first + other))
    truth = workload.truth[:, None]
    shown_wrong_before = (before != 0) & ((before == 1) != truth)
    shown_right_after = (after != 0) & ((after == 1) == truth)
    design = {
        "mean_offer_ticks": float(workload.quote[:, :limit][active].mean()),
        "mean_true_reliability": float(workload.true_reliability[:, :limit][active].mean()),
        "quality_forecast_squared_error": float(np.mean(
            (forecast[:, :limit][active] - workload.true_reliability[:, :limit][active]) ** 2
        )),
        "single_offers": int(active.sum()),
        "single_offer_confirms_display": int((active & (before != 0) & (before == after)
                                              & ((before == 1) == votes)).sum()),
        "single_offer_corrects_wrong_display": int((active & shown_wrong_before & shown_right_after).sum()),
        "single_offer_leaves_response_unchanged": int((active & (before == after)).sum()),
    }
    gain = net["payoff"] - net["confidence"]
    cells = np.array([
        [gain[(workload.first_p == level) & (workload.active.sum(axis=1) == count)].mean()
         for count in range(1, MAX_SOURCES + 1)]
        for level in FIRST_RELIABILITIES
    ])
    return metrics, cells, design


def mean_fields(records):
    return {key: float(np.mean([entry[key] for entry in records])) for key in records[0]}


def describe_gains(gains):
    gains = np.asarray(gains)
    indices = np.random.default_rng(17203).integers(
        len(gains), size=(BOOTSTRAP_DRAWS, len(gains))
    )
    interval = np.quantile(gains[indices].mean(axis=1), (0.025, 0.975))
    return {
        "mean": float(gains.mean()),
        "mean_ci95_workload_bootstrap": interval.tolist(),
        "median": float(np.median(gains)),
        "p10": float(np.quantile(gains, 0.1)),
        "win_fraction": float(np.mean(gains > 1e-12)),
        "tie_fraction": float(np.mean(np.abs(gains) <= 1e-12)),
        "loss_fraction": float(np.mean(gains < -1e-12)),
    }


def collect_bundle_blocks(seeds, calibrators, priors, one_source=False):
    outcomes = {}
    for name, flags in CONDITIONS.items():
        blocks = [run_bundle_block(seed, flags, calibrators, priors, one_source) for seed in seeds]
        gains = [block[0]["payoff"]["net_per_question"] - block[0]["confidence"]["net_per_question"]
                 for block in blocks]
        outcomes[name] = {
            "metrics": {rule: mean_fields([block[0][rule] for block in blocks]) for rule in RULES},
            "realized_gap": describe_gains(gains),
            "paired_workload_gains": gains,
            "cell_gain_by_initial_and_sources": np.mean([block[1] for block in blocks], axis=0).tolist(),
            "design_diagnostics": mean_fields([block[2] for block in blocks]),
        }
    return outcomes


def contrasts(outcomes):
    realized = {name: np.asarray(block["paired_workload_gains"]) for name, block in outcomes.items()}
    variable_narrow = realized["variable_narrow"] - realized["flat_narrow"]
    variable_wide = realized["variable_wide"] - realized["flat_wide"]
    quality_flat = realized["flat_wide"] - realized["flat_narrow"]
    quality_variable = realized["variable_wide"] - realized["variable_narrow"]
    return {
        "price": (variable_narrow + variable_wide) / 2,
        "quality": (quality_flat + quality_variable) / 2,
        "price_quality_interaction": variable_wide - variable_narrow,
        "price_under_narrow": variable_narrow,
        "price_under_wide": variable_wide,
    }


def run_sequential(calibrators, priors):
    from relational_truthfulness.variable_lookup_adaptive import run_adaptive

    rules = ("confidence", "payoff")
    outcome = {}
    for mode in ("known_prices", "uncertain_prices"):
        records = {rule: [] for rule in rules}
        for seed in range(SEQUENTIAL_START, SEQUENTIAL_START + SEQUENTIAL_COUNT):
            workload, prior, forecast = inputs_for(seed, (True, True), calibrators, priors)
            for rule in rules:
                record = run_adaptive(
                    workload, prior, forecast, BUDGET, rule, uncertain=(mode == "uncertain_prices"),
                )
                if record["spend_ticks"] > BUDGET:
                    raise RuntimeError("Sequential run exceeded workload budget")
                records[rule].append(record)
        gains = [payoff["net_per_question"] - confidence["net_per_question"]
                 for confidence, payoff in zip(records["confidence"], records["payoff"], strict=True)]
        outcome[mode] = {
            "metrics": {rule: mean_fields(rows) for rule, rows in records.items()},
            "realized_gap": describe_gains(gains),
            "paired_workload_gains": gains,
        }
    uncertainty = np.asarray(outcome["uncertain_prices"]["paired_workload_gains"])
    known = np.asarray(outcome["known_prices"]["paired_workload_gains"])
    return {"outcomes": outcome, "increment_from_uncertainty": describe_gains(uncertainty - known)}


def run_experiment(checkpoints, include_sequential=True):
    priors, metadata = initial_forecasts(checkpoints)
    calibrators = {wide: fit_reliability(wide) for wide in (False, True)}
    print("Running the one-source and factorial development pilots", flush=True)
    one_source = collect_bundle_blocks(ONE_SOURCE, calibrators, priors, one_source=True)
    pilot = collect_bundle_blocks(PILOT, calibrators, priors)
    pilot_price = contrasts(pilot)["price"]
    pilot_std = float(pilot_price.std(ddof=1))
    sample_size = min(MAX_HOLDOUT, max(MIN_HOLDOUT, math.ceil((1.96 * pilot_std / TARGET_HALF_WIDTH) ** 2)))
    print(f"Running {sample_size} held-out workloads per factorial condition", flush=True)
    holdout = collect_bundle_blocks(range(HOLDOUT_START, HOLDOUT_START + sample_size), calibrators, priors)
    report = {
        "design": {
            "cost_points_per_tick": COST_TICK,
            "flat_price_ticks": FLAT_COST,
            "budget_ticks": BUDGET,
            "display_cutoff": THRESHOLD,
            "correct_points": 1,
            "wrong_points": -WRONG_PENALTY,
            "reading_effort_proxy_words": READING_WORDS,
            "initial_truth_probabilities": FIRST_RELIABILITIES,
            "offered_source_counts": (1, 2, 3, 4),
            "cases_per_workload": 64,
            "quality_reference_for_confidence_baseline": REFERENCE_QUALITY,
            "initial_rlcr_forecasts": priors,
            "quality_fit_blocks_per_regime": len(DEVELOPMENT),
            "quality_fit": {str(wide): vars(fit) for wide, fit in calibrators.items()},
            "initial_checkpoint_sha256": metadata["source_checkpoints_sha256"],
            "one_source_blocks_per_condition": len(ONE_SOURCE),
            "pilot_blocks_per_condition": len(PILOT),
            "pilot_primary_sd": pilot_std,
            "target_hypothetical_ci_half_width": TARGET_HALF_WIDTH,
            "holdout_blocks_per_condition": sample_size,
            "sequential_blocks_per_mode": SEQUENTIAL_COUNT if include_sequential else 0,
        },
        "one_source_pilot": one_source,
        "one_source_price_contrast": describe_gains(contrasts(one_source)["price"]),
        "factorial_pilot": pilot,
        "conditions": holdout,
        "contrasts": {name: describe_gains(values) for name, values in contrasts(holdout).items()},
    }
    if include_sequential:
        print("Running the sequential quoted/uncertain-price follow-up", flush=True)
        report["sequential"] = run_sequential(calibrators, priors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=RESULTS / "evidence_training_checkpoints.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "variable_lookup.json")
    parser.add_argument("--bundle-only", action="store_true", help="skip the sequential follow-up")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoints.resolve():
        parser.error("write replay results to a file other than the checkpoints")
    result = run_experiment(args.checkpoints, include_sequential=not args.bundle_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.no_plots:
        from relational_truthfulness.variable_lookup_plots import write_plots

        write_plots(result, args.output.parent)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

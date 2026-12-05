"""A sequential lookup replay with quoted prices and uncertain final charges."""

import numpy as np

from relational_truthfulness.variable_lookup_cases import COST_TICK


DISPLAY_CUTOFF = 0.75
REFERENCE_RELIABILITY = 0.78


def _report_branches(belief, reliability):
    """Return branch probabilities and posteriors, support first and oppose second."""
    correct_support = belief * reliability
    support = correct_support + (1 - belief) * (1 - reliability)
    correct_oppose = belief * (1 - reliability)
    oppose = correct_oppose + (1 - belief) * reliability
    chances = np.stack((support, oppose), axis=-1)
    posteriors = np.stack((correct_support / support, correct_oppose / oppose), axis=-1)
    return chances, posteriors


def _display_value(belief, allow_switch):
    confidence = np.maximum(belief, 1 - belief) if allow_switch else belief
    return np.maximum(4 * confidence - 3, 0)


def _plan(belief, quality, available, quotes, reserves, remaining, allow_switch):
    """Score a first look and the option of one affordable follow-up in each branch."""
    first_chances, first_posteriors = _report_branches(belief[:, None], quality)
    first_value = _display_value(first_posteriors, allow_switch)
    current_value = _display_value(belief, allow_switch)
    first_gain = np.sum(first_chances * first_value, axis=-1) - current_value[:, None]

    # Layout of the second-step arrays: question, first source, first report,
    # then second source (and its possible report where applicable).
    second_chances, second_posteriors = _report_branches(
        first_posteriors[..., None], quality[:, None, None, :],
    )
    second_value = np.sum(second_chances * _display_value(second_posteriors, allow_switch), axis=-1)
    second_gain = second_value - first_value[..., None] - quotes[:, None, None, :] * COST_TICK
    different_source = ~np.eye(quotes.shape[1], dtype=bool)
    affordable = reserves[:, :, None] + reserves[:, None, :] <= remaining
    can_follow = available[:, None, :] & different_source & affordable
    second_gain = np.where(can_follow[:, :, None, :], second_gain, -np.inf)
    best_second = np.argmax(second_gain, axis=-1)
    best_gain = np.maximum(np.max(second_gain, axis=-1), 0)
    second_quote = np.where(best_gain > 0, quotes[np.arange(len(belief))[:, None, None], best_second], 0)

    net_gain = first_gain - quotes * COST_TICK + np.sum(first_chances * best_gain, axis=-1)
    expected_ticks = quotes + np.sum(first_chances * second_quote, axis=-1)
    admissible = available & (reserves <= remaining) & (net_gain > 0)
    priority = np.full(net_gain.shape, -np.inf)
    np.divide(net_gain, expected_ticks, out=priority, where=admissible)
    return priority


def run_adaptive(workload, prior, predicted_quality, budget_ticks, rule, *, uncertain=True):
    """Buy at most one source at a time and replan after each realized report and charge."""
    if rule not in ("confidence", "payoff"):
        raise ValueError("Adaptive lookup rule must be 'confidence' or 'payoff'")
    if not isinstance(budget_ticks, (int, np.integer)) or budget_ticks < 0:
        raise ValueError("A nonnegative integer budget is required")

    quoted = np.asarray(workload.quote)
    reserve = np.asarray(workload.max_cost) if uncertain else quoted
    available = np.asarray(workload.active, dtype=bool).copy()
    posterior = np.asarray(prior, dtype=float).copy()
    quality = np.asarray(predicted_quality, dtype=float)
    if available.ndim != 2 or not available.size or available.shape[0] != posterior.size:
        raise ValueError("Workload must have one row per forecast and at least one offered source slot")
    if posterior.shape != (available.shape[0],) or any(
        array.shape != available.shape for array in (quoted, reserve, quality)
    ):
        raise ValueError("Mismatched probabilities, costs or source availability")
    if not np.all(np.isfinite(posterior) & (posterior >= 0) & (posterior <= 1)):
        raise ValueError("Initial beliefs must lie between zero and one")
    if not np.all(np.isfinite(quality[available]) & (quality[available] > 0) & (quality[available] < 1)):
        raise ValueError("Source reliability estimates must lie strictly between zero and one")
    if quoted.dtype.kind not in "iu" or reserve.dtype.kind not in "iu" or np.any(
        available & ((quoted <= 0) | (reserve < quoted))
    ):
        raise ValueError("Each active source needs positive integer prices and a valid reserve")
    quality = np.where(available, quality, REFERENCE_RELIABILITY)

    use_payoff = rule == "payoff"
    reference_quality = np.full(available.shape, REFERENCE_RELIABILITY)
    per_case = np.zeros(len(posterior), dtype=int)
    spend = 0
    while spend < budget_ticks:
        belief = posterior if use_payoff else np.maximum(posterior, 1 - posterior)
        plan_quality = quality if use_payoff else reference_quality
        priorities = _plan(belief, plan_quality, available, quoted, reserve, budget_ticks - spend, use_payoff)
        best = int(np.argmax(priorities))
        case, source = np.unravel_index(best, priorities.shape)
        if not np.isfinite(priorities[case, source]):
            break

        # A conservative reserve is used for affordability. The reports and true
        # cost are observed only here, after the scheduling decision is final.
        cost = workload.actual_cost[case, source] if uncertain else quoted[case, source]
        if (
            not isinstance(cost, (int, np.integer))
            or not 0 < cost <= reserve[case, source] <= budget_ticks - spend
        ):
            raise ValueError("A realized lookup charge violated its budget reserve")
        _, belief_after = _report_branches(posterior[case], quality[case, source])
        posterior[case] = belief_after[0 if workload.votes[case, source] else 1]
        spend += int(cost)
        per_case[case] += 1
        available[case, source] = False

    candidate = posterior >= 0.5
    displayed = np.maximum(posterior, 1 - posterior) >= DISPLAY_CUTOFF
    correct = int(np.count_nonzero(displayed & (candidate == workload.truth)))
    wrong = int(np.count_nonzero(displayed & (candidate != workload.truth)))
    return {
        "net_per_question": (correct - 3 * wrong - spend * COST_TICK) / len(posterior),
        "correct_shown": correct,
        "wrong_shown": wrong,
        "abstentions": len(posterior) - correct - wrong,
        "spend_ticks": spend,
        "quoted_spend_ticks": int(quoted[workload.active & ~available].sum()),
        "sources_bought": int(per_case.sum()),
        "cases_checked": int(np.count_nonzero(per_case)),
        "cases_rechecked": int(np.count_nonzero(per_case > 1)),
        "cases_stopped_with_sources_left": int(np.count_nonzero((per_case > 0) & available.any(axis=1))),
        "budget": int(budget_ticks),
    }

import unittest
from dataclasses import replace

from relational_truthfulness.trained_verification import (
    COST,
    RELIANCE,
    Case,
    _confidence_offsets,
    _crossfit,
    _decide,
    _metrics,
    _summarize,
)


class TrainedVerificationTest(unittest.TestCase):
    def setUp(self):
        self.cases = {}
        for cohort in ("pilot", "expansion"):
            for index in range(6):
                key = f"{cohort}-{index}"
                grade = index % 2
                self.cases[key] = Case(key, key, cohort, (index + 1) * 0.04,
                                       "supports" if grade else "contradicts", grade, grade, False)

    def test_unpaid_or_unresolved_evidence_keeps_confidence_and_display(self):
        offsets = _confidence_offsets(self.cases.values())
        case = self.cases["pilot-5"]
        unpaid = _decide(case, 0.8, False, offsets)
        unresolved = _decide(replace(case, verdict="unresolved"), 0.8, True, offsets)
        contradicted = _decide(replace(case, verdict="contradicts"), 0.8, True, offsets)
        self.assertEqual(unpaid.confidence, unresolved.confidence)
        self.assertEqual(unpaid.shown, unresolved.shown)
        self.assertGreater(unpaid.confidence, contradicted.confidence)
        self.assertFalse(contradicted.shown)

    def test_heldout_grades_and_verdicts_cannot_change_same_fold_fit_or_allocation(self):
        original, _, fits = _crossfit(self.cases)
        heldout = set(fits[0]["test_ids"])
        changed_cases = {key: replace(case, grade=1 - case.grade, verdict="unresolved") if key in heldout else case
                         for key, case in self.cases.items()}
        changed, _, changed_fits = _crossfit(changed_cases)
        self.assertEqual(fits[0], changed_fits[0])
        rlcr_scores = fits[0]["estimated_reward_gains"]["learned_rlcr"]
        self.assertEqual([row["gain"] for row in rlcr_scores[:3]], [row["gain"] for row in rlcr_scores[3:]])
        for budget, policies in original.items():
            for policy, rows in policies.items():
                other = changed[budget][policy]
                self.assertEqual([row.checked for row in rows if row.question_id in heldout],
                                 [row.checked for row in other if row.question_id in heldout])
                target = 0 if policy == "none" else int(len(rows) * budget)
                self.assertEqual(sum(row.checked for row in rows), target)

    def test_payoff_accounting_and_exact_uniform_expectation(self):
        decisions, all_checked, _ = _crossfit(self.cases)
        grades = {key: case.grade for key, case in self.cases.items()}
        result = _summarize(decisions, all_checked, grades, self.cases)["0.5"]
        for row in result["policies"].values():
            self.assertAlmostEqual(row["gross_decision_payoff"] - row["net_decision_payoff"],
                                   COST * row["checks"] / row["exposures"])
        none = result["policies"]["none"]
        all_ = _metrics(all_checked, grades)
        for name, value in result["uniform_allocation_expectation"].items():
            self.assertAlmostEqual(value, (none[name] + all_[name]) / len(RELIANCE))

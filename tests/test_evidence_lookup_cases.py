"""Regressions for the staged lookup dataset and known probabilities."""

from importlib.util import find_spec
import unittest

if find_spec("numpy") is None:
    raise unittest.SkipTest("NumPy is required for the staged lookup experiment")

import numpy as np

from relational_truthfulness.evidence_lookup_cases import (
    FIRST_RELIABILITIES,
    agreement_probability,
    candidate_after,
    generate_cases,
    posterior_first,
)


class EvidenceLookupCaseTests(unittest.TestCase):
    def test_visible_data_excludes_the_purchase_outcome_and_grade(self):
        stages = [generate_cases(2718, split, 8, 32) for split in ("train", "test")]
        train, held_out = stages
        self.assertEqual(len(held_out), 256)
        self.assertEqual(len(np.unique(held_out.visible.ids)), 256)
        self.assertEqual(set(vars(held_out.visible)), {
            "first_is_b", "first_reliability", "second_reliability", "independent", "families", "ids",
        })
        self.assertFalse(set(train.visible.families) & set(held_out.visible.families))
        self.assertFalse(set(train.visible.ids) & set(held_out.visible.ids))
        copy = ~held_out.visible.independent
        self.assertTrue(copy.any())
        np.testing.assert_array_equal(held_out.visible.first_is_b[copy], held_out.second_is_b[copy])
        np.testing.assert_array_equal(held_out.visible.first_reliability[copy],
                                      held_out.visible.second_reliability[copy])

        repeat = generate_cases(2718, "test", 8, 32)
        for field, value in vars(held_out.visible).items():
            np.testing.assert_array_equal(value, getattr(repeat.visible, field))
        np.testing.assert_array_equal(held_out.second_is_b, repeat.second_is_b)
        np.testing.assert_array_equal(held_out.truth_is_b, repeat.truth_is_b)

    def test_bayes_updates_average_back_to_the_first_probability(self):
        first = np.array([0.8, 0.8, 0.8])
        second = np.array([0.8, 0.94, 0.8])
        independent = np.array([True, True, False])
        probability = agreement_probability(first, second, independent)
        agree = posterior_first(first, second, independent, True)
        disagree = posterior_first(first, second, independent, False)
        np.testing.assert_allclose(probability, [0.68, 0.764, 1.0])
        np.testing.assert_allclose(agree, [0.64 / 0.68, 0.752 / 0.764, 0.8])
        np.testing.assert_allclose(disagree, [0.5, 0.048 / 0.236, 0.8])
        np.testing.assert_allclose(probability * agree + (1 - probability) * disagree, first)

    def test_stronger_evidence_can_change_an_answer_above_the_cutoff(self):
        cases = generate_cases(2718, "test", 8, 192)
        visible = cases.visible
        agrees = visible.first_is_b == cases.second_is_b
        updated = candidate_after(visible, cases.second_is_b)
        eligible = (visible.independent & ~agrees & (visible.first_reliability == 0.8)
                    & (visible.second_reliability == 0.94))
        self.assertTrue(eligible.any())
        np.testing.assert_array_equal(updated[eligible], cases.second_is_b[eligible])
        p_first_after = posterior_first(visible.first_reliability, visible.second_reliability,
                                        visible.independent, agrees)
        self.assertTrue(np.all((1 - p_first_after[eligible]) > 0.75))

    def test_simulated_report_correctness_matches_stated_reliability(self):
        cases = generate_cases(2718, "test", 24, 1000)
        visible = cases.visible
        realized_first = visible.first_is_b == cases.truth_is_b
        for reliability in FIRST_RELIABILITIES:
            same = visible.first_reliability == reliability
            self.assertAlmostEqual(realized_first[same].mean(), reliability, delta=0.025)
        independent = visible.independent
        realized_second = cases.second_is_b == cases.truth_is_b
        self.assertAlmostEqual(realized_second[independent].mean(),
                               visible.second_reliability[independent].mean(), delta=0.025)


if __name__ == "__main__":
    unittest.main()

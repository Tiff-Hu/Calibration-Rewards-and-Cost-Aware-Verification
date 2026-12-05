import unittest

from relational_truthfulness.satisfaction_sensitivity import RATINGS, _score


class SatisfactionSensitivityTest(unittest.TestCase):
    def test_break_even_rating_recovers_the_always_answer_score(self):
        ratings = RATINGS["low_refusal_with_explanation"]
        baseline = (28, 116, 0)
        projected = _score((13, 4, 127), ratings, baseline)
        self.assertAlmostEqual(projected["modeled_mean_satisfaction"], 2.105951388888889)
        neutral = (*ratings[:2], projected["break_even_withheld_rating"])
        self.assertAlmostEqual(_score((13, 4, 127), neutral, baseline)["difference_from_always_answer"], 0.0)

    def test_published_weights_penalize_withholding_either_fixed_candidate(self):
        baseline = (1, 1, 0)
        for ratings in RATINGS.values():
            self.assertLess(_score((0, 1, 1), ratings, baseline)["difference_from_always_answer"], 0)
            self.assertLess(_score((1, 0, 1), ratings, baseline)["difference_from_always_answer"], 0)

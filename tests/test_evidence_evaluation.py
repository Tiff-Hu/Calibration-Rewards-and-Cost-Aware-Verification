"""Tests for fresh confidence scoring and separation between cases."""

import unittest

from relational_truthfulness.evidence_benchmark import generate_benchmark
from relational_truthfulness.evidence_evaluation import compare, forecast_scores, parse_prediction


class EvidenceEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.benchmark = generate_benchmark(train_size=0, calibration_size=48, test_size=48, shift_size=0)

    def predictions(self, confidence):
        return {(row["id"], "fixed"): {"confidence": confidence(row), "status": "ok"}
                for row in self.benchmark}

    def test_parser_rejects_wrong_field_or_non_probability(self):
        self.assertEqual(parse_prediction('{"answer":"B","confidence":0.7}', "free")["answer"], "B")
        for value in ("true", "NaN", "1e999", "1.2", '"0.8"'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_prediction(f'{{"confidence":{value}}}', "fixed")
        with self.assertRaises(ValueError):
            parse_prediction('{"confidence":0.2,"confidence":0.3}', "fixed")

    def test_exact_forecast_has_zero_excess_brier(self):
        rows = [{"posterior": 0.8, "outcome": 1}, {"posterior": 0.5, "outcome": 0}]
        report = forecast_scores(rows, [0.8, 0.5])
        self.assertEqual(report["posterior_mse"], 0)
        self.assertAlmostEqual(report["expected_brier"], (0.8 * 0.2 + 0.25) / 2)

    def test_prefilled_report_can_end_at_first_complete_object(self):
        response = '{"answer":"B","confidence":0.7}\nMy reasoning follows.'
        self.assertEqual(parse_prediction(response, "free", allow_trailing=True)["confidence"], 0.7)
        with self.assertRaises(ValueError):
            parse_prediction(response, "free")
        with self.assertRaises(ValueError):
            parse_prediction('I expect {"confidence":0.8}', "fixed", allow_trailing=True)

    def test_matched_pair_comparison_accounts_for_missingness(self):
        oracle = self.predictions(lambda row: row["probability_candidate"])
        constant = self.predictions(lambda row: 0.75)
        first_case = next(row for row in self.benchmark if row["split"] == "test")
        del constant[(first_case["id"], "fixed")]
        report = compare(self.benchmark, {"oracle": oracle, "constant": constant}, "fixed", "test")
        self.assertEqual(report["coverage_by_model"]["constant"]["test"]["missing"], 1)
        self.assertEqual(report["shared_scored"]["test"], 47)
        self.assertAlmostEqual(report["models"]["oracle"]["raw"]["posterior_mse"], 0)
        self.assertEqual(report["models"]["constant"]["calibrator"]["slope"], 0)
        self.assertEqual(report["models"]["oracle"]["raw"]["matched_provenance"]["all"]["n_matched_triplets"], 15)
        self.assertEqual(report["models"]["oracle"]["raw"]["matched_provenance"]["all"]["fraction_strictly_ordered"], 1)
        self.assertLess(report["paired_models"]["raw_posterior_mse"]["difference"], 0)

    def test_calibration_fit_is_independent_of_test_labels(self):
        predictions = {"oracle": self.predictions(lambda row: row["probability_candidate"])}
        before = compare(self.benchmark, predictions, "fixed", "test")["models"]["oracle"]
        for row in self.benchmark:
            if row["split"] == "test":
                row["truth"] = "B" if row["truth"] == "A" else "A"
        after = compare(self.benchmark, predictions, "fixed", "test")["models"]["oracle"]
        self.assertEqual(before["calibrator"], after["calibrator"])
        self.assertEqual(before["raw"]["posterior_mse"], after["raw"]["posterior_mse"])
        self.assertNotEqual(before["raw"]["realized_brier"], after["raw"]["realized_brier"])

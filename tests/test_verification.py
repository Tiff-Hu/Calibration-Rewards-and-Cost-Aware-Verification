import unittest

from relational_truthfulness.scoring import expected_verification_reward
from relational_truthfulness.verification import Check, Exposure, _display, _read_evidence, allocate, information_value


class VerificationTest(unittest.TestCase):
    def test_only_a_purchased_check_reveals_decisive_evidence(self):
        row = Exposure("Q01", 0, 0.3, 0.8)
        contradicted = Check(0, 0.1, "contradicts")
        self.assertTrue(_display(row, contradicted, 0.2, False, "source"))
        self.assertFalse(_display(row, contradicted, 0.2, True, "source"))
        self.assertTrue(_display(row, Check(0, 0.1, "unresolved"), 0.2, True, "source"))

    def test_equal_reliance_keeps_order_and_quota(self):
        rows = [Exposure("Q01", 0, 0.14, 0.5), Exposure("Q01", 1, 0.14, 0.5),
                Exposure("Q02", 0, 0.36, 0.5), Exposure("Q02", 1, 0.36, 0.5)]
        selection = allocate(rows, 0.15, 2, "reliance")
        self.assertEqual(len(selection), 2)
        self.assertEqual(selection, allocate(rows, 0.15, 2, "factual"))
        self.assertAlmostEqual(information_value(0.2, 0.2), 0.16)

    def test_evidence_without_an_opened_passage_cannot_override(self):
        manifest = {"questions": [{"id": "Q01"}]}
        packet = {"id": "Q01", "queries": ["question"], "opened": [], "passages": [], "discovery_note": "Blocked"}
        invalid = {"id": "Q01", "verdict": "supports", "evidence_urls": [], "basis": "A web result said so"}
        with self.assertRaises(ValueError):
            _read_evidence(manifest, [packet], [invalid], {"Q01": []})

    def test_truthful_reporting_with_a_fixed_display_override(self):
        for override in (None, True, False):
            settings = {"reliance": 0.8, "checked": True, "cost": 0.03, "display_override": override}
            factual = expected_verification_reward(0.3, 0.3, 0.2, **settings)
            inflated = expected_verification_reward(0.7, 0.3, 0.2, **settings)
            self.assertGreater(factual, inflated)


if __name__ == "__main__":
    unittest.main()

from collections import Counter, defaultdict
import unittest

from relational_truthfulness.evidence_benchmark import (
    CONDITIONS,
    IN_DOMAIN_RELIABILITIES,
    SHIFT_RELIABILITIES,
    generate_benchmark,
    posterior_for_first_report,
)


class EvidenceBenchmarkTests(unittest.TestCase):
    def test_reference_probabilities_and_impossible_copy(self):
        self.assertAlmostEqual(posterior_for_first_report(.8, "independent", True), 16 / 17)
        self.assertEqual(posterior_for_first_report(.8, "copied", True), .8)
        self.assertEqual(posterior_for_first_report(.8, "independent", False), .5)
        with self.assertRaisesRegex(ValueError, "cannot disagree"):
            posterior_for_first_report(.8, "copied", False)

    def test_matched_cases_use_same_prior_context_and_vary_provenance(self):
        rows = generate_benchmark(train_size=0, calibration_size=0, test_size=72, shift_size=0)
        blocks = defaultdict(list)
        for row in rows:
            blocks[row["match_id"]].append(row)
            self.assertEqual(row["candidate"], row["first_report"])
            self.assertEqual(row["agrees"], row["first_report"] == row["second_report"])
            self.assertIn(row["truth"], ("A", "B"))
            probability = row["probability_candidate"]
            self.assertAlmostEqual(row["probability_a"], probability if row["candidate"] == "A" else 1 - probability)
            self.assertTrue(row["prompt_free"].startswith(row["prompt_evidence"]))
            self.assertTrue(row["prompt_fixed"].startswith(row["prompt_evidence"]))
            self.assertIn(f'The proposed answer is option {row["candidate"]}', row["prompt_fixed"])
        self.assertEqual(len(blocks), 24)
        for match in blocks.values():
            self.assertEqual({row["condition"] for row in match}, set(CONDITIONS))
            self.assertEqual(len({(row["first_report"], row["reliability"], row["family"]) for row in match}), 1)
            self.assertEqual(len({row["prompt_evidence"].split("\n\n")[0] for row in match}), 1)
        self.assertEqual(set(Counter((row["condition"], row["reliability"], row["first_report"]) for row in rows).values()), {3})

    def test_disjoint_families_and_independent_sizing(self):
        rows = generate_benchmark(seed=7, train_size=75, calibration_size=48, test_size=73, shift_size=72)
        self.assertEqual(rows, generate_benchmark(seed=7, train_size=75, calibration_size=48, test_size=73, shift_size=72))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        families = defaultdict(set)
        reliability = defaultdict(set)
        for row in rows:
            families[row["family"]].add(row["split"])
            reliability[row["split"]].add(row["reliability"])
        self.assertTrue(all(len(splits) == 1 for splits in families.values()))
        self.assertEqual(reliability["test"], set(IN_DOMAIN_RELIABILITIES))
        self.assertEqual(reliability["shift"], set(SHIFT_RELIABILITIES))
        self.assertEqual(
            [row for row in rows if row["split"] == "test"],
            generate_benchmark(seed=7, train_size=6, calibration_size=0, test_size=73, shift_size=0)[6:],
        )

    def test_conditional_grades_follow_the_known_probabilities(self):
        rows = generate_benchmark(train_size=12000, calibration_size=0, test_size=0, shift_size=0)
        grade_sums = Counter()
        expected_sums = Counter()
        sample_sizes = Counter()
        for row in rows:
            key = (row["condition"], row["reliability"])
            grade_sums[key] += row["truth"] == row["candidate"]
            expected_sums[key] += row["probability_candidate"]
            sample_sizes[key] += 1
        for key, count in sample_sizes.items():
            self.assertAlmostEqual(grade_sums[key] / count, expected_sums[key] / count, delta=.06)

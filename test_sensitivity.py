"""Fast checks for the policy replay. Run sensitivity.py --check for all 20 refits."""
import json
import unittest

import numpy as np

import sensitivity
import train


class SensitivityTests(unittest.TestCase):
    def test_ties_follow_shuffled_order_and_zero_probabilities_are_safe(self):
        rows = [
            {"id": 40, "p": [0.51, 0.49, 0], "y": 1},
            {"id": 30, "p": [0.45, 0.30, 0.25], "y": 0},
            {"id": 20, "p": [0.60, 0.20, 0.20], "y": 0},
            {"id": 10, "p": [0.51, 0.49, 0], "y": 0},
        ]
        with np.errstate(all="raise"):
            self.assertEqual(sensitivity.replay(rows), {
                "errors": 1, "confidence": [0, 0, 1, 1, 1],
                "margin": [0, 1, 1, 1, 1], "entropy": [0, 0, 0, 1, 1],
            })

    def test_default_split_stays_out_of_the_additional_splits(self):
        cases = json.loads((train.ROOT / "docs" / "cases.json").read_text(encoding="utf-8"))
        x, _ = train.load()
        np.testing.assert_array_equal(train.split(x)[2] + 1, [c["id"] for c in cases])
        original = sensitivity.replay(cases)
        self.assertEqual(original["errors"], 92)
        self.assertEqual([original[k][78] for k in ("confidence", "margin", "entropy")],
                         [37, 40, 37])
        partitions = {tuple(sorted(train.split(x, s)[2])) for s in range(198, 219)}
        self.assertEqual(len(partitions), 21)

    def test_report_accounts_for_all_errors_at_each_budget(self):
        report = json.loads(sensitivity.REPORT.read_text(encoding="utf-8"))
        self.assertEqual(report["training_seed"], 198)
        self.assertEqual(report["test"], 388)
        self.assertEqual([row["seed"] for row in report["splits"]], list(range(199, 219)))
        for row in report["splits"]:
            for policy in ("confidence", "margin", "entropy"):
                prefix = row[policy]
                self.assertEqual(len(prefix), 389)
                self.assertEqual((prefix[0], prefix[-1]), (0, row["errors"]))
                self.assertTrue(all(type(n) is int for n in prefix))
                self.assertTrue(all(b - a in (0, 1) for a, b in zip(prefix, prefix[1:])))
        gaps = [r["margin"][78] - r["confidence"][78] for r in report["splits"]]
        self.assertEqual((sum(g > 0 for g in gaps), gaps.count(0), sum(g < 0 for g in gaps)),
                         (8, 3, 9))
        self.assertEqual((min(gaps), max(gaps), sum(gaps)), (-4, 5, 2))


if __name__ == "__main__":
    unittest.main()

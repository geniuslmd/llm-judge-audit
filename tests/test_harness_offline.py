# -*- coding: utf-8 -*-
"""Known-value tests for offline harness aggregation primitives."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze_harness_offline import (agg_swap, agg_majority, agg_bt,
                                     confidence, metrics)


class TestAggregators(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(agg_swap(["good", "good"]), "good")
        self.assertEqual(agg_swap(["flawed", "flawed"]), "flawed")
        self.assertEqual(agg_swap(["good", "flawed"]), "tie")
        self.assertEqual(agg_swap(["good", "tie"]), "tie")
        self.assertEqual(agg_swap(["tie", "tie"]), "tie")

    def test_majority(self):
        self.assertEqual(agg_majority(["good", "good", "flawed"]), "good")
        self.assertEqual(agg_majority(["good", "flawed", "tie"]), "tie")
        self.assertEqual(agg_majority(["tie", "tie", "good"]), "tie")
        self.assertEqual(
            agg_majority(["good", "good", "flawed", "flawed", "tie",
                          "tie"]), "tie")
        self.assertEqual(
            agg_majority(["good"] * 3 + ["flawed"] * 2 + ["tie"]), "good")

    def test_bt(self):
        decision, prob = agg_bt(["good"] * 4 + ["flawed"] + ["tie"])
        self.assertEqual(decision, "good")
        self.assertGreater(prob, 0.5)
        decision, prob = agg_bt(["good", "flawed"])
        self.assertEqual(decision, "tie")
        self.assertAlmostEqual(prob, 0.5)
        decision, prob = agg_bt([None, None])
        self.assertEqual(decision, "tie")
        self.assertEqual(prob, 0.5)

    def test_confidence(self):
        self.assertEqual(confidence(["good"] * 6), 1.0)
        self.assertAlmostEqual(
            confidence(["good"] * 3 + ["tie"] * 3), 0.5)
        self.assertEqual(confidence([]), 0.0)

    def test_metrics(self):
        m = metrics(["good", "good", "flawed", "tie"])
        self.assertEqual(m["n"], 4)
        self.assertAlmostEqual(m["agreement"], 0.5)
        self.assertAlmostEqual(m["decisive_acc"], 2 / 3)
        self.assertAlmostEqual(m["tie_rate"], 0.25)


if __name__ == "__main__":
    unittest.main()

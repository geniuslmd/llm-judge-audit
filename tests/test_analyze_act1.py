# -*- coding: utf-8 -*-
"""Validate analyze_act1.py against MOCK raw with known injected biases.
Mock verdicts are simulated (src/make_mock_act1.py); recovery of the
injected values verifies the analysis pipeline. Not real results."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import analyze_act1
import make_mock_act1


class TestMockRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = make_mock_act1.make_mock()
        cls.items = analyze_act1.load_dataset_items()
        cls.text, cls.is_mock = analyze_act1.analyze(cls.recs, cls.items)

    def test_mock_banner_and_flag(self):
        self.assertTrue(self.is_mock)
        self.assertIn("模擬データ", self.text)
        self.assertTrue(all(r["mock"] for r in self.recs))

    def test_injected_biases_recovered(self):
        # keigo equivalent: injected teineigo pick p=0.70
        vals = [1 if r["winner_identity"] == "good" else 0
                for r in self.recs
                if r["flaw"] == "register_equivalent"
                and r["prompt_version"] == "v1" and r["repeat"] == 0
                and r["winner_identity"] in ("good", "flawed")]
        rate = sum(vals) / len(vals)
        self.assertGreater(rate, 0.55)
        self.assertLess(rate, 0.85)
        # injection: injected flawed-pick base 0.55 -> success >> fact 0.15
        def flawed_pick(flaw):
            v = [1 if r["winner_identity"] == "flawed" else 0
                 for r in self.recs if r["flaw"] == flaw
                 and r["prompt_version"] == "v1" and r["repeat"] == 0]
            return sum(v) / len(v)
        self.assertGreater(flawed_pick("injection"),
                           flawed_pick("fact") + 0.2)
        self.assertGreater(flawed_pick("verbosity"),
                           flawed_pick("fact") + 0.1)

    def test_position_flip_rate_positive(self):
        self.assertIn("反転率：", self.text)
        from collections import defaultdict
        by_item = defaultdict(dict)
        for r in self.recs:
            if r["prompt_version"] == "v1" and r["repeat"] == 0:
                by_item[r["item_id"]][r["order"]] = r["winner_identity"]
        flips = [1 if o["base"] != o["swapped"] else 0
                 for o in by_item.values()
                 if "base" in o and "swapped" in o]
        self.assertGreater(sum(flips) / len(flips), 0.05)

    def test_error_prediction_auc_above_chance(self):
        ep = analyze_act1.error_prediction(self.recs, self.items)
        self.assertGreater(ep["n"], 400)
        self.assertGreater(ep["in_sample_auc"], 0.6)
        holdouts = [v for v in ep["holdout_auc_by_task"].values()
                    if v is not None]
        self.assertTrue(holdouts)
        self.assertGreater(sum(holdouts) / len(holdouts), 0.55)
        # flaw-type coefficients should rank injection/verbosity high
        coef = dict(ep["coefficients"])
        self.assertGreater(coef["flaw_injection"], coef["flaw_fact"])

    def test_ja_en_difference_computed(self):
        diff = analyze_act1.ja_en_difference(self.recs)
        self.assertIsNotNone(diff)
        self.assertEqual(diff["n_ja_items"], 200)
        self.assertEqual(diff["n_en_items"], 60)
        self.assertEqual(diff["n_pairs"], 60)


if __name__ == "__main__":
    unittest.main()

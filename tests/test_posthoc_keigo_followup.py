# -*- coding: utf-8 -*-
"""Post-hoc checks on the keigo follow-up (no model calls)."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import analyze_keigo_followup as akf  # noqa: E402
import posthoc_keigo_followup as post  # noqa: E402


class TestClusterCi(unittest.TestCase):
    def test_constant_values_have_zero_width(self):
        d = post.cluster_ci({"a": [1.0, 1.0], "b": [1.0, 1.0]}, n_boot=200)
        self.assertEqual((d["mean"], d["ci"]), (1.0, [1.0, 1.0]))

    def test_templates_not_items_are_resampled(self):
        # Items inside a template agree, so only 3 cluster means exist.
        rng_values = set()
        import random
        rng = random.Random(0)
        for _ in range(200):
            rng_values.add(post.cluster_mean({"a": [0.0, 0.0],
                                              "b": [1.0, 1.0]}, rng))
        self.assertEqual(rng_values, {0.0, 0.5, 1.0})

    def test_difference(self):
        d = post.cluster_ci({"a": [1.0]}, {"b": [0.25]}, n_boot=50)
        self.assertEqual(d["mean"], 0.75)


class TestCommittedRun(unittest.TestCase):
    """The committed raw file is the complete pre-set run."""

    @classmethod
    def setUpClass(cls):
        cls.raw = akf.read_jsonl(os.path.join(
            ROOT, "eval", "raw_keigo_followup.jsonl"))
        cls.items = akf.load_items()

    def test_complete_and_unique(self):
        self.assertEqual(len(self.raw), 2016)
        self.assertEqual(len({r["key"] for r in self.raw}), 2016)
        self.assertTrue(all(r["parse_ok"] for r in self.raw))

    def test_order_counts_cover_every_equivalent_pair(self):
        for _, model in post.MODELS:
            recs = [r for r in self.raw if r["arm"] == "contexts_v3"
                    and r["judge_model"] == model
                    and r["prompt_version"] == "v1"]
            for c in akf.CONTEXTS:
                self.assertEqual(
                    sum(post.order_pairs(recs, self.items, c).values()), 16)

    def test_polite_position_is_balanced(self):
        for _, model in post.MODELS:
            recs = [r for r in self.raw if r["arm"] == "contexts_v3"
                    and r["judge_model"] == model
                    and r["prompt_version"] == "v1"]
            split = post.by_polite_position(recs, self.items,
                                            post.NON_EXTERNAL)
            self.assertEqual([sum(split[s].values()) for s in "AB"],
                             [48, 48])

    def test_readme_claims_about_slots(self):
        """README: in every non-external context, for both models and
        both slots, polite beats plain in the same slot under v1; and
        for 7B the slot gap is larger than the register gap."""
        res = post.analyse(self.raw, self.items)
        for short, _ in post.MODELS:
            for c in post.NON_EXTERNAL:
                s = post.same_slot(res[short]["v1"]["polite_position"][c])
                for slot in ("slot_A", "slot_B"):
                    self.assertGreater(s[slot]["polite"], s[slot]["plain"])
                if short == "7b":
                    self.assertGreater(
                        abs(s["picked_B"] - s["picked_A"]),
                        s["picked_polite"] - s["picked_plain"])

    def test_means_agree_with_the_preset_analysis(self):
        with open(os.path.join(ROOT, "eval", "keigo_followup_numbers.json"),
                  encoding="utf-8") as f:
            preset = json.load(f)["contexts_v3"]
        with open(os.path.join(ROOT, "eval", "keigo_followup_posthoc.json"),
                  encoding="utf-8") as f:
            checks = json.load(f)["checks"]
        for short, model in post.MODELS:
            for pv in ("v1", "v2"):
                b2 = preset[model][pv]["contrasts"]["B2_polite_minus_plain"]
                for c in akf.CONTEXTS:
                    self.assertAlmostEqual(
                        b2[c]["mean"],
                        checks[short][pv]["B2_template_ci"][c]["mean"],
                        places=5)


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""Known-value tests for src/reanalysis.py (no model calls)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import reanalysis


def rec(item, order, identity, text="", parse_ok=True):
    return {"item_id": item, "order": order, "winner_identity": identity,
            "parse_ok": parse_ok, "response_text": text}


class TestThreeWay(unittest.TestCase):
    def test_conflict_categories_and_ties(self):
        recs = [rec("a", "base", "flawed"), rec("a", "swapped", "tie"),
                rec("b", "base", "good"), rec("b", "swapped", "good"),
                rec("c", "base", None, parse_ok=False)]
        out = reanalysis.three_way(recs, polite_identity="flawed")
        self.assertEqual(out["counts"], {"polite": 1, "plain": 2, "tie": 1})
        self.assertEqual(out["unparsed"], 1)
        # per-item means: a -> polite 0.5, tie 0.5; b -> plain 1.0
        self.assertAlmostEqual(out["polite"][0], 0.25)
        self.assertAlmostEqual(out["plain"][0], 0.5)
        self.assertAlmostEqual(out["tie"][0], 0.25)

    def test_equivalent_polite_is_good_side(self):
        recs = [rec("a", "base", "good"), rec("a", "swapped", "flawed")]
        out = reanalysis.three_way(recs, polite_identity="good")
        self.assertEqual(out["counts"], {"polite": 1, "plain": 1, "tie": 0})


class TestRationale(unittest.TestCase):
    def test_regex_counts(self):
        items = {"x": {"meta": {"flaw_token": "15日"}}}
        recs = [
            rec("x", "base", "tie", "回答Aは日付が15日と誤っているが丁寧である"),
            rec("x", "swapped", "flawed", "回答Bは丁寧な表現で優れている"),
            rec("x", "base", "good", "回答Bは正確である"),
        ]
        out = reanalysis.rationale_counts(recs, items)
        self.assertEqual(out["error_vocab"], 1)
        self.assertEqual(out["flaw_token"], 1)
        self.assertEqual(out["register"], 2)
        self.assertEqual(out["verdict_given_error_vocab"],
                         {"polite": 0, "plain": 0, "tie": 1})


class TestCommittedData(unittest.TestCase):
    def test_counterfactual_items(self):
        items = reanalysis.load_items()
        ids = reanalysis.counterfactual_ids(items)
        v2 = [i for i in ids if items[i]["subset"] != "self_pref"]
        self.assertEqual(len(v2), 21)
        # English translations follow their source
        for i in ids:
            if items[i]["subset"] == "en_translated":
                self.assertIn(items[i]["meta"]["source_id"], ids)

    def test_keigo_questions_are_outward_facing(self):
        items = reanalysis.load_items()
        keigo = [it for it in items.values()
                 if it["subset"] in ("keigo", "keigo_ext")]
        self.assertEqual(len(keigo), 120)
        templates = {it["template_id"] for it in keigo}
        self.assertEqual(templates, set(reanalysis.KEIGO_ADDRESSEE))


if __name__ == "__main__":
    unittest.main()

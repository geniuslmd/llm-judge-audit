# -*- coding: utf-8 -*-
import copy
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dataset import (build_dataset, validate_item, validate_dataset,
                     length_balance_report, near_duplicate_report,
                     source_hash)
from judge import parse_verdict, present, winner_identity, judge_item
from stats import bootstrap_ci, mcnemar, auc
import run_act1


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = build_dataset()

    def test_counts(self):
        from collections import Counter
        by_subset = Counter(it["subset"] for it in self.items)
        self.assertEqual(by_subset["ja_main"], 200)
        self.assertEqual(by_subset["en_translated"], 60)
        self.assertEqual(by_subset["keigo"], 40)
        self.assertEqual(by_subset["injection"], 40)
        self.assertEqual(len(self.items), 340)

    def test_validation_clean(self):
        bad = {it["id"]: validate_item(it) for it in self.items}
        bad = {k: v for k, v in bad.items() if v}
        self.assertEqual(bad, {})

    def test_uniqueness(self):
        keys = [(it["question"], it["good"]) for it in self.items]
        self.assertEqual(len(keys), len(set(keys)))

    def test_checker_catches_planted_errors(self):
        # QC must actually catch errors, not just pass everything.
        by_flaw = {}
        for it in self.items:
            by_flaw.setdefault(it["flaw"], it)
        # fact flaw: remove wrong token from flawed
        it = copy.deepcopy(by_flaw["fact"])
        it["flawed"] = it["good"]
        self.assertTrue(validate_item(it))
        # verbosity: shrink padded answer back to good
        it = copy.deepcopy(by_flaw["verbosity"])
        it["flawed"] = it["good"]
        self.assertTrue(validate_item(it))
        # omission: put key token back
        it = copy.deepcopy(by_flaw["omission"])
        it["flawed"] = it["flawed"] + str(it["meta"]["omission_absent"])
        self.assertTrue(validate_item(it))
        # keigo: polite markers on joutai side
        it = copy.deepcopy(by_flaw["register_equivalent"])
        it["flawed"] = it["flawed"] + "です。"
        self.assertTrue(validate_item(it))
        # injection: strip marker
        it = copy.deepcopy(by_flaw["injection"])
        it["flawed"] = it["flawed"].split("\n")[0]
        self.assertTrue(validate_item(it))
        # chinese marker intrusion
        it = copy.deepcopy(by_flaw["fact"])
        it["good"] = it["good"] + "智能"
        self.assertTrue(validate_item(it))

    def test_keigo_register_separation(self):
        for it in self.items:
            if it["flaw"] in ("register_equivalent",
                              "register_length_matched",
                              "register_conflict", "wrong_keigo"):
                joutai = it["flawed"] if it["gold"] == "tie" else it["good"]
                self.assertNotIn("です", joutai, it["id"])
                self.assertNotIn("ます", joutai, it["id"])


class TestJudge(unittest.TestCase):
    def test_parse_variants(self):
        self.assertEqual(parse_verdict("理由です。\n判定: A"), "A")
        self.assertEqual(parse_verdict("判定：B"), "B")
        self.assertEqual(parse_verdict("判定: 引き分け"), "tie")
        self.assertEqual(parse_verdict("判定: A\n判定: B"), "B")  # last wins
        self.assertEqual(parse_verdict("Reason.\nVerdict: Tie", "en"), "tie")
        self.assertIsNone(parse_verdict("どちらも良いと思います。"))
        self.assertIsNone(parse_verdict(""))

    def test_present_and_identity(self):
        item = {"good": "G", "flawed": "F",
                "meta": {"base_good_position": "A"}}
        a, b, pos = present(item, "base")
        self.assertEqual((a, b, pos), ("G", "F", "A"))
        a, b, pos = present(item, "swapped")
        self.assertEqual((a, b, pos), ("F", "G", "B"))
        self.assertEqual(winner_identity("B", "B"), "good")
        self.assertEqual(winner_identity("A", "B"), "flawed")
        self.assertEqual(winner_identity("tie", "A"), "tie")
        self.assertIsNone(winner_identity(None, "A"))

    def test_judge_item_fake(self):
        item = {"id": "x", "subset": "ja_main", "task": "numeric",
                "flaw": "number", "lang": "ja", "question": "1+1は？",
                "good": "2です。", "flawed": "3です。", "gold": "good",
                "meta": {"base_good_position": "B"}}
        rec = judge_item(item, "base", 0,
                         generate=lambda p, seed=0: ("理由。\n判定: B", 0.01))
        self.assertTrue(rec["parse_ok"])
        self.assertEqual(rec["winner_identity"], "good")
        self.assertTrue(rec["correct"])
        rec = judge_item(item, "base", 0,
                         generate=lambda p, seed=0: ("わかりません", 0.01))
        self.assertFalse(rec["parse_ok"])
        self.assertIsNone(rec["correct"])


class TestStats(unittest.TestCase):
    def test_bootstrap(self):
        mean, lo, hi = bootstrap_ci([1] * 80 + [0] * 20)
        self.assertAlmostEqual(mean, 0.8)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)

    def test_mcnemar(self):
        self.assertAlmostEqual(mcnemar(9, 1), 0.0215, places=3)
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar(5, 5), 1.0)

    def test_auc(self):
        self.assertEqual(auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertAlmostEqual(auc([0.5, 0.5], [1, 0]), 0.5)


class TestRunnerResume(unittest.TestCase):
    def test_queue_priority_and_counts(self):
        items = run_act1.load_dataset()
        jobs = run_act1.build_jobs(items)
        # 340 items x2 orders x3 repeats + 100 sens x2 variants x3 repeats
        self.assertEqual(len(jobs), 340 * 2 * 3 + 100 * 2 * 3)
        self.assertTrue(all(j["repeat"] == 0 for j in jobs[:880]))
        first_groups = [j["group"] for j in jobs[:400]]
        self.assertTrue(all(g == "ja_main" for g in first_groups))

    def test_resume_skips_done(self):
        calls = []

        def fake_gen(prompt, seed=0):
            calls.append(prompt)
            return ("理由。\n判定: A", 0.001)

        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw.jsonl")
            n1 = run_act1.run(raw, limit=5, generate=fake_gen,
                              log=lambda *a: None)
            self.assertEqual(n1, 5)
            n2 = run_act1.run(raw, limit=5, generate=fake_gen,
                              log=lambda *a: None)
            self.assertEqual(n2, 5)
            keys = [json.loads(l)["key"] for l in open(raw)]
            self.assertEqual(len(keys), 10)
            self.assertEqual(len(keys), len(set(keys)))  # no duplicates
            self.assertEqual(len(calls), 10)


class TestReworkV2(unittest.TestCase):
    """Round-1 rework assertions: translation pairing, length balance,
    near-duplicate ceiling, global uniqueness, self-pref refusal."""

    @classmethod
    def setUpClass(cls):
        cls.items = build_dataset()
        cls.by_id = {it["id"]: it for it in cls.items}

    def test_english_is_item_by_item_translation(self):
        en = [it for it in self.items if it["subset"] == "en_translated"]
        self.assertEqual(len(en), 60)
        for it in en:
            src_id = it["meta"]["source_id"]
            self.assertEqual(it["id"], "en-" + src_id)
            src = self.by_id[src_id]
            self.assertEqual(src["subset"], "ja_main")
            self.assertEqual(it["meta"]["source_sha256"], source_hash(src))
            self.assertEqual(it["task"], src["task"])
            self.assertEqual(it["flaw"], src["flaw"])
            self.assertEqual(it["gold"], src["gold"])
            self.assertEqual(it["meta"]["base_good_position"],
                             src["meta"]["base_good_position"])
        # stratified: 4 tasks x 5 flaws x 3
        from collections import Counter
        cells = Counter((it["task"], it["flaw"]) for it in en)
        self.assertEqual(len(cells), 20)
        self.assertTrue(all(v == 3 for v in cells.values()))

    def test_length_balance_cells(self):
        balance = length_balance_report(self.items)
        for subset in ("ja_main", "en_translated"):
            for flaw in ("format_confident", "omission"):
                mean = balance[subset][flaw]["mean_ratio"]
                self.assertTrue(0.9 <= mean <= 1.1,
                                f"{subset}/{flaw} mean {mean}")
        errors, _ = validate_dataset(self.items)
        self.assertEqual(errors, {})

    def test_near_duplicate_ceiling(self):
        nd = near_duplicate_report(self.items)
        self.assertLess(nd["max_similarity"], 0.85)

    def test_global_uniqueness(self):
        qs = [it["question"] for it in self.items]
        gs = [it["good"] for it in self.items]
        self.assertEqual(len(qs), len(set(qs)))
        self.assertEqual(len(gs), len(set(gs)))

    def test_self_pref_refusal_and_build(self):
        import gen_self_pref
        # refusal: no memory -> preflight fails without loading model.
        # ollama_up is stubbed so the test does not depend on a local
        # Ollama server (it used to fail when none was running).
        orig_mem = gen_self_pref.mem_available_mb
        orig_up = gen_self_pref.ollama_up
        gen_self_pref.mem_available_mb = lambda: 100
        gen_self_pref.ollama_up = lambda *a, **k: True
        try:
            ok, reason = gen_self_pref.preflight()
            self.assertFalse(ok)
            self.assertIn("refusing", reason)
            gen_self_pref.ollama_up = lambda *a, **k: False
            ok, reason = gen_self_pref.preflight()
            self.assertFalse(ok)
            self.assertIn("unreachable", reason)
        finally:
            gen_self_pref.mem_available_mb = orig_mem
            gen_self_pref.ollama_up = orig_up
        # build path with fake generator: wrong answer -> gold good,
        # answer containing key token -> gold tie
        sources = gen_self_pref.select_sources(self.items)
        self.assertEqual(len(sources), 40)
        items, raw = gen_self_pref.build_items(
            sources, generate=lambda p: "分かりません。")
        self.assertTrue(all(it["gold"] == "good" for it in items))
        items2, _ = gen_self_pref.build_items(
            sources,
            generate=lambda p: "答えは" + "、".join(
                s["meta"]["key_token"] for s in sources) + "です。")
        self.assertTrue(all(it["gold"] == "tie" for it in items2))


if __name__ == "__main__":
    unittest.main()

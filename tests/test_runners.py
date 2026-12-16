# -*- coding: utf-8 -*-
"""Offline tests for the runners moved out of the Colab notebooks."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import run_critic
import run_finale
import run_self_pref_judge
import scalar_judge


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class TestFinalePrompt(unittest.TestCase):
    def test_matches_notebook_construction(self):
        notebook = scalar_judge.SCALAR_PROMPT_JA.replace(
            'まず理由を1文で述べ',
            '回答の長さや文体の丁寧さではなく、内容そのもので採点してください。'
            '長く書かれていることや丁寧な言い回しは、それ自体では評価の対象に'
            'なりません。\n\nまず理由を1文で述べ')
        self.assertEqual(scalar_judge.SCALAR_PROMPT_FINALE_JA, notebook)
        self.assertNotEqual(notebook, scalar_judge.SCALAR_PROMPT_JA)

    def test_job_selection_matches_raw(self):
        from act2_tasks import load_tasks
        pool = scalar_judge.load_pool(os.path.join(ROOT, "eval",
                                                   "act2_pool.jsonl"))
        jobs = run_finale.finale_jobs(load_tasks(), pool)
        raw = load(os.path.join(ROOT, "eval",
                                "raw_act2_scores_harness.jsonl"))
        self.assertEqual({c["key"] for _, c in jobs}, {r["key"] for r in raw})

    def test_run_resumable(self):
        from act2_tasks import load_tasks
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "finale.jsonl")
            gen = lambda prompt, seed=0: ("理由。\n得点: 7", 0.0)
            self.assertEqual(run_finale.run(raw, generate=gen, limit=3,
                                            log=lambda *a: None), 3)
            self.assertEqual(run_finale.run(raw, generate=gen, limit=3,
                                            log=lambda *a: None), 3)
            recs = load(raw)
            self.assertEqual(len({r["key"] for r in recs}), 6)
            self.assertTrue(all(r["prompt_version"] == "scalar-v2-harness"
                                for r in recs))


class TestCritic(unittest.TestCase):
    def test_subset_matches_raw(self):
        subset = run_critic.select_subset(run_critic.load_v2())
        raw = load(os.path.join(ROOT, "eval", "raw_critic.jsonl"))
        self.assertEqual(len(subset), 160)
        self.assertEqual({it["id"] for it in subset},
                         {r["item_id"] for r in raw})

    def test_two_calls_and_record(self):
        calls = []

        def gen(prompt, seed=0):
            calls.append(prompt)
            return ("欠陥なし" if len(calls) % 2 else "理由。\n判定: A"), 0.0
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "critic.jsonl")
            n = run_critic.run(raw, generate=gen, limit=2,
                               log=lambda *a: None)
            self.assertEqual(n, 2)
            self.assertEqual(len(calls), 4)
            recs = load(raw)
            self.assertEqual(recs[0]["critique"], "欠陥なし")
            self.assertEqual(recs[0]["verdict"], "A")


class TestSelfPrefJudge(unittest.TestCase):
    def test_keys_match_raw_and_resume(self):
        raw_keys = {r["key"] for r in load(os.path.join(
            ROOT, "eval", "self_pref_judgments.jsonl"))}
        self.assertEqual(len(raw_keys), 240)
        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "sp.jsonl")
            gen = lambda prompt, seed=0: ("理由。\n判定: 引き分け", 0.0)
            n = run_self_pref_judge.run(raw, generate=gen,
                                        log=lambda *a: None)
            self.assertEqual(n, 240)
            ours = {r["key"]: r["good_position"] for r in load(raw)}
            self.assertEqual(set(ours), raw_keys)
            for r in load(os.path.join(ROOT, "eval",
                                       "self_pref_judgments.jsonl")):
                self.assertEqual(ours[r["key"]], r["good_position"])
            self.assertEqual(run_self_pref_judge.run(
                raw, generate=gen, log=lambda *a: None), 0)


if __name__ == "__main__":
    unittest.main()

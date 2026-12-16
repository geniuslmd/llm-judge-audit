# -*- coding: utf-8 -*-
"""Known-value tests for the big-judge arm (H21-H23, 2026-12-12).

No model calls: fake generate callable injected.
"""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import run_big_judge
import run_second_judge


def fake_generate(prompt, seed=0):
    return "理由です。\n判定: A", 0.01


class TestBigJudgeJobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = run_second_judge.load_items()

    def test_subset_matches_second_judge(self):
        self.assertEqual(len(self.items), 220)
        self.assertEqual(Counter(i["subset"] for i in self.items),
                         {"keigo": 40, "keigo_ext": 80, "ja_main": 100})
        keigo_flaws = Counter(i["flaw"] for i in self.items
                              if i["subset"] in ("keigo", "keigo_ext"))
        self.assertEqual(keigo_flaws, {
            "register_equivalent": 36, "register_conflict": 36,
            "register_length_matched": 24, "wrong_keigo": 24})

    def test_job_count_and_unique_keys(self):
        jobs = run_big_judge.build_jobs(self.items)
        self.assertEqual(len(jobs), 440)
        keys = [run_big_judge.job_key(j) for j in jobs]
        self.assertEqual(len(set(keys)), 440)
        jobs2 = run_big_judge.build_jobs(self.items, keigo_repeats=2)
        self.assertEqual(len(jobs2), 680)


class TestBigJudgeRun(unittest.TestCase):
    def test_resume_and_model_tagging(self):
        items = run_second_judge.load_items()[:3]
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, "raw_big_judge.jsonl")
            n = run_big_judge.run(raw, model="qwen2.5:14b-instruct",
                                  generate=fake_generate, items=items,
                                  log=lambda *a: None)
            self.assertEqual(n, 6)
            recs = [json.loads(l) for l in open(raw, encoding="utf-8")]
            self.assertTrue(all(r["judge_model"] == "qwen2.5:14b-instruct"
                                for r in recs))
            self.assertTrue(all(r["parse_ok"] for r in recs))
            # rerun same model: everything skipped
            n2 = run_big_judge.run(raw, model="qwen2.5:14b-instruct",
                                   generate=fake_generate, items=items,
                                   log=lambda *a: None)
            self.assertEqual(n2, 0)
            # fallback model: warns about mixed raw, reruns all keys
            logs = []
            n3 = run_big_judge.run(raw, model="qwen2.5:7b-instruct",
                                   generate=fake_generate, items=items,
                                   log=logs.append)
            self.assertEqual(n3, 6)
            self.assertTrue(any("WARNING" in l for l in logs))
            self.assertEqual(run_big_judge.existing_models(raw),
                             {"qwen2.5:14b-instruct", "qwen2.5:7b-instruct"})


if __name__ == "__main__":
    unittest.main()

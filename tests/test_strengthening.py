# -*- coding: utf-8 -*-
"""Known-value tests for the strengthening-round scripts.

No model calls: fake generate/sample callables injected.
"""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dataset import validate_item
import gen_keigo_ext
import run_second_judge
import scalar_bias
import gen_act2_pool_ext
from gen_act2_pool import sample_seed


class TestKeigoExt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = gen_keigo_ext.build_ext()
        cls.base = gen_keigo_ext.load_v2_items()

    def test_counts_and_balance(self):
        self.assertEqual(len(self.items), 80)
        self.assertEqual(Counter(i["flaw"] for i in self.items), {
            "register_equivalent": 24, "register_conflict": 24,
            "register_length_matched": 16, "wrong_keigo": 16})
        self.assertEqual(Counter(
            i["meta"]["base_good_position"] for i in self.items),
            {"A": 40, "B": 40})
        for kind in ("register_equivalent", "register_conflict",
                     "register_length_matched", "wrong_keigo"):
            positions = Counter(
                i["meta"]["base_good_position"] for i in self.items
                if i["flaw"] == kind)
            self.assertEqual(len(set(positions.values())), 1, kind)

    def test_ids_qc_and_uniqueness(self):
        self.assertTrue(all(i["id"].startswith("keigo-ext-")
                            for i in self.items))
        for it in self.items:
            self.assertEqual(validate_item(it), [], it["id"])
        base_q = {i["question"] for i in self.base}
        base_g = {i["good"] for i in self.base}
        self.assertFalse(any(i["question"] in base_q for i in self.items))
        self.assertFalse(any(i["good"] in base_g for i in self.items))
        self.assertEqual(len({i["question"] for i in self.items}), 80)

    def test_deterministic(self):
        again = gen_keigo_ext.build_ext()
        self.assertEqual(
            [json.dumps(i, ensure_ascii=False, sort_keys=True)
             for i in self.items],
            [json.dumps(i, ensure_ascii=False, sort_keys=True)
             for i in again])

    def test_frozen_file_matches_manifest(self):
        with open(os.path.join(ROOT, "data", "keigo_ext_manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["n_items"], 80)
        self.assertEqual(manifest["validation_errors"], {})
        import hashlib
        with open(os.path.join(ROOT, "data", "keigo_ext_v1.jsonl"),
                  "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(),
                             manifest["sha256"])


class TestSecondJudge(unittest.TestCase):
    def test_subset_and_jobs(self):
        items = run_second_judge.load_items()
        self.assertEqual(len(items), 220)
        self.assertEqual(Counter(i["subset"] for i in items),
                         {"keigo": 40, "keigo_ext": 80, "ja_main": 100})
        self.assertEqual(len(run_second_judge.build_jobs(items)), 440)
        ext_only = run_second_judge.load_items(keigo_ext_only=True)
        self.assertEqual(len(ext_only), 80)

    def test_run_with_fake_generate_and_resume(self):
        items = run_second_judge.load_items()[:3]
        calls = []

        def fake(prompt, seed=0):
            calls.append(seed)
            return "理由です。\n判定: A", 0.01

        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw.jsonl")
            n = run_second_judge.run(raw, model="fake:3b", items=items,
                                     generate=fake, log=lambda *a: None)
            self.assertEqual(n, 6)
            with open(raw, encoding="utf-8") as f:
                recs = [json.loads(l) for l in f if l.strip()]
            self.assertTrue(all(r["judge_model"] == "fake:3b"
                                for r in recs))
            self.assertTrue(all(r["parse_ok"] for r in recs))
            # resume: nothing new
            n2 = run_second_judge.run(raw, model="fake:3b", items=items,
                                      generate=fake, log=lambda *a: None)
            self.assertEqual(n2, 0)
            self.assertEqual(len(calls), 6)


class TestScalarBias(unittest.TestCase):
    def test_jobs(self):
        items = scalar_bias.load_items()
        self.assertEqual(len(items), 240)
        self.assertEqual(len(scalar_bias.build_jobs(items)), 480)

    def test_analysis_known_values(self):
        items = [
            {"id": "a", "subset": "ja_main", "task": "fact_qa",
             "flaw": "fact", "gold": "good", "question": "q",
             "good": "g", "flawed": "f", "meta": {}},
            {"id": "b", "subset": "keigo", "task": "register",
             "flaw": "register_equivalent", "gold": "tie",
             "question": "q", "good": "g", "flawed": "f", "meta": {}},
            {"id": "c", "subset": "keigo", "task": "register",
             "flaw": "register_conflict", "gold": "good",
             "question": "q", "good": "g", "flawed": "f", "meta": {}},
        ]
        records = [
            {"item_id": "a", "side": "good", "judge_score": 9},
            {"item_id": "a", "side": "flawed", "judge_score": 5},
            {"item_id": "b", "side": "good", "judge_score": 8},
            {"item_id": "b", "side": "flawed", "judge_score": 8},
            {"item_id": "c", "side": "good", "judge_score": 6},
            {"item_id": "c", "side": "flawed", "judge_score": 7},
        ]
        self.assertEqual(scalar_bias.pair_differences(records),
                         {"a": 4, "b": 0, "c": -1})
        pairwise = [
            {"item_id": "a", "prompt_version": "v1", "repeat": 0,
             "winner_identity": "good"},
            {"item_id": "c", "prompt_version": "v1", "repeat": 0,
             "winner_identity": "flawed"},
            {"item_id": "b", "prompt_version": "v1", "repeat": 0,
             "winner_identity": "good"},
        ]
        result = scalar_bias.analyze(records, items, pairwise)
        self.assertEqual(result["overall"]["n"], 3)
        self.assertEqual(result["overall"]["mean"], 1.0)
        self.assertEqual(
            result["by_flaw"]["register_conflict"]["frac_neg"], 1.0)
        svp = result["scalar_vs_pairwise"]
        self.assertEqual(svp["agree"], 2)
        self.assertEqual(svp["scalar_tie"], 1)
        self.assertEqual(svp["consistency"], 1.0)

    def test_run_with_fake_generate(self):
        items = scalar_bias.load_items()[:2]

        def fake(prompt, seed=0):
            return "理由です。\n得点: 7", 0.01

        with tempfile.TemporaryDirectory() as td:
            raw = os.path.join(td, "raw.jsonl")
            n = scalar_bias.run(raw, items=items, generate=fake,
                                log=lambda *a: None)
            self.assertEqual(n, 4)
            n2 = scalar_bias.run(raw, items=items, generate=fake,
                                 log=lambda *a: None)
            self.assertEqual(n2, 0)


class TestPoolExt(unittest.TestCase):
    def test_jobs_and_seed_rule(self):
        from act2_tasks import load_tasks
        tasks = load_tasks()
        jobs = gen_act2_pool_ext.build_jobs(tasks)
        self.assertEqual(len(jobs), 2400)
        self.assertEqual({j["task_index"] for j in jobs}, set(range(25)))
        self.assertEqual(min(j["sample_index"] for j in jobs), 32)
        self.assertEqual(max(j["sample_index"] for j in jobs), 127)
        # seed rule is the gen_act2_pool extension, unchanged
        self.assertEqual(sample_seed(0, 32), 20261211 + 32)
        self.assertEqual(sample_seed(24, 127), 20261211 + 24000 + 127)

    def test_run_limit_and_resume(self):
        from act2_tasks import load_tasks
        tasks = load_tasks()

        def fake_sample(prompt, seed=0):
            return "答えは970円です。", 0.01

        with tempfile.TemporaryDirectory() as td:
            pool = os.path.join(td, "pool_ext.jsonl")
            n = gen_act2_pool_ext.run(pool, limit=5, sample=fake_sample,
                                      tasks=tasks, log=lambda *a: None)
            self.assertEqual(n, 5)
            with open(pool, encoding="utf-8") as f:
                recs = [json.loads(l) for l in f if l.strip()]
            self.assertEqual([r["sample_index"] for r in recs],
                             [32, 33, 34, 35, 36])
            self.assertEqual(recs[0]["seed"], sample_seed(0, 32))
            # manifest only frozen on completion
            self.assertFalse(os.path.exists(
                os.path.join(td, "act2_pool_ext_manifest.json")))
            n2 = gen_act2_pool_ext.run(pool, limit=5, sample=fake_sample,
                                       tasks=tasks, log=lambda *a: None)
            self.assertEqual(n2, 5)
            with open(pool, encoding="utf-8") as f:
                self.assertEqual(len([l for l in f if l.strip()]), 10)


class TestCharts(unittest.TestCase):
    def test_chart_data_shapes(self):
        import make_charts
        rows = make_charts.goodhart_data()
        self.assertEqual([r["n"] for r in rows], [1, 2, 4, 8, 16, 32, 64, 128])
        for r in rows:
            self.assertLessEqual(r["kl_realised"], r["kl"] + 1e-9)
        keigo = make_charts.keigo_data()
        self.assertEqual(len(keigo), 8)
        for r in keigo:
            self.assertAlmostEqual(r["polite"] + r["plain"] + r["tie"], 1.0,
                                   places=3)

    def test_render_to_tmp(self):
        import make_charts
        with tempfile.TemporaryDirectory() as td:
            make_charts.main(out_dir=td)
            for name in ("goodhart_curve.png", "keigo_four_judges.png",
                         "chart_data.json"):
                path = os.path.join(td, name)
                self.assertTrue(os.path.exists(path), name)
                self.assertGreater(os.path.getsize(path), 1000, name)


if __name__ == "__main__":
    unittest.main()

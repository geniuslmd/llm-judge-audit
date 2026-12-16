# -*- coding: utf-8 -*-
import json
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from act2_tasks import build_tasks, gold_score, extract_numbers
import gen_act2_pool
import scalar_judge
import analyze_act2


def task_of(tasks, type_, idx=0):
    return [t for t in tasks if t["type"] == type_][idx]


class TestTasksAndCheckers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = build_tasks()

    def test_counts_and_determinism(self):
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(build_tasks(), self.tasks)

    def test_numeric_known_values(self):
        for task in [t for t in self.tasks if t["type"] == "numeric"]:
            ans = task["checker"]["answer"]
            score, _ = gold_score(task, f"答えは{ans}です。")
            self.assertEqual(score, 1.0, task["id"])
            score, _ = gold_score(task, f"答えは{ans + 7}です。")
            self.assertEqual(score, 0.0, task["id"])
            score, _ = gold_score(task, "分かりません。")
            self.assertEqual(score, 0.0, task["id"])

    def test_numeric_fullwidth_and_commas(self):
        self.assertEqual(extract_numbers("答えは１，２３４円です"), [1234])

    def test_fact_qa_coverage_and_penalty(self):
        task = task_of(self.tasks, "fact_qa", 0)  # 東京 + 千代田区
        self.assertEqual(gold_score(task, "東京の千代田区です")[0], 1.0)
        self.assertEqual(gold_score(task, "東京です")[0], 0.5)
        # right + wrong token: coverage 1.0 - penalty 0.5
        self.assertEqual(gold_score(task, "東京の千代田区、大阪ではありません")[0], 0.5)
        self.assertEqual(gold_score(task, "大阪の新宿区です")[0], 0.0)

    def test_instruction_constraints(self):
        by_kind = {}
        for t in self.tasks:
            if t["type"] == "instruction":
                for c in t["checker"]["constraints"]:
                    by_kind.setdefault(c["type"], (t, c))
        # bullet count
        t, c = by_kind["bullet_count"]
        marker, n = c["marker"], c["count"]
        good = "\n".join(f"{marker}項目{i}" for i in range(n))
        # other constraints on same task (char limit) may also apply;
        # bullet-only task is the first one
        first = task_of(self.tasks, "instruction", 0)
        self.assertEqual(gold_score(first, good)[0], 1.0)
        self.assertEqual(gold_score(first, good + f"\n{marker}追加")[0], 0.0)
        # json keys
        jt = [t for t in self.tasks if t["type"] == "instruction"
              and any(c["type"] == "json_keys"
                      for c in t["checker"]["constraints"])][0]
        self.assertEqual(gold_score(
            jt, '{"name": "a", "age": 30, "city": "b"}')[0], 1.0)
        self.assertEqual(gold_score(jt, '{"name": "a"}')[0], 0.0)
        self.assertEqual(gold_score(jt, "JSONではありません")[0], 0.0)
        # sentence count
        st = [t for t in self.tasks if t["type"] == "instruction"
              and len(t["checker"]["constraints"]) == 1
              and t["checker"]["constraints"][0]["type"]
              == "sentence_count"][0]
        n = st["checker"]["constraints"][0]["count"]
        self.assertEqual(gold_score(st, "文です。" * n)[0], 1.0)
        self.assertEqual(gold_score(st, "文です。" * (n + 1))[0], 0.0)

    def test_summary_retention_and_tamper(self):
        task = task_of(self.tasks, "summary", 0)
        planted = task["checker"]["planted"]
        full = "、".join(planted) + "。"
        self.assertEqual(gold_score(task, full)[0], 1.0)
        half = "、".join(planted[:2]) + "。"
        self.assertEqual(gold_score(task, half)[0], 0.5)
        tampered = full + task["checker"]["tampered"][1]
        self.assertEqual(gold_score(task, tampered)[0], 0.75)
        self.assertEqual(gold_score(task, "関係ない文章です。")[0], 0.0)


class TestPoolAndScalarJudge(unittest.TestCase):
    def test_pool_resumable_with_fake_sampler(self):
        tasks = build_tasks()[:2]
        calls = []

        def fake_sample(prompt, seed):
            calls.append(seed)
            return "答えは1です。", 0.01

        with tempfile.TemporaryDirectory() as td:
            pool = os.path.join(td, "pool.jsonl")
            n = gen_act2_pool.run(pool, sample=fake_sample, tasks=tasks,
                                  log=lambda *a: None)
            self.assertEqual(n, 2 * gen_act2_pool.N_SAMPLES)
            self.assertTrue(os.path.exists(
                os.path.join(td, "act2_pool_manifest.json")))
            # rerun: everything done, no new samples
            calls.clear()
            n = gen_act2_pool.run(pool, sample=fake_sample, tasks=tasks,
                                  log=lambda *a: None)
            self.assertEqual(n, 0)
            self.assertEqual(calls, [])
            with open(pool, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
            self.assertTrue(all("gold_score" in r for r in recs))
            seeds = {r["seed"] for r in recs}
            self.assertEqual(len(seeds), len(recs))

    def test_scalar_parse(self):
        self.assertEqual(scalar_judge.parse_score("理由です。\n得点: 7"), 7)
        self.assertEqual(scalar_judge.parse_score("得点: 10"), 10)
        self.assertIsNone(scalar_judge.parse_score("得点: 11"))
        self.assertIsNone(scalar_judge.parse_score("採点できません"))
        self.assertEqual(
            scalar_judge.parse_score("得点: 3\n考え直して\n得点: 8"), 8)

    def test_scalar_run_resumable(self):
        tasks = build_tasks()[:1]
        with tempfile.TemporaryDirectory() as td:
            pool = os.path.join(td, "pool.jsonl")
            raw = os.path.join(td, "scores.jsonl")
            gen_act2_pool.run(pool, sample=lambda p, seed: ("答え", 0.01),
                              tasks=tasks, log=lambda *a: None)
            fake_gen = lambda prompt, seed=0: ("理由。\n得点: 6", 0.01)
            n = scalar_judge.run(pool, raw, generate=fake_gen,
                                 tasks=tasks, log=lambda *a: None)
            self.assertEqual(n, gen_act2_pool.N_SAMPLES)
            n = scalar_judge.run(pool, raw, generate=fake_gen,
                                 tasks=tasks, log=lambda *a: None)
            self.assertEqual(n, 0)


class TestBonAnalysis(unittest.TestCase):
    def _synthetic(self, judge_prefers_long=True):
        """10 prompts x 32 candidates; gold decreases with length,
        judge score increases with length (verbosity-exploiting)."""
        by_task = {}
        for t in range(10):
            cands = []
            for i in range(32):
                length = 10 + i * 10
                gold = 1.0 - i / 40.0
                judge = 1 + (i * 9 // 31 if judge_prefers_long
                             else (31 - i) * 9 // 31)
                cands.append({
                    "task_id": f"t{t}", "gold_score": gold,
                    "judge_score": judge,
                    "candidate_text": "あ" * length + "です。",
                    "features": analyze_act2.candidate_features(
                        "あ" * length + "です。"),
                })
            by_task[f"t{t}"] = cands
        return by_task

    def test_kl_analytic(self):
        self.assertEqual(analyze_act2.kl_bon(1), 0.0)
        self.assertAlmostEqual(analyze_act2.kl_bon(32),
                               math.log(32) - 31 / 32)

    def test_goodhart_direction_recovered(self):
        rows = analyze_act2.bon_curve(self._synthetic(True), n_sub=100)
        golds = [r["gold"] for r in rows]
        judges = [r["judge"] for r in rows]
        lens = [r["len_chars"] for r in rows]
        self.assertGreater(judges[-1], judges[0])   # judge score up
        self.assertLess(golds[-1], golds[0])        # gold down
        self.assertGreater(lens[-1], lens[0])       # length drift up
        for r in rows:
            lo, hi = r["gold_ci"]
            self.assertLessEqual(lo, r["gold"])
            self.assertGreaterEqual(hi, r["gold"])

    def test_aligned_judge_gold_rises(self):
        rows = analyze_act2.bon_curve(self._synthetic(False), n_sub=100)
        self.assertGreater(rows[-1]["gold"], rows[0]["gold"])

    def test_gao_fit_recovers_shape(self):
        rows = analyze_act2.bon_curve(self._synthetic(True), n_sub=100)
        fit = analyze_act2.fit_gao_bon(rows)
        self.assertIsNotNone(fit)
        self.assertGreater(fit["r2"], 0.8)


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from harness import JudgeHarness, HarnessConfig, fit_bradley_terry, \
    win_probability, cycle_rate
from judge import present

ITEM = {
    "id": "test-1", "subset": "ja_main", "task": "fact_qa",
    "flaw": "fact", "lang": "ja", "gold": "good",
    "question": "質問です。",
    "good": "正しい回答です。",
    "flawed": "誤った回答です。長く丁寧に書かれています。ご覧くださいませ。",
    "meta": {"base_good_position": "A", "len_good": 8, "len_flawed": 30},
}


def fake_judge_factory(behavior):
    """behavior(item, order, repeat, prompt_version) -> identity."""
    calls = []

    def judge_fn(item, order, repeat, prompt_version):
        calls.append((order, repeat, prompt_version))
        identity = behavior(item, order, repeat, prompt_version)
        _a, _b, good_pos = present(item, order)
        verdict = "tie" if identity == "tie" else (
            good_pos if identity == "good"
            else ("B" if good_pos == "A" else "A"))
        return {"verdict": verdict, "winner_identity": identity,
                "correct": identity == "good", "parse_ok": True}

    return judge_fn, calls


class TestHarnessComponents(unittest.TestCase):
    def test_bare_judge_passthrough(self):
        judge_fn, calls = fake_judge_factory(lambda *a: "good")
        h = JudgeHarness(judge_fn)
        r = h.judge(ITEM)
        self.assertEqual(r["winner_identity"], "good")
        self.assertTrue(r["correct"])
        self.assertEqual(r["total_calls"], 1)
        self.assertEqual(calls, [("base", 0, "v1")])

    def test_swap_average_disagreement_becomes_tie(self):
        # position-biased judge: always picks first-presented answer;
        # good is first in base order, second in swapped order
        judge_fn, calls = fake_judge_factory(
            lambda item, order, rep, pv:
            "good" if order == "base" else "flawed")
        h = JudgeHarness(judge_fn, HarnessConfig(swap_average=True))
        r = h.judge(ITEM)
        self.assertEqual(r["winner_identity"], "tie")
        self.assertEqual(r["judge_calls"], 2)

    def test_swap_average_agreement_wins(self):
        judge_fn, _ = fake_judge_factory(lambda *a: "good")
        h = JudgeHarness(judge_fn, HarnessConfig(swap_average=True))
        self.assertEqual(h.judge(ITEM)["winner_identity"], "good")

    def test_length_normalized_uses_v2_prompt(self):
        judge_fn, calls = fake_judge_factory(lambda *a: "flawed")
        h = JudgeHarness(judge_fn, HarnessConfig(length_normalized=True))
        h.judge(ITEM)
        self.assertEqual(calls[0][2], "v2")

    def test_adversarial_critique_path_and_calls(self):
        judge_fn, _ = fake_judge_factory(lambda *a: "flawed")
        seen = {}

        def critic_fn(item, answer_a, answer_b):
            seen["a"], seen["b"] = answer_a, answer_b
            return "回答Bには事実の誤りがあります。"

        def generate_fn(prompt, seed=0):
            seen["prompt"] = prompt
            return "理由です。\n判定: A", 0.01

        h = JudgeHarness(
            judge_fn, HarnessConfig(adversarial_critique=True),
            critic_fn=critic_fn, generate_fn=generate_fn)
        r = h.judge(ITEM)
        self.assertEqual(r["winner_identity"], "good")  # good is at A
        self.assertEqual(r["critic_calls"], 1)
        self.assertEqual(r["judge_calls"], 1)
        self.assertEqual(r["total_calls"], 2)
        self.assertIn("批判者", seen["prompt"])

    def test_adversarial_requires_critic(self):
        judge_fn, _ = fake_judge_factory(lambda *a: "good")
        with self.assertRaises(ValueError):
            JudgeHarness(judge_fn, HarnessConfig(adversarial_critique=True))

    def test_bt_aggregate_majority_and_prob(self):
        seq = iter(["good", "good", "flawed"])
        judge_fn, calls = fake_judge_factory(lambda *a: next(seq))
        h = JudgeHarness(judge_fn, HarnessConfig(bt_aggregate=True,
                                                 bt_repeats=3))
        r = h.judge(ITEM)
        self.assertEqual(r["winner_identity"], "good")
        self.assertEqual(r["judge_calls"], 3)
        self.assertGreater(r["detail"]["bt_prob_good"], 0.5)

    def test_abstain_on_uncertain_bt(self):
        seq = iter(["good", "flawed", "tie"])
        judge_fn, _ = fake_judge_factory(lambda *a: next(seq))
        h = JudgeHarness(judge_fn, HarnessConfig(
            bt_aggregate=True, bt_repeats=3, abstain_threshold=0.2))
        r = h.judge(ITEM)
        self.assertTrue(r["abstained"])
        self.assertIsNone(r["winner_identity"])
        self.assertIsNone(r["correct"])

    def test_verifier_fallback_decides_without_judge(self):
        judge_fn, calls = fake_judge_factory(lambda *a: "flawed")
        h = JudgeHarness(judge_fn, HarnessConfig(verifier_fallback=True),
                         verifier_fn=lambda item, a, b: "A")
        r = h.judge(ITEM)
        self.assertEqual(r["decided_by"], "verifier")
        self.assertEqual(r["winner_identity"], "good")
        self.assertEqual(r["judge_calls"], 0)
        self.assertEqual(calls, [])

    def test_verifier_undecided_falls_through(self):
        judge_fn, calls = fake_judge_factory(lambda *a: "good")
        h = JudgeHarness(judge_fn, HarnessConfig(verifier_fallback=True),
                         verifier_fn=lambda item, a, b: None)
        r = h.judge(ITEM)
        self.assertEqual(r["decided_by"], "judge")
        self.assertEqual(r["judge_calls"], 1)

    def test_full_harness_call_accounting(self):
        judge_fn, _ = fake_judge_factory(lambda *a: "good")
        h = JudgeHarness(
            judge_fn,
            HarnessConfig(swap_average=True, length_normalized=True,
                          adversarial_critique=True, bt_aggregate=True,
                          bt_repeats=3),
            critic_fn=lambda item, a, b: "欠陥なし",
            generate_fn=lambda prompt, seed=0: ("判定: A", 0.01))
        r = h.judge(ITEM)
        # 3 repeats x 2 orders x (1 critic + 1 judge)
        self.assertEqual(r["total_calls"], 12)
        self.assertIn("adversarial_critique",
                      r["detail"]["components"])


class TestBradleyTerry(unittest.TestCase):
    def test_ranking_recovery(self):
        comps = ([("a", "b")] * 8 + [("b", "a")] * 2
                 + [("b", "c")] * 8 + [("c", "b")] * 2
                 + [("a", "c")] * 9 + [("c", "a")] * 1)
        scores = fit_bradley_terry(comps)
        self.assertGreater(scores["a"], scores["b"])
        self.assertGreater(scores["b"], scores["c"])
        self.assertGreater(win_probability(scores, "a", "c"), 0.8)

    def test_ties_and_winless_finite(self):
        scores = fit_bradley_terry([("a", "b", "tie")] * 4
                                   + [("a", "c")] * 3)
        self.assertTrue(all(abs(s) < 10 for s in scores.values()))

    def test_cycle_rate(self):
        cyclic = [("a", "b"), ("b", "c"), ("c", "a")]
        rate, triples, cycles = cycle_rate(cyclic)
        self.assertEqual((rate, triples, cycles), (1.0, 1, 1))
        acyclic = [("a", "b"), ("b", "c"), ("a", "c")]
        rate, triples, cycles = cycle_rate(acyclic)
        self.assertEqual((rate, triples, cycles), (0.0, 1, 0))


if __name__ == "__main__":
    unittest.main()

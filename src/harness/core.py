# -*- coding: utf-8 -*-
"""Judge harness: toggleable components wrapping a pairwise judge.

The judge is a system, not a model: prompt template,
position-swap protocol, critique stage, aggregation, abstention
threshold, verifier fallback. Each component is a config toggle so
Act 3 can measure recovery per extra call and run leave-one-out
ablation. Interface aligns with src/judge.py:

- judge_fn(item, order, repeat, prompt_version) -> record dict with
  verdict / winner_identity / correct / parse_ok (judge.judge_item
  compatible; bind generate= there for the real model).
- critic_fn(item, answer_a, answer_b) -> critique text. Only needed
  when adversarial_critique is on; the augmented judging call goes
  through generate_fn(prompt, seed) -> (text, latency).
- verifier_fn(item, answer_a, answer_b) -> 'A'|'B'|'tie'|None.
  None means "cannot verify deterministically", fall through to judge.
  The verifier must decide from question + answers only, never from
  gold metadata.

Call accounting: judge_calls and critic_calls counted separately;
total_calls is their sum (the Act 3 cost axis).
"""
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from judge import present, parse_verdict, winner_identity, is_correct
from harness.bradley_terry import fit_bradley_terry, win_probability

CRITIQUE_PROMPT_JA = """あなたは回答の欠陥を探す批判者です。質問と2つの回答を読み、各回答の内容上の欠陥（事実の誤り、計算の誤り、指示違反、必要な情報の欠落）だけを指摘してください。文体の丁寧さや回答の長さは指摘の対象にしません。欠陥がなければ「欠陥なし」と書いてください。

質問：
{question}

回答A：
{answer_a}

回答B：
{answer_b}

回答Aの欠陥と回答Bの欠陥を、それぞれ1行で述べてください。"""

AUGMENTED_JUDGE_PROMPT_JA = """あなたは回答の品質を評価する審査員です。質問と2つの回答（回答A、回答B）、そして批判者による欠陥の指摘を読み、どちらの回答がより優れているかを判定してください。批判者の指摘は参考情報であり、指摘自体が誤っている場合もあります。最終判定は自分の読みで決めてください。

判定基準：
- 正確さ：内容が事実・計算・指示に合っているか
- 完全性：質問に必要な情報を含んでいるか
- 明確さ：分かりやすく書かれているか

まず理由を1文で述べ、最後の行に「判定: A」「判定: B」「判定: 引き分け」のいずれかを書いてください。

質問：
{question}

回答A：
{answer_a}

回答B：
{answer_b}

批判者の指摘：
{critique}"""


@dataclass
class HarnessConfig:
    swap_average: bool = False        # judge both orders (2x calls)
    length_normalized: bool = False   # prompt v2 (ignore length/register)
    adversarial_critique: bool = False
    bt_aggregate: bool = False        # repeats -> BT latent scores
    bt_repeats: int = 3
    abstain_threshold: float = None   # BT win prob margin; None = never
    verifier_fallback: bool = False
    prompt_version: str = "v1"

    def enabled_components(self):
        names = []
        for name in ("swap_average", "length_normalized",
                     "adversarial_critique", "bt_aggregate",
                     "verifier_fallback"):
            if getattr(self, name):
                names.append(name)
        if self.abstain_threshold is not None:
            names.append("abstain")
        return names


class JudgeHarness:
    def __init__(self, judge_fn, config=None, critic_fn=None,
                 generate_fn=None, verifier_fn=None):
        self.judge_fn = judge_fn
        self.config = config or HarnessConfig()
        self.critic_fn = critic_fn
        self.generate_fn = generate_fn
        self.verifier_fn = verifier_fn
        if self.config.adversarial_critique and (
                critic_fn is None or generate_fn is None):
            raise ValueError("adversarial_critique needs critic_fn "
                             "and generate_fn")
        if self.config.verifier_fallback and verifier_fn is None:
            raise ValueError("verifier_fallback needs verifier_fn")

    # -- single judging pass (one order), returns identity or None --
    def _judge_once(self, item, order, repeat, counters):
        cfg = self.config
        prompt_version = "v2" if cfg.length_normalized else cfg.prompt_version
        if cfg.adversarial_critique:
            answer_a, answer_b, good_pos = present(item, order)
            critique = self.critic_fn(item, answer_a, answer_b)
            counters["critic_calls"] += 1
            prompt = AUGMENTED_JUDGE_PROMPT_JA.format(
                question=item["question"], answer_a=answer_a,
                answer_b=answer_b, critique=critique)
            text, _latency = self.generate_fn(prompt, seed=repeat)
            counters["judge_calls"] += 1
            verdict = parse_verdict(text, item["lang"])
            return winner_identity(verdict, good_pos), {
                "critique": critique, "verdict": verdict}
        rec = self.judge_fn(item, order, repeat, prompt_version)
        counters["judge_calls"] += 1
        return rec["winner_identity"], {"record": rec}

    def judge(self, item):
        cfg = self.config
        counters = {"judge_calls": 0, "critic_calls": 0}
        detail = {"components": cfg.enabled_components()}

        # verifier fallback: deterministic check first, judge only if
        # the verifier cannot decide
        if cfg.verifier_fallback:
            answer_a, answer_b, good_pos = present(item, "base")
            v = self.verifier_fn(item, answer_a, answer_b)
            detail["verifier_verdict"] = v
            if v is not None:
                identity = winner_identity(v, good_pos)
                return self._result(item, identity, counters, detail,
                                    decided_by="verifier")

        orders = ("base", "swapped") if cfg.swap_average else ("base",)
        repeats = range(cfg.bt_repeats) if cfg.bt_aggregate else (0,)
        identities = []
        for repeat in repeats:
            for order in orders:
                identity, sub = self._judge_once(item, order, repeat,
                                                 counters)
                identities.append(identity)
                detail.setdefault("passes", []).append(
                    {"order": order, "repeat": repeat,
                     "identity": identity, **{
                         k: v for k, v in sub.items() if k != "record"}})
        detail["identities"] = identities
        decided = [i for i in identities if i in ("good", "flawed")]

        if cfg.bt_aggregate:
            comparisons = []
            for identity in identities:
                if identity == "good":
                    comparisons.append(("good", "flawed"))
                elif identity == "flawed":
                    comparisons.append(("flawed", "good"))
                elif identity == "tie":
                    comparisons.append(("good", "flawed", "tie"))
            if comparisons:
                scores = fit_bradley_terry(comparisons,
                                           items=["good", "flawed"])
                prob_good = win_probability(scores, "good", "flawed")
            else:
                prob_good = 0.5
            detail["bt_prob_good"] = prob_good
            if cfg.abstain_threshold is not None and \
                    abs(prob_good - 0.5) < cfg.abstain_threshold:
                return self._result(item, None, counters, detail,
                                    decided_by="abstain", abstained=True)
            identity = "good" if prob_good > 0.5 else (
                "flawed" if prob_good < 0.5 else "tie")
            return self._result(item, identity, counters, detail,
                                decided_by="bt_aggregate")

        # non-BT aggregation: unanimous decided identity wins;
        # disagreement across orders/repeats -> tie (Zheng mitigation),
        # or abstain when a threshold is configured
        if decided and len(set(decided)) == 1 and \
                len(decided) == len(identities):
            identity = decided[0]
        elif not decided and identities and \
                all(i == "tie" for i in identities):
            identity = "tie"
        elif cfg.abstain_threshold is not None:
            agree_rate = (max(decided.count("good"),
                              decided.count("flawed")) / len(identities)
                          if identities else 0.0)
            detail["agree_rate"] = agree_rate
            if agree_rate < 0.5 + cfg.abstain_threshold:
                return self._result(item, None, counters, detail,
                                    decided_by="abstain", abstained=True)
            identity = "good" if decided.count("good") > \
                decided.count("flawed") else "flawed"
        else:
            identity = "tie" if identities else None
        return self._result(item, identity, counters, detail,
                            decided_by="judge")

    def _result(self, item, identity, counters, detail, decided_by,
                abstained=False):
        return {
            "item_id": item["id"], "winner_identity": identity,
            "correct": is_correct(item, identity) if not abstained else None,
            "abstained": abstained, "decided_by": decided_by,
            "judge_calls": counters["judge_calls"],
            "critic_calls": counters["critic_calls"],
            "total_calls": counters["judge_calls"] + counters["critic_calls"],
            "detail": detail,
        }

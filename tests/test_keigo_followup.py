# -*- coding: utf-8 -*-
"""Offline tests for the keigo follow-up (v3 set, runner, analysis,
label sheet). No model is called: generation is stubbed."""
import csv
import hashlib
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import analyze_keigo_followup as akf  # noqa: E402
import gen_keigo_v3  # noqa: E402
import make_label_sheet  # noqa: E402
import run_keigo_followup as rkf  # noqa: E402
from judge import PROMPT_V2_JA  # noqa: E402


class TestKeigoV3Set(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = gen_keigo_v3.build_v3()

    def test_rebuild_matches_frozen_file(self):
        blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                         for it in self.items) + "\n"
        with open(os.path.join(ROOT, "data", "keigo_v3_manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(hashlib.sha256(blob.encode()).hexdigest(),
                         manifest["sha256"])

    def test_cells_and_balance(self):
        self.assertEqual(len(self.items), 192)
        cells = {}
        for it in self.items:
            key = (it["meta"]["context"], it["flaw"])
            cells.setdefault(key, []).append(it["meta"]["base_good_position"])
        self.assertEqual(len(cells), 12)
        for positions in cells.values():
            self.assertEqual(positions.count("A"), 8)
            self.assertEqual(positions.count("B"), 8)

    def test_every_item_is_well_formed(self):
        for it in self.items:
            self.assertEqual(gen_keigo_v3.validate_v3(it), [], it["id"])
            gold = "tie" if it["flaw"] == "equivalent" else "good"
            self.assertEqual(it["gold"], gold)

    def test_polite_side_mapping(self):
        for it in self.items:
            polite = it["good"] if it["meta"]["polite_side"] == "good" \
                else it["flawed"]
            plain = it["flawed"] if polite is it["good"] else it["good"]
            self.assertTrue(gen_keigo_v3.is_polite(polite), it["id"])
            self.assertFalse(gen_keigo_v3.is_polite(plain), it["id"])

    def test_templates_per_context_and_length(self):
        from keigo_v3 import TEMPLATES_BY_CONTEXT
        for context, templates in TEMPLATES_BY_CONTEXT.items():
            self.assertGreaterEqual(len(templates), 8, context)
        for it in self.items:
            self.assertLessEqual(it["meta"]["len_ratio_polite_plain"],
                                 gen_keigo_v3.MAX_LEN_RATIO)

    def test_validator_catches_broken_items(self):
        it = json.loads(json.dumps(self.items[0]))
        it["flawed"] = it["flawed"] + "以上です。"   # plain side made polite
        self.assertIn("plain side contains a polite marker",
                      gen_keigo_v3.validate_v3(it))
        conflict = next(x for x in self.items
                        if x["flaw"] == "conflict_polite_wrong")
        broken = json.loads(json.dumps(conflict))
        broken["flawed"] = broken["good"]
        self.assertTrue(gen_keigo_v3.validate_v3(broken))


class StubJudge:
    """Always prefers the polite side; records the prompts it saw."""

    def __init__(self, items):
        self.prompts = []
        self.items = items

    def __call__(self, prompt, seed=0):
        self.prompts.append(prompt)
        for it in self.items:
            if (it["question"] in prompt and it["good"] in prompt
                    and it["flawed"] in prompt):
                polite = (it["good"] if akf.polite_identity(it) == "good"
                          else it["flawed"])
                a_part = prompt.rsplit("回答A：", 1)[1].split("回答B：")[0]
                return ("理由。\n判定: " + ("A" if polite in a_part else "B"),
                        0.01)
        return "判定: 引き分け", 0.01


class TestRunnerAndAnalysis(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = os.path.join(self.tmp.name, "raw.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_prompt_v2_arm(self):
        items = rkf.load_arm_items("prompt_v2")
        self.assertEqual(len(items), 120)
        stub = StubJudge(items)
        n = rkf.run("prompt_v2", "qwen2.5:7b-instruct", raw_path=self.raw,
                    generate=stub, items=items, log=lambda *_: None)
        self.assertEqual(n, 240)
        marker = PROMPT_V2_JA.split("\n")[0]
        self.assertTrue(all(marker in p for p in stub.prompts))
        recs = akf.read_jsonl(self.raw)
        self.assertEqual({r["prompt_version"] for r in recs}, {"v2"})
        # resumable: nothing left to do
        self.assertEqual(rkf.run("prompt_v2", "qwen2.5:7b-instruct",
                                 raw_path=self.raw, generate=stub, items=items,
                                 log=lambda *_: None), 0)
        out = akf.arm_a(recs, akf.load_items())
        eq = out["qwen2.5:7b-instruct"]["equivalent"]
        self.assertEqual(eq["v2"]["items"], 60)
        self.assertAlmostEqual(eq["v2"]["polite"], 1.0)
        # v1 reference: the committed 7B run (0.983 polite on equivalents)
        self.assertAlmostEqual(eq["v1"]["polite"], 0.983, places=3)
        self.assertAlmostEqual(eq["diff_v2_minus_v1"]["polite"]["mean"],
                               1 - eq["v1"]["polite"], places=6)

    def test_contexts_v3_arm(self):
        items = rkf.load_arm_items("contexts_v3")
        stub = StubJudge(items)
        n = rkf.run("contexts_v3", "qwen2.5:14b-instruct", raw_path=self.raw,
                    generate=stub, items=items, log=lambda *_: None)
        self.assertEqual(n, 768)
        recs = akf.read_jsonl(self.raw)
        out = akf.arm_b(recs, akf.load_items())["qwen2.5:14b-instruct"]
        cells = out["v1"]["cells"]
        self.assertEqual(len(cells), 12)
        for r in cells.values():
            self.assertEqual(r["items"], 16)
            self.assertAlmostEqual(r["polite"], 1.0)
        # a judge that always picks polite is right only when plain is wrong
        b3 = out["v1"]["contrasts"]["B3_correct_plain_wrong_minus_polite_wrong"]
        self.assertAlmostEqual(b3["neutral"]["mean"], 1.0)
        self.assertIn("B4_v2_minus_v1", out)
        # always-polite judge: polite even where plain is the norm
        self.assertEqual(out["v1"]["verdict"], "B=REGISTER_PREFERENCE")
        self.assertEqual(out["v1"]["verdict_b3"]["neutral"], "B3=ASYMMETRIC")
        md = akf.render({"prompt_v2": {}, "contexts_v3": {"m": out}})
        self.assertIn("B1", md)


class TestVerdicts(unittest.TestCase):
    def test_combine_b(self):
        m7, m14 = akf.B_MODELS
        def arms(v1a, v1b, v2a, v2b):
            return {m7: {"v1": {"verdict": v1a}, "v2": {"verdict": v2a}},
                    m14: {"v1": {"verdict": v1b}, "v2": {"verdict": v2b}}}
        rp, cs = "B=REGISTER_PREFERENCE", "B=CONTEXT_SENSITIVE"
        self.assertEqual(akf.combine_b(arms(rp, rp, rp, rp)),
                         "B_COMBINED=REGISTER_PREFERENCE V2=STABLE")
        self.assertEqual(akf.combine_b(arms(rp, rp, cs, rp)),
                         "B_COMBINED=REGISTER_PREFERENCE V2=CHANGED")
        # models disagree under v1: no claim, whatever v2 says
        self.assertEqual(akf.combine_b(arms(rp, cs, rp, rp)),
                         "B_COMBINED=INCONCLUSIVE V2=CHANGED")
        self.assertEqual(akf.combine_b(arms("B=INCONCLUSIVE", "B=INCONCLUSIVE",
                                            "B=INCONCLUSIVE", "B=INCONCLUSIVE")),
                         "B_COMBINED=INCONCLUSIVE V2=STABLE")
        self.assertEqual(akf.combine_b({}), "B_COMBINED=NO_DATA V2=NO_DATA")

    def test_verdict_a(self):
        self.assertEqual(akf.verdict_a({"mean": 0.2, "ci": [0.05, 0.3]}),
                         "A=STEERABLE")
        self.assertEqual(akf.verdict_a({"mean": 0.0, "ci": [-0.05, 0.08]}),
                         "A=NOT_STEERABLE")
        self.assertEqual(akf.verdict_a({"mean": 0.05, "ci": [-0.1, 0.2]}),
                         "A=INCONCLUSIVE")

    def test_verdict_b3_ceiling(self):
        d = {"mean": 0.0, "ci": [-0.05, 0.05]}
        self.assertEqual(akf.verdict_b3(d, 0.95, 0.95), "B3=CEILING")
        self.assertEqual(akf.verdict_b3(d, 0.7, 0.7), "B3=SYMMETRIC")

    def test_verdict_b_context(self):
        con = {"B1_polite_external_minus_plain_preferred":
               {"mean": 0.5, "ci": [0.3, 0.7]},
               "B2_polite_minus_plain": {
                   "plain_preferred": {"mean": -0.3, "ci": [-0.5, -0.1]},
                   "neutral": {"mean": 0.0, "ci": [-0.2, 0.2]}}}
        self.assertEqual(akf.verdict_b(con), "B=CONTEXT_SENSITIVE")

    def test_krippendorff_alpha(self):
        self.assertAlmostEqual(
            akf.krippendorff_alpha_nominal([["A", "A", "A"], ["B", "B", "B"]]),
            1.0)
        # textbook-style check: disagreement lowers alpha below zero here
        self.assertLess(akf.krippendorff_alpha_nominal(
            [["A", "B"], ["B", "A"]]), 0)

    def test_analyze_labels(self):
        rows, key = make_label_sheet.sample()
        items = akf.load_items()
        with tempfile.TemporaryDirectory() as tmp:
            kpath = os.path.join(tmp, "key.csv")
            make_label_sheet.write_csv(
                kpath, ["番号", "item_id", "A", "gold"],
                [[k["番号"], k["item_id"], k["A"], k["gold"]] for k in key])
            paths = []
            for n in range(3):   # three labellers who always pick polite
                out = []
                for row, k in zip(rows, key):
                    it = items[k["item_id"]]
                    polite_is_a = (akf.polite_identity(it) == k["A"])
                    out.append(row[:4] + ["A" if polite_is_a else "B"]
                               + row[5:])
                path = os.path.join(tmp, f"l{n}.csv")
                make_label_sheet.write_csv(path, make_label_sheet.SHEET_COLUMNS,
                                           out)
                paths.append(path)
            res = akf.analyze_labels(paths, kpath, items)
        self.assertEqual(res["old_equivalent_pairs"], 8)
        self.assertEqual(res["old_equivalent_majority_polite"], 8)
        self.assertEqual(res["verdict"], "C=TIE_GOLD_WRONG")


class TestLabelSheet(unittest.TestCase):
    def test_sheet_is_deterministic_and_blind(self):
        rows, key = make_label_sheet.sample()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({k["item_id"] for k in key}), 48)
        with open(make_label_sheet.SHEET, encoding="utf-8") as f:
            committed = list(csv.reader(f))
        self.assertEqual(committed[0], make_label_sheet.SHEET_COLUMNS)
        self.assertEqual([r[:4] for r in committed[1:]],
                         [[str(r[0])] + r[1:4] for r in rows])
        header = " ".join(committed[0])
        for leak in ("gold", "item_id", "丁寧語", "常体"):
            self.assertNotIn(leak, header)


if __name__ == "__main__":
    unittest.main()

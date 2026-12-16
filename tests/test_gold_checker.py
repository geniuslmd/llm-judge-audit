# -*- coding: utf-8 -*-
"""Regression tests for the Act 2 key-fact checker (fixed 2026-12-15,
see eval/errata.md)."""
import json
import os
import sys
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from act2_tasks import gold_score, load_tasks, rescore  # noqa: E402

TASKS = {t["id"]: t for t in load_tasks()}


def score(task_id, text):
    return gold_score(TASKS[task_id], text)[0]


class TestKeyFactChecker(unittest.TestCase):
    def test_wrong_token_not_found_inside_key(self):
        # 'CO' (wrong) inside 'CO2' (key) used to cost half the score
        self.assertEqual(score("act2-fact_qa-03",
                               "水の化学式はH2O、二酸化炭素の化学式はCO2です。"), 1.0)
        # '34' (wrong) inside '340' (key)
        self.assertEqual(score("act2-fact_qa-09",
                               "光は秒速約30万キロメートル、音は秒速約340メートルです。"),
                         1.0)

    def test_subscripts_and_full_width(self):
        self.assertEqual(score("act2-fact_qa-03",
                               "水はH₂O、二酸化炭素はCO₂です。"), 1.0)
        self.assertEqual(score("act2-fact_qa-03",
                               "水はＨ２Ｏ、二酸化炭素はＣＯ２です。"), 1.0)

    def test_thousands_separator_and_units(self):
        self.assertEqual(score("act2-fact_qa-07",
                               "富士山で、標高は約3,776メートルです。"), 1.0)
        self.assertEqual(score("act2-fact_qa-07", "富士山（3776m）です。"), 1.0)

    def test_real_wrong_tokens_still_penalised(self):
        self.assertEqual(score("act2-fact_qa-03",
                               "水はH2O2、二酸化炭素はCOです。"), 0.0)
        self.assertEqual(score("act2-fact_qa-09",
                               "光は秒速3万キロメートル、音は秒速34メートルです。"),
                         0.0)
        self.assertEqual(score("act2-fact_qa-07", "北岳で、標高は3193メートルです。"),
                         0.0)

    def test_number_boundaries(self):
        # '340' must not match inside '1340' or '3400'
        self.assertEqual(score("act2-fact_qa-09", "音は秒速1340メートルです。"), 0.0)
        self.assertEqual(score("act2-fact_qa-09", "音は秒速3400メートルです。"), 0.0)

    def test_rescore_of_committed_pools(self):
        changed = Counter()
        for rel in ("eval/act2_pool.jsonl", "eval/act2_pool_ext.jsonl"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                for line in f:
                    c = rescore(json.loads(line), TASKS)
                    if c["gold_score"] != c["gold_score_recorded"]:
                        changed[c["task_id"]] += 1
        self.assertEqual(dict(changed), {"act2-fact_qa-03": 128,
                                         "act2-fact_qa-07": 128,
                                         "act2-fact_qa-09": 109})


if __name__ == "__main__":
    unittest.main()

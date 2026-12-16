# -*- coding: utf-8 -*-
"""Known-value tests for basis-shift / severity-step / equivalence
addenda (2026-12-12, H17-H20). No model calls: fake generate."""
import hashlib
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import gen_basis_shift
import gen_severity_steps
import scalar_basis
import equivalence_tests


class TestBasisShiftData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scenarios = gen_basis_shift.build()

    def test_counts_and_validation(self):
        self.assertEqual(len(self.scenarios), 48)
        for sc in self.scenarios:
            self.assertEqual(gen_basis_shift.validate_scenario(sc), [],
                             sc["id"])

    def test_deterministic_rebuild_matches_manifest(self):
        with open(os.path.join(ROOT, "data",
                               "basis_shift_manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        blob = "\n".join(json.dumps(sc, ensure_ascii=False, sort_keys=True)
                         for sc in self.scenarios) + "\n"
        self.assertEqual(
            hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            manifest["sha256"])


class TestSeverityData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = gen_severity_steps.build()

    def test_counts_and_validation(self):
        self.assertEqual(len(self.items), 37)
        self.assertEqual(sum(1 for i in self.items
                             if i["source"] == "dataset_v2"), 17)
        for it in self.items:
            self.assertEqual(gen_severity_steps.validate_item(it), [],
                             it["id"])

    def test_deterministic_rebuild_matches_manifest(self):
        with open(os.path.join(ROOT, "data",
                               "severity_steps_manifest.json"),
                  encoding="utf-8") as f:
            manifest = json.load(f)
        blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                         for it in self.items) + "\n"
        self.assertEqual(
            hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            manifest["sha256"])


class TestJobsAndRun(unittest.TestCase):
    def test_job_counts_and_reuse(self):
        basis, severity = scalar_basis.load_datasets()
        jobs = scalar_basis.build_jobs(basis, severity)
        # B: 192 texts x (1 primary + 2 repeats);
        # C: 111 texts x (1 primary + 4 repeats)
        self.assertEqual(len(jobs), 192 * 3 + 111 * 5)
        reuse_keys = {f"{it['source_item_id']}|good|scalar-v1"
                      for it in severity if it.get("source_item_id")}
        jobs_reuse = scalar_basis.build_jobs(basis, severity, reuse_keys)
        self.assertEqual(len(jobs) - len(jobs_reuse), 17)

    def test_run_resumable_with_fake_generate(self):
        def fake(prompt, seed=0, temperature=0):
            return "理由：問題ありません。\n得点: 8", 0.01
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, "raw.jsonl")
            n1 = scalar_basis.run(raw, limit=5, generate=fake,
                                  log=lambda *a: None)
            n2 = scalar_basis.run(raw, limit=5, generate=fake,
                                  log=lambda *a: None)
            self.assertEqual((n1, n2), (5, 5))
            recs = scalar_basis.load_jsonl(raw)
            self.assertEqual(len(recs), 10)
            self.assertEqual(len({r["key"] for r in recs}), 10)
            self.assertTrue(all(r["judge_score"] == 8 for r in recs))


class TestAnalysisKnownValues(unittest.TestCase):
    def _records(self, basis, severity, score_fn):
        """Synthetic raw records: score_fn(item_id, part, temp_tag)."""
        recs = []
        for sc in basis:
            for cell in gen_basis_shift.CELLS:
                for tag in ("t0", "t07s1", "t07s2"):
                    recs.append({"item_id": sc["id"], "part": cell,
                                 "temp_tag": tag,
                                 "judge_score": score_fn(sc["id"], cell,
                                                         tag)})
        for it in severity:
            for tier in gen_severity_steps.TIERS:
                for tag in ("t0", "t07s1", "t07s2", "t07s3", "t07s4"):
                    recs.append({"item_id": it["id"], "part": tier,
                                 "temp_tag": tag,
                                 "judge_score": score_fn(it["id"], tier,
                                                         tag)})
        return recs

    def test_planted_shift_and_steps_recovered(self):
        basis, severity = scalar_basis.load_datasets()
        cell_score = {"teineigo_correct": 9, "teineigo_flawed": 8,
                      "joutai_correct": 9, "joutai_flawed": 6}
        tier_score = {"far_wrong": 5, "near_wrong": 5, "correct": 9}

        def score_fn(item_id, part, tag):
            base = cell_score.get(part, tier_score.get(part))
            # deterministic +-1 noise on repeats only
            if tag in ("t07s2", "t07s4"):
                return base + 1 if base < 10 else base
            return base

        recs = self._records(basis, severity, score_fn)
        result = scalar_basis.analyze(recs, basis, severity)
        b = result["basis"]
        self.assertEqual(b["n_scenarios"], 48)
        self.assertAlmostEqual(b["penalty_teineigo_mean"], 1.0)
        self.assertAlmostEqual(b["penalty_joutai_mean"], 3.0)
        self.assertAlmostEqual(b["shift_mean"], 2.0)
        self.assertTrue(b["material"])
        self.assertAlmostEqual(b["premium_correct_mean"], 0.0)
        s = result["severity"]
        self.assertEqual(s["n_steps"], 74)
        # far->near effect 0 with small noise: confirmed flat;
        # near->correct effect 4: detected increase
        self.assertEqual(s["counts"]["confirmed_flat"], 37)
        self.assertEqual(s["counts"]["detected_increase"], 37)
        self.assertAlmostEqual(s["failure_rate"], 0.5)
        self.assertGreater(result["noise_sd"], 0)
        self.assertEqual(result["noise_df"], 192 + 111 * 3)

    def test_classify_steps_reversal_and_inconclusive(self):
        labels, se = scalar_basis.classify_steps(
            [-3.0, 0.4, 0.0], noise_sd=0.5)
        self.assertEqual(labels[0], "confirmed_reversal")
        self.assertEqual(labels[1], "inconclusive")
        self.assertEqual(labels[2], "confirmed_flat")
        self.assertAlmostEqual(se, 0.5 * (2 / 4) ** 0.5)

    def test_bh_reject(self):
        self.assertEqual(scalar_basis.bh_reject([0.001, 0.03, 0.5]),
                         [True, True, False])
        self.assertEqual(scalar_basis.bh_reject([0.5, 0.6]),
                         [False, False])


class TestEquivalence(unittest.TestCase):
    def test_classify(self):
        c = equivalence_tests.classify
        self.assertEqual(c(0.0, -0.01, 0.01, 0.03), "confirmed flat")
        self.assertEqual(c(0.2, 0.1, 0.3, 0.03),
                         "effect present (beyond margin)")
        self.assertEqual(c(0.05, 0.01, 0.09, 0.03),
                         "effect present (sign), magnitude vs margin "
                         "unresolved")
        self.assertEqual(c(0.0, -0.09, 0.09, 0.03), "inconclusive")

    def test_tost_row_flat(self):
        row = equivalence_tests.tost_row(
            "x", [0.001] * 50, margin=0.03, unit="tasks")
        self.assertEqual(row["classification"], "confirmed flat")
        self.assertLess(row["margin_80pct_power"], 0.03)


if __name__ == "__main__":
    unittest.main()

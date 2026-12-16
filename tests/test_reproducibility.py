# -*- coding: utf-8 -*-
"""Frozen-data idempotence and manifest checks (offline)."""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import dataset
import verify_data


class TestFreezeIdempotent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = dataset.build_dataset()

    def test_same_content_keeps_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("dataset_v2.jsonl", "manifest.json"):
                shutil.copy(os.path.join(ROOT, "data", name), td)
            before = open(os.path.join(td, "manifest.json"), "rb").read()
            m = dataset.freeze(self.items, td)
            after = open(os.path.join(td, "manifest.json"), "rb").read()
            self.assertEqual(before, after)
            self.assertEqual(m["sha256"], json.loads(before)["sha256"])

    def test_changed_content_needs_refreeze(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("dataset_v2.jsonl", "manifest.json"):
                shutil.copy(os.path.join(ROOT, "data", name), td)
            with self.assertRaises(dataset.FrozenMismatch):
                dataset.freeze(self.items[:-1], td)
            m = dataset.freeze(self.items[:-1], td, refreeze=True)
            self.assertEqual(m["n_items"], len(self.items) - 1)

    def test_fresh_directory_writes(self):
        with tempfile.TemporaryDirectory() as td:
            m = dataset.freeze(self.items, td)
            self.assertTrue(os.path.exists(os.path.join(td, "manifest.json")))
            self.assertIn("frozen_at_jst", m)


class TestManifests(unittest.TestCase):
    def test_committed_data_matches_manifests(self):
        self.assertEqual(verify_data.verify(), [])


if __name__ == "__main__":
    unittest.main()

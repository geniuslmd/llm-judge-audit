# -*- coding: utf-8 -*-
"""Check committed data files against the sha256 in their manifests.

Run before any model call (the Colab notebooks do this after cloning)
so that a run cannot silently use different inputs.
Usage: python3 src/verify_data.py    (exit 1 on any mismatch)
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# manifest -> data file it describes
MANIFESTS = {
    "data/manifest.json": "data/dataset_v2.jsonl",
    "data/keigo_ext_manifest.json": "data/keigo_ext_v1.jsonl",
    "data/self_pref_manifest.json": "data/self_pref_v1.jsonl",
    "data/act2_tasks_manifest.json": "data/act2_tasks.jsonl",
    "data/basis_shift_manifest.json": "data/basis_shift_v1.jsonl",
    "data/severity_steps_manifest.json": "data/severity_steps_v1.jsonl",
    "data/keigo_v3_manifest.json": "data/keigo_v3.jsonl",
    "eval/act2_pool_manifest.json": "eval/act2_pool.jsonl",
    "eval/act2_pool_ext_manifest.json": "eval/act2_pool_ext.jsonl",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root=ROOT, manifests=MANIFESTS):
    problems = []
    for man, data in manifests.items():
        mpath, dpath = os.path.join(root, man), os.path.join(root, data)
        if not os.path.exists(mpath):
            continue  # an optional manifest that is absent is skipped
        with open(mpath, encoding="utf-8") as f:
            want = json.load(f)["sha256"]
        if not os.path.exists(dpath):
            problems.append(f"missing {data}")
        elif sha256(dpath) != want:
            problems.append(f"sha256 mismatch {data}")
    return problems


if __name__ == "__main__":
    problems = verify()
    for p in problems:
        print(p)
    print("data verified" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)

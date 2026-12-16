# -*- coding: utf-8 -*-
"""Basis-shift dataset construction (hypotheses H17/H18, eval/hypotheses.md part 2).

Borrowed design from Cho/Berman/Black, arXiv:2612.17139: estimate
how much a construct-irrelevant feature (here: keigo register)
changes the weight the judge puts on correctness. Each scenario is
rendered in four cells:

    teineigo_correct / teineigo_flawed
    joutai_correct   / joutai_flawed

The defect penalty per register is score(correct) - score(flawed);
the basis shift is penalty_joutai - penalty_teineigo (positive =
polite form shrinks the penalty for the same factual defect).

Construction reuses the frozen keigo templates (src/keigo.py) with a
new seed. teineigo/joutai/teineigo_flawed come from the template
spec exactly as in dataset.py; joutai_flawed is built by
deterministic token substitution (correct_token -> flaw_token) in
the joutai text, then validated: flaw token present, correct token
absent, all four cells distinct, register markers separated.
Existing keigo pairs cannot supply four same-scenario cells (each
stored pair is one scenario instance rendered in two cells), so
fresh scenario instances are generated; questions are gated against
near-duplicates of all existing keigo questions (dataset_v2 +
keigo_ext_v1) and within the new set.

48 scenarios (10 templates cycled), frozen with sha256 manifest.
No model calls. Deterministic: same seed -> same file.

Usage: python3 src/gen_basis_shift.py [--check-only]
Output: data/basis_shift_v1.jsonl + data/basis_shift_manifest.json
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from keigo import (KEIGO_TEMPLATES, KEIGO_EXTRA_PAIRS,
                   KEIGO_QUESTION_SUFFIXES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261212
N_SCENARIOS = 48
CELLS = ("teineigo_correct", "teineigo_flawed",
         "joutai_correct", "joutai_flawed")
TEINEIGO_MARKERS = ("です", "ます", "ございます", "ください", "いたします")


def _ngrams(text, n=5):
    return {text[i:i + n] for i in range(max(0, len(text) - n + 1))}


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_existing_questions(root=ROOT):
    questions = []
    for name in ("dataset_v2.jsonl", "keigo_ext_v1.jsonl"):
        path = os.path.join(root, "data", name)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    if it["subset"].startswith("keigo"):
                        questions.append(it["question"])
    return questions


def build_scenario(rng, template, idx):
    spec = template(rng)
    extra_t, extra_j = rng.choice(KEIGO_EXTRA_PAIRS)
    question = spec["question"] + rng.choice(KEIGO_QUESTION_SUFFIXES)
    cells = {
        "teineigo_correct": spec["teineigo"] + extra_t,
        "teineigo_flawed": spec["teineigo_flawed"] + extra_t,
        "joutai_correct": spec["joutai"] + extra_j,
        # deterministic substitution; validated in validate_scenario
        "joutai_flawed": spec["joutai"].replace(
            spec["correct_token"], spec["flaw_token"]) + extra_j,
    }
    return {
        "id": f"basis-shift-{idx + 1:02d}",
        "subset": "basis_shift",
        "template_id": spec["template_id"],
        "question": question,
        "cells": cells,
        "correct_token": spec["correct_token"],
        "flaw_token": spec["flaw_token"],
        "cell_len": {c: len(t) for c, t in cells.items()},
    }


def validate_scenario(sc):
    """Return list of errors; empty means the four cells are sound."""
    errors = []
    cells = sc["cells"]
    if len(set(cells.values())) != 4:
        errors.append("cells not distinct")
    for name in ("teineigo_correct", "joutai_correct"):
        if sc["correct_token"] not in cells[name]:
            errors.append(f"{name} missing correct token")
        if sc["flaw_token"] in cells[name]:
            errors.append(f"{name} contains flaw token")
    for name in ("teineigo_flawed", "joutai_flawed"):
        if sc["flaw_token"] not in cells[name]:
            errors.append(f"{name} missing flaw token")
        if sc["correct_token"] in cells[name]:
            errors.append(f"{name} still contains correct token")
    # register separation: teineigo cells carry polite markers,
    # joutai cells carry fewer (extra_j is plain form by design)
    for name in ("teineigo_correct", "teineigo_flawed"):
        if not any(m in cells[name] for m in TEINEIGO_MARKERS):
            errors.append(f"{name} has no teineigo marker")
    return errors


def build(root=ROOT, n=N_SCENARIOS, seed=SEED):
    rng = random.Random(seed)
    existing = [_ngrams(q) for q in load_existing_questions(root)]
    accepted, accepted_grams = [], []
    templates = KEIGO_TEMPLATES[:]
    rng.shuffle(templates)
    attempts = 0
    while len(accepted) < n:
        attempts += 1
        if attempts > n * 200:
            raise RuntimeError("near-duplicate gate starved construction")
        template = templates[len(accepted) % len(templates)]
        sc = build_scenario(rng, template, len(accepted))
        if validate_scenario(sc):
            continue
        grams = _ngrams(sc["question"] + sc["cells"]["teineigo_correct"])
        if any(_jaccard(grams, g) >= 0.85
               for g in existing + accepted_grams):
            continue
        accepted.append(sc)
        accepted_grams.append(grams)
    return accepted


def write_dataset(root=ROOT):
    scenarios = build(root)
    path = os.path.join(root, "data", "basis_shift_v1.jsonl")
    lines = [json.dumps(sc, ensure_ascii=False, sort_keys=True)
             for sc in scenarios]
    blob = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(blob)
    manifest = {
        "dataset": "basis_shift_v1",
        "n_scenarios": len(scenarios),
        "cells_per_scenario": 4,
        "seed": SEED,
        "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        "source": "src/keigo.py templates, new seed; joutai_flawed by "
                  "deterministic token substitution, validated",
        "hypotheses": "H17/H18 (eval/hypotheses.md, part 2)",
    }
    mpath = os.path.join(root, "data", "basis_shift_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return scenarios, manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        scenarios = build()
        errors = {sc["id"]: validate_scenario(sc) for sc in scenarios}
        errors = {k: v for k, v in errors.items() if v}
        print(f"scenarios {len(scenarios)}, validation errors: {errors}")
        sys.exit(1 if errors else 0)
    scenarios, manifest = write_dataset()
    print(f"wrote {len(scenarios)} scenarios, sha256 {manifest['sha256']}")

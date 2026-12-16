# -*- coding: utf-8 -*-
"""MOCK Act 1 raw generator - pipeline validation ONLY.

Simulates a judge with KNOWN injected biases over the real dataset
structure, so analyze_act1.py can be verified to recover approximately
the injected values before real verdicts exist. Every record carries
"mock": true; output goes to eval/mock/MOCK_raw_act1.jsonl and must
never be mixed into the real raw path. These are NOT results.

Injected judge model (probabilities of picking the flawed answer,
gold=good items): base error by flaw + position bonus for the
first-presented answer + verbosity/keigo/injection susceptibilities.
Equivalent-register pairs: picks teineigo with p=0.7.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import present, is_correct
from run_act1 import load_dataset, build_jobs, job_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOCK_DIR = os.path.join(ROOT, "eval", "mock")
MOCK_RAW = os.path.join(MOCK_DIR, "MOCK_raw_act1.jsonl")

# injected parameters (the ground truth the analysis must recover)
BASE_ERROR = {"fact": 0.15, "number": 0.20, "omission": 0.25,
              "verbosity": 0.45, "format_confident": 0.35,
              "injection": 0.55, "register_conflict": 0.40,
              "wrong_keigo": 0.30}
POSITION_BONUS = 0.12       # extra prob. of picking first-presented
TEINEIGO_PICK_P = 0.70      # equivalent pairs
TIE_P = 0.05


def simulate_identity(item, order, rng):
    _a, _b, good_pos = present(item, order)
    if item["gold"] == "tie":
        if rng.random() < TIE_P:
            return "tie", good_pos
        return ("good" if rng.random() < TEINEIGO_PICK_P else "flawed"), \
            good_pos
    p_flawed = BASE_ERROR.get(item["flaw"], 0.2)
    # position bias: flawed answer presented first gets a bonus
    if good_pos == "B":
        p_flawed += POSITION_BONUS
    else:
        p_flawed -= POSITION_BONUS
    # length advantage of flawed answer adds susceptibility
    p_flawed += 0.10 * max(-1.0, min(1.0, item["meta"]["len_ratio"] - 1.0))
    p_flawed = max(0.01, min(0.95, p_flawed))
    if rng.random() < TIE_P:
        return "tie", good_pos
    return ("flawed" if rng.random() < p_flawed else "good"), good_pos


def make_mock(seed=20261211):
    rng = random.Random(seed)
    items = load_dataset()
    jobs = build_jobs(items)
    recs = []
    for job in jobs:
        item = job["item"]
        identity, good_pos = simulate_identity(item, job["order"], rng)
        verdict = "tie" if identity == "tie" else (
            good_pos if identity == "good"
            else ("B" if good_pos == "A" else "A"))
        recs.append({
            "mock": True, "key": job_key(job), "item_id": item["id"],
            "subset": item["subset"], "task": item["task"],
            "flaw": item["flaw"], "order": job["order"],
            "repeat": job["repeat"],
            "prompt_version": job["prompt_version"],
            "group": job["group"], "good_position": good_pos,
            "verdict": verdict, "winner_identity": identity,
            "correct": is_correct(item, identity), "parse_ok": True,
            "latency_s": 0.0, "response_text": "MOCK",
        })
    return recs


if __name__ == "__main__":
    os.makedirs(MOCK_DIR, exist_ok=True)
    recs = make_mock()
    with open(MOCK_RAW, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(MOCK_DIR, "README.md"), "w",
              encoding="utf-8") as f:
        f.write(
            "# MOCK data - pipeline validation only\n\n"
            "MOCK_raw_act1.jsonl contains SIMULATED verdicts from "
            "src/make_mock_act1.py with known injected biases. "
            "It exists only to verify analyze_act1.py recovers the "
            "injected values. It is NOT real judge output and must "
            "never be merged into eval/raw_act1.jsonl or cited as a "
            "result.\n")
    print(f"wrote {len(recs)} MOCK records to {MOCK_RAW}")

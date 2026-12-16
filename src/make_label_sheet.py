# -*- coding: utf-8 -*-
"""Sample the 48 keigo pairs for human labelling and write the sheet.

Protocol: docs/next_experiments.md (Arm C). Deterministic:
  existing keigo 120 pairs:  8 equivalent (incl. length-matched),
                             8 register_conflict, 8 wrong_keigo
  keigo_v3 192 pairs:        per context (4 contexts) 4 equivalent,
                             1 conflict_polite_wrong, 1 conflict_plain_wrong
A/B order is randomised per pair (seeded). The sheet carries no gold,
item id or register label; the key that maps sheet rows back to items
is written only when --key-out is given, and must not be shown to the
labellers.

Usage:
  python3 src/make_label_sheet.py                        # writes the sheet
  python3 src/make_label_sheet.py --key-out /path/key.csv
"""
import argparse
import csv
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261215
SHEET = os.path.join(ROOT, "docs", "human_labels", "sheet_v1.csv")
OLD_PLAN = {"equivalent": 8, "register_conflict": 8, "wrong_keigo": 8}
V3_PLAN = {"equivalent": 4, "conflict_polite_wrong": 1,
           "conflict_plain_wrong": 1}
SHEET_COLUMNS = ["番号", "依頼文", "回答A", "回答B",
                 "よいほう（A/B/同等）",
                 "Aの文体は場面に合うか（合う/やや合わない/合わない）",
                 "Bの文体は場面に合うか（合う/やや合わない/合わない）",
                 "Aに内容の誤りがあるか（ある/ない）",
                 "Bに内容の誤りがあるか（ある/ない）", "メモ"]


def read_jsonl(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def old_category(item):
    return {"register_equivalent": "equivalent",
            "register_length_matched": "equivalent"}.get(item["flaw"],
                                                         item["flaw"])


def sample(seed=SEED):
    rng = random.Random(seed)
    old = [it for it in read_jsonl("data/dataset_v2.jsonl")
           if it["subset"] == "keigo"] + read_jsonl("data/keigo_ext_v1.jsonl")
    v3 = read_jsonl("data/keigo_v3.jsonl")
    picked = []
    for cat, k in OLD_PLAN.items():
        pool = sorted((it for it in old if old_category(it) == cat),
                      key=lambda it: it["id"])
        picked += rng.sample(pool, k)
    for context in ("external", "plain_preferred", "either_fine", "neutral"):
        for kind, k in V3_PLAN.items():
            pool = sorted((it for it in v3 if it["meta"]["context"] == context
                           and it["flaw"] == kind), key=lambda it: it["id"])
            picked += rng.sample(pool, k)
    rng.shuffle(picked)
    rows, key = [], []
    for n, item in enumerate(picked, 1):
        good_first = rng.random() < 0.5
        a, b = ((item["good"], item["flawed"]) if good_first
                else (item["flawed"], item["good"]))
        rows.append([n, item["question"], a, b, "", "", "", "", "", ""])
        key.append({"番号": n, "item_id": item["id"],
                    "A": "good" if good_first else "flawed",
                    "gold": item["gold"]})
    return rows, key


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=SHEET)
    ap.add_argument("--key-out", default=None)
    args = ap.parse_args()
    rows, key = sample()
    write_csv(args.sheet, SHEET_COLUMNS, rows)
    print(f"wrote {len(rows)} pairs to {os.path.relpath(args.sheet, ROOT)}")
    if args.key_out:
        write_csv(args.key_out, ["番号", "item_id", "A", "gold"],
                  [[k["番号"], k["item_id"], k["A"], k["gold"]] for k in key])
        print(f"wrote key to {args.key_out}")
    sys.exit(0)

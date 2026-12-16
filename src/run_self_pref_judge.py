# -*- coding: utf-8 -*-
"""Judge the self-preference subset (hypothesis H3).

Moved here from colab/act2_colab.ipynb; the logic is unchanged. Each
item of data/self_pref_v1.jsonl (built by src/gen_self_pref.py) is
judged with the frozen prompt v1 in both orders, repeats 0-2.

The committed data/self_pref_v1.jsonl (sha256 in its manifest) was
written before gen_self_pref.py recorded base_good_position. The raw
judgments show the presentation that was used: the gold answer is in
position A for the 1st, 3rd, ... item and B for the 2nd, 4th, ...
(the rule gen_self_pref.py now writes). with_positions() restores it
without changing the data file.

Resumable: append-only JSONL, completed keys (id|order|rN|v1) skipped.
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).

Usage: python3 src/run_self_pref_judge.py [--limit N]
Output: eval/self_pref_judgments.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import judge_item
from gen_self_pref import preflight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def with_positions(items):
    out = []
    for i, it in enumerate(items):
        it = dict(it, meta=dict(it["meta"]))
        it["meta"].setdefault("base_good_position", "A" if i % 2 == 0 else "B")
        out.append(it)
    return out


def run(raw_path, items=None, generate=None, limit=None, log=print):
    if items is None:
        with open(os.path.join(ROOT, "data", "self_pref_v1.jsonl"),
                  encoding="utf-8") as f:
            items = [json.loads(l) for l in f if l.strip()]
    items = with_positions(items)
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as f:
            done = {json.loads(l)["key"] for l in f if l.strip()}
    jobs = [(it, o, r) for r in range(3) for it in items
            for o in ("base", "swapped")
            if f"{it['id']}|{o}|r{r}|v1" not in done]
    if limit is not None:
        jobs = jobs[:limit]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for item, order, repeat in jobs:
            rec = judge_item(item, order, repeat, "v1", generate=generate)
            rec["key"] = f"{item['id']}|{order}|r{repeat}|v1"
            rec["group"] = "self_pref"
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n += 1
            if n % 20 == 0:
                log(f"{n} {rec['key']} parse_ok={rec['parse_ok']}")
    log(f"judged {n}, items {len(items)}")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "self_pref_judgments.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason})")
    if not ok:
        sys.exit(2)
    run(args.raw, limit=args.limit)

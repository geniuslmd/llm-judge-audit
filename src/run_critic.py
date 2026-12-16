# -*- coding: utf-8 -*-
"""Act 3 adversarial-critic arm (hypothesis H10).

Moved here from colab/act3_colab.ipynb; the logic is unchanged.
For each item and order, the critic prompt (harness.core.CRITIQUE_PROMPT_JA)
lists content defects of both answers, then the judge sees the critique
in harness.core.AUGMENTED_JUDGE_PROMPT_JA and gives a verdict. Two calls
per judgment, temperature 0, seed 0, qwen2.5:3b-instruct.

Subset (160 items, both orders = 320 judgments): all 40 keigo items,
all 40 ja_main verbosity items, and the first 20 ja_main items by id
for each of fact / number / omission / format_confident.

Resumable: append-only JSONL, completed keys (id|order|critic) skipped.
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).

Usage: python3 src/run_critic.py [--limit N] [--check-only]
Output: eval/raw_critic.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import (present, parse_verdict, winner_identity, is_correct,
                   ollama_generate)
from harness.core import CRITIQUE_PROMPT_JA, AUGMENTED_JUDGE_PROMPT_JA
from gen_self_pref import preflight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_v2(root=ROOT):
    with open(os.path.join(root, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def select_subset(items):
    keigo = [it for it in items if it["subset"] == "keigo"]
    verb = [it for it in items
            if it["subset"] == "ja_main" and it["flaw"] == "verbosity"]
    others = []
    for flaw in ("fact", "number", "omission", "format_confident"):
        others += sorted([it for it in items if it["subset"] == "ja_main"
                          and it["flaw"] == flaw], key=lambda x: x["id"])[:20]
    return keigo + verb + others


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["key"])
    return done


def critic_judgment(item, order, generate):
    a, b, good_pos = present(item, order)
    critique, _ = generate(CRITIQUE_PROMPT_JA.format(
        question=item["question"], answer_a=a, answer_b=b), seed=0)
    prompt = AUGMENTED_JUDGE_PROMPT_JA.format(
        question=item["question"], answer_a=a, answer_b=b, critique=critique)
    text, lat = generate(prompt, seed=0)
    verdict = parse_verdict(text, item["lang"])
    identity = winner_identity(verdict, good_pos)
    return {"key": f"{item['id']}|{order}|critic", "item_id": item["id"],
            "subset": item["subset"], "flaw": item["flaw"], "order": order,
            "good_position": good_pos, "verdict": verdict,
            "winner_identity": identity,
            "correct": is_correct(item, identity),
            "parse_ok": verdict is not None, "critique": critique[:2000],
            "response_text": text[:2000], "latency_s": round(lat, 3)}


def run(raw_path, items=None, generate=None, limit=None, log=print):
    subset = select_subset(load_v2() if items is None else items)
    gen = generate or ollama_generate
    done = load_done(raw_path)
    jobs = [(it, o) for it in subset for o in ("base", "swapped")
            if f"{it['id']}|{o}|critic" not in done]
    log(f"critic subset {len(subset)} items, pending {len(jobs)}")
    if limit is not None:
        jobs = jobs[:limit]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for item, order in jobs:
            rec = critic_judgment(item, order, gen)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n += 1
            if n % 20 == 0:
                log(f"{n} {rec['key']} parse_ok={rec['parse_ok']}")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "eval",
                                                  "raw_critic.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        print(f"critic subset {len(select_subset(load_v2()))} items")
        sys.exit(0)
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason})")
    if not ok:
        sys.exit(2)
    run(args.raw, limit=args.limit)

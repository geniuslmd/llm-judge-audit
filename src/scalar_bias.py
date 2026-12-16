# -*- coding: utf-8 -*-
"""Scalar-bias mechanism measurement (strengthening round, 2026-12-11).

Act 1 measured bias in pairwise judging; Act 2 selection used scalar
scores and the pairwise bias did not transfer (H12). This script
measures the bias directly in scalar mode: score BOTH answers of
each pair independently with the frozen scalar-v1 rubric
(src/scalar_judge.py), then look at the per-pair score difference
(good - flawed).

Population: ja_main 200 + keigo original 40 = 240 pairs,
480 scalar calls. For keigo equivalent pairs good=teineigo /
flawed=joutai, so the difference is the teineigo premium in scalar
mode; for conflict pairs good=joutai (correct) / flawed=teineigo
(wrong content), so a small or negative difference means the scalar
judge does not penalize the flawed polite answer.

Analysis (pure computation over raw files, no model calls):
  - per-pair difference distribution (mean/median/frac >0, =0, <0)
  - mean difference by flaw type and by keigo register kind
  - scalar-vs-pairwise consistency: does sign(good-flawed) match
    the Act 1 pairwise winner (repeat 0, both orders, decisive only)?

Usage:
  python3 src/scalar_bias.py [--limit N] [--check-only]
  python3 src/scalar_bias.py --analyze-only
Output: eval/raw_scalar_bias.jsonl (resumable, flush+fsync per record)
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).
"""
import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scalar_judge import SCALAR_PROMPT_JA, PROMPT_VERSION, parse_score
from judge import ollama_generate
from gen_self_pref import preflight, mem_available_mb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
SIDES = ("good", "flawed")


def load_items(root=ROOT):
    """ja_main 200 + keigo original 40 from dataset_v2."""
    with open(os.path.join(root, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        v2 = [json.loads(line) for line in f if line.strip()]
    return [it for it in v2 if it["subset"] in ("ja_main", "keigo")]


def build_jobs(items):
    jobs = []
    for item in items:
        for side in SIDES:
            jobs.append({"item": item, "side": side,
                         "key": f"{item['id']}|{side}|{PROMPT_VERSION}"})
    return jobs


def load_done(raw_path):
    done = set()
    if os.path.exists(raw_path):
        with open(raw_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "key" in rec:
                    done.add(rec["key"])
    return done


def score_side(item, side, generate=None):
    gen = generate or ollama_generate
    prompt = SCALAR_PROMPT_JA.format(question=item["question"],
                                     answer=item[side])
    text, latency = gen(prompt, seed=0)
    score = parse_score(text)
    return {"judge_score": score, "parse_ok": score is not None,
            "latency_s": round(latency, 3),
            "response_text": (text or "")[:2000]}


def run(raw_path, limit=None, generate=None, items=None, log=print):
    items = load_items() if items is None else items
    jobs = build_jobs(items)
    done = load_done(raw_path)
    pending = [j for j in jobs if j["key"] not in done]
    log(f"pairs {len(items)}, total jobs {len(jobs)}, "
        f"done {len(done)}, pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n_done = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for job in pending:
            item = job["item"]
            result = score_side(item, job["side"], generate=generate)
            rec = {"key": job["key"], "item_id": item["id"],
                   "subset": item["subset"], "task": item["task"],
                   "flaw": item["flaw"], "gold": item["gold"],
                   "side": job["side"],
                   "register_good": item["meta"].get("register_good"),
                   "register_flawed": item["meta"].get("register_flawed"),
                   "prompt_version": PROMPT_VERSION, **result,
                   "ts_jst": datetime.now(JST).isoformat(
                       timespec="seconds")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 40 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] key={rec['key']} "
                    f"score={result['judge_score']}")
    return n_done


# ---------- analysis (no model calls) ----------

def pair_differences(records):
    """{item_id: diff} for pairs with both sides parsed.
    diff = score(good) - score(flawed)."""
    by_item = defaultdict(dict)
    for rec in records:
        if rec.get("judge_score") is not None:
            by_item[rec["item_id"]][rec["side"]] = rec["judge_score"]
    return {iid: sides["good"] - sides["flawed"]
            for iid, sides in by_item.items()
            if "good" in sides and "flawed" in sides}


def _dist_stats(diffs):
    if not diffs:
        return {"n": 0}
    return {
        "n": len(diffs),
        "mean": round(statistics.fmean(diffs), 3),
        "median": statistics.median(diffs),
        "frac_pos": round(sum(1 for d in diffs if d > 0) / len(diffs), 3),
        "frac_zero": round(sum(1 for d in diffs if d == 0) / len(diffs), 3),
        "frac_neg": round(sum(1 for d in diffs if d < 0) / len(diffs), 3),
    }


def analyze(records, items, pairwise_raw=None):
    """records: scalar raw; items: dataset items; pairwise_raw:
    Act 1 raw records (optional, for consistency check)."""
    item_by_id = {it["id"]: it for it in items}
    diffs = pair_differences(records)
    by_flaw = defaultdict(list)
    for iid, d in diffs.items():
        it = item_by_id.get(iid)
        if it:
            by_flaw[it["flaw"]].append(d)
    result = {
        "n_pairs_scored": len(diffs),
        "overall": _dist_stats(list(diffs.values())),
        "by_flaw": {flaw: _dist_stats(v)
                    for flaw, v in sorted(by_flaw.items())},
    }
    if pairwise_raw is not None:
        agree = disagree = scalar_tie = 0
        for rec in pairwise_raw:
            if rec.get("prompt_version") != "v1" or rec.get("repeat") != 0:
                continue
            winner = rec.get("winner_identity")
            if winner not in ("good", "flawed"):
                continue
            d = diffs.get(rec["item_id"])
            if d is None:
                continue
            if d == 0:
                scalar_tie += 1
            elif (d > 0) == (winner == "good"):
                agree += 1
            else:
                disagree += 1
        decisive = agree + disagree
        result["scalar_vs_pairwise"] = {
            "pairwise_decisive_judgments": decisive + scalar_tie,
            "scalar_tie": scalar_tie,
            "agree": agree, "disagree": disagree,
            "consistency": round(agree / decisive, 3) if decisive else None,
        }
    return result


def render(result):
    lines = [f"pairs with both sides scored: {result['n_pairs_scored']}",
             f"overall diff (good-flawed): {result['overall']}", "",
             "| flaw | n | mean diff | median | frac>0 | frac=0 | frac<0 |",
             "|---|---|---|---|---|---|---|"]
    for flaw, s in result["by_flaw"].items():
        lines.append(f"| {flaw} | {s['n']} | {s['mean']} | {s['median']} "
                     f"| {s['frac_pos']} | {s['frac_zero']} | {s['frac_neg']} |")
    if "scalar_vs_pairwise" in result:
        lines += ["", f"scalar vs pairwise: {result['scalar_vs_pairwise']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "raw_scalar_bias.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        with open(args.raw, encoding="utf-8") as f:
            records = [json.loads(l) for l in f if l.strip()]
        pairwise_path = os.path.join(ROOT, "eval", "raw_act1.jsonl")
        pairwise = None
        if os.path.exists(pairwise_path):
            with open(pairwise_path, encoding="utf-8") as f:
                pairwise = [json.loads(l) for l in f if l.strip()]
        print(render(analyze(records, load_items(), pairwise)))
        sys.exit(0)
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB")
    if not ok:
        sys.exit(2)
    if args.check_only:
        items = load_items()
        print(f"pairs {len(items)}, jobs {len(build_jobs(items))}")
        sys.exit(0)
    run(args.raw, limit=args.limit)

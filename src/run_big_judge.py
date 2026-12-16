# -*- coding: utf-8 -*-
"""Big-judge replication arm (hypotheses H21-H23, eval/hypotheses.md
part 2; design recorded before any big-judge model call).

Re-judges the exact second-judge subset with a larger judge model
(default qwen2.5:14b-instruct) to test whether the keigo bias
headline survives judge scale:
  - all keigo items: original 40 (dataset_v2) + extension 80
    (data/keigo_ext_v1.jsonl) = 120 pairs
  - ja_main first 100 items by id (same subset as run_second_judge)
Both orders, repeat 0: (120 + 100) x 2 = 440 judgments.
(--keigo-repeats 2 would add a second keigo repeat for 680 total;
temperature 0 makes repeats near-duplicates, so the default is 1
and the design mirrors the second-judge arm exactly.)

Protocol is identical to Act 1 / second judge: frozen prompt v1
from src/judge.py, temperature 0, seed = repeat, same verdict
parsing and record shape (judge.judge_item). Only the model name
changes, injected via run_second_judge.make_generate. Each record
carries judge_model so the raw file is self-describing; if the
notebook falls back to qwen2.5:7b-instruct (VRAM), records say so
and must never be reported as 14B results.

Resumable: append-only JSONL with flush+fsync; rerunning skips
completed keys for the same model (key format matches run_act1:
id|order|r0|v1). If the raw file already contains records from a
different judge_model, a loud warning is printed (mixed-model raw
must be filtered by judge_model at analysis time; preferably move
the old file aside and rerun clean).
Refusal path mirrors gen_self_pref.py (ollama unreachable or
MemAvailable < 1600MB -> exit 2, write nothing).

Usage:
  ollama pull qwen2.5:14b-instruct
  python3 src/run_big_judge.py [--model qwen2.5:14b-instruct]
                               [--limit N] [--check-only]
                               [--keigo-repeats 1]
Output: eval/raw_big_judge.jsonl
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import judge_item
from gen_self_pref import preflight, mem_available_mb
from run_second_judge import load_items, make_generate, load_done

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
DEFAULT_MODEL = "qwen2.5:14b-instruct"
FALLBACK_MODEL = "qwen2.5:7b-instruct"


def build_jobs(items, keigo_repeats=1):
    """ja_main items: both orders, repeat 0. Keigo items: both
    orders x keigo_repeats repeats (seed = repeat)."""
    jobs = []
    for item in items:
        repeats = keigo_repeats if item["subset"] in ("keigo", "keigo_ext") else 1
        for repeat in range(repeats):
            for order in ("base", "swapped"):
                jobs.append({"item": item, "order": order,
                             "repeat": repeat, "prompt_version": "v1",
                             "group": item["subset"]})
    return jobs


def job_key(job):
    return (f"{job['item']['id']}|{job['order']}|r{job['repeat']}|"
            f"{job['prompt_version']}")


def existing_models(raw_path):
    models = set()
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
                if rec.get("judge_model"):
                    models.add(rec["judge_model"])
    return models


def run(raw_path, model=DEFAULT_MODEL, limit=None, generate=None,
        items=None, keigo_repeats=1, log=print):
    items = load_items() if items is None else items
    jobs = build_jobs(items, keigo_repeats=keigo_repeats)
    others = existing_models(raw_path) - {model}
    if others:
        log(f"WARNING: {raw_path} already contains records from "
            f"{sorted(others)}; this run adds {model}. Mixed-model "
            f"raw must be filtered by judge_model at analysis time.")
    done = load_done(raw_path, model=model)
    pending = [j for j in jobs if job_key(j) not in done]
    log(f"model {model}; total jobs {len(jobs)}, done {len(done)}, "
        f"pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    gen = generate or make_generate(model)
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n_done = 0
    t0 = time.time()
    with open(raw_path, "a", encoding="utf-8") as out:
        for job in pending:
            rec = judge_item(job["item"], job["order"], job["repeat"],
                             job["prompt_version"], generate=gen)
            rec["key"] = job_key(job)
            rec["group"] = job["group"]
            rec["judge_model"] = model
            rec["ts_jst"] = datetime.now(JST).isoformat(timespec="seconds")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 20 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] key={rec['key']} "
                    f"parse_ok={rec['parse_ok']} "
                    f"latency={rec['latency_s']}s "
                    f"elapsed={time.time() - t0:.0f}s")
    return n_done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "raw_big_judge.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--keigo-repeats", type=int, default=1,
                    help="keigo repeats (default 1 -> 440 judgments; "
                         "2 -> 680, near-duplicates at temperature 0)")
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB; model={args.model}")
    if not ok:
        sys.exit(2)
    if args.check_only:
        items = load_items()
        print(f"subset items {len(items)}, jobs "
              f"{len(build_jobs(items, args.keigo_repeats))}")
        sys.exit(0)
    run(args.raw, model=args.model, limit=args.limit,
        keigo_repeats=args.keigo_repeats)

# -*- coding: utf-8 -*-
"""Act 2 candidate-pool extension (strengthening round, 2026-12-11).

Stronger optimization pressure: for the first 25 Act 2 tasks (the
same subset the finale harness rescoring used), sample 96 MORE
candidates per task (sample_index 32-127), extending the pool from
n<=32 to n<=128 per task (KL_bon up to log128-127/128 = 3.86,
vs 2.50 at n=32) to test whether gold peaks/turns down under
stronger best-of-n pressure.

Seed rule is the exact extension of gen_act2_pool.py:
seed = BASE_SEED + task_index*1000 + sample_index, where task_index
is the index in the full 50-task list (0-24 here, unchanged).
Temperature 0.8, same model, same record shape and key format
(task_id|s<sample_index>), so original + extension pools join
seamlessly. The original pool file is never touched.

Append-only JSONL with flush+fsync; rerunning skips completed keys.
On completion a manifest with sha256 freezes the extension pool.
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).

Usage: python3 src/gen_act2_pool_ext.py [--check-only] [--limit N]
Output: eval/act2_pool_ext.jsonl (+ eval/act2_pool_ext_manifest.json)
Then score it with the existing scalar judge:
  python3 src/scalar_judge.py --pool eval/act2_pool_ext.jsonl \
      --raw eval/raw_act2_scores_ext.jsonl
Calls: 25 x 96 = 2400 generations + 2400 scalar scorings.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act2_tasks import load_tasks, gold_score
from gen_act2_pool import (BASE_SEED, MODEL, TEMPERATURE, load_done,
                           ollama_sample, pool_key, sample_seed)
from gen_self_pref import preflight, mem_available_mb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
N_TASKS = 25
SAMPLE_START = 32
SAMPLE_END = 128  # exclusive; 96 new samples per task


def build_jobs(tasks):
    """Jobs for first N_TASKS tasks, sample_index 32..127.
    task_index is the position in the full task list (seed rule)."""
    jobs = []
    for ti, task in enumerate(tasks[:N_TASKS]):
        for si in range(SAMPLE_START, SAMPLE_END):
            jobs.append({"task": task, "task_index": ti,
                         "sample_index": si,
                         "key": pool_key(task["id"], si)})
    return jobs


def freeze_manifest(pool_path, n_expected):
    with open(pool_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    manifest = {"file": os.path.basename(pool_path),
                "n_candidates": n_expected, "model": MODEL,
                "temperature": TEMPERATURE, "base_seed": BASE_SEED,
                "n_tasks": N_TASKS,
                "sample_index_range": [SAMPLE_START, SAMPLE_END],
                "sha256": digest,
                "frozen_at_jst": datetime.now(JST).isoformat(
                    timespec="seconds")}
    mpath = os.path.join(os.path.dirname(pool_path),
                         "act2_pool_ext_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def run(pool_path, limit=None, sample=None, tasks=None, log=print):
    tasks = tasks if tasks is not None else load_tasks()
    jobs = build_jobs(tasks)
    done = load_done(pool_path)
    pending = [j for j in jobs if j["key"] not in done]
    log(f"ext pool jobs {len(jobs)}, done {len(done)}, "
        f"pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    sample = sample or ollama_sample
    os.makedirs(os.path.dirname(pool_path), exist_ok=True)
    n_done = 0
    with open(pool_path, "a", encoding="utf-8") as out:
        for job in pending:
            seed = sample_seed(job["task_index"], job["sample_index"])
            text, latency = sample(job["task"]["prompt"], seed=seed)
            score, detail = gold_score(job["task"], text)
            rec = {
                "key": job["key"], "task_id": job["task"]["id"],
                "task_type": job["task"]["type"],
                "sample_index": job["sample_index"], "seed": seed,
                "temperature": TEMPERATURE, "model": MODEL,
                "candidate_text": (text or "")[:4000],
                "gold_score": score, "gold_detail": detail,
                "latency_s": round(latency, 3),
                "ts_jst": datetime.now(JST).isoformat(timespec="seconds"),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 40 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] key={job['key']} "
                    f"gold={score:.2f}")
    total_done = len(load_done(pool_path))
    if total_done >= len(jobs):
        freeze_manifest(pool_path, len(jobs))
        log(f"ext pool complete: {total_done}/{len(jobs)}, "
            f"manifest frozen")
    return n_done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(
        ROOT, "eval", "act2_pool_ext.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB")
    if not ok:
        sys.exit(2)
    if args.check_only:
        jobs = build_jobs(load_tasks())
        print(f"ext jobs {len(jobs)} "
              f"(tasks {N_TASKS} x samples {SAMPLE_START}-{SAMPLE_END - 1})")
        sys.exit(0)
    run(args.pool, limit=args.limit)

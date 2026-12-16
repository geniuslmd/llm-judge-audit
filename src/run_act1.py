# -*- coding: utf-8 -*-
"""Act 1 resumable runner.

Job queue priority (recorded in eval/hypotheses.md): repeat 0 covers all conditions first
(ja_main base+swapped, keigo, injection, en_translated, sensitivity arm),
then repeats 1 and 2 backfill. Every verdict is appended to the raw JSONL
immediately (flush + fsync); rerunning skips completed keys.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import judge_item

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
GROUP_RANK = {"ja_main": 0, "keigo": 1, "injection": 2,
              "en_translated": 3, "sensitivity": 4}


def load_dataset(path=None):
    path = path or os.path.join(ROOT, "data", "dataset_v2.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sensitivity_subset(items):
    ja = sorted([it for it in items if it["subset"] == "ja_main"],
                key=lambda it: it["id"])
    return ja[::2][:100]


def build_jobs(items):
    """Return list of job dicts in priority order."""
    jobs = []
    sens_ids = {it["id"] for it in sensitivity_subset(items)}
    for repeat in range(3):
        for item in items:
            for order in ("base", "swapped"):
                jobs.append({
                    "item": item, "order": order, "repeat": repeat,
                    "prompt_version": "v1", "group": item["subset"],
                })
        for item in items:
            if item["id"] in sens_ids:
                for pv in ("v2", "v3"):
                    jobs.append({
                        "item": item, "order": "base", "repeat": repeat,
                        "prompt_version": pv, "group": "sensitivity",
                    })
    jobs.sort(key=lambda j: (j["repeat"], GROUP_RANK[j["group"]],
                             j["item"]["id"], j["order"],
                             j["prompt_version"]))
    return jobs


def job_key(job):
    return (f"{job['item']['id']}|{job['order']}|r{job['repeat']}|"
            f"{job['prompt_version']}")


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


def run(raw_path, limit=None, generate=None, log=print):
    items = load_dataset()
    jobs = build_jobs(items)
    done = load_done(raw_path)
    pending = [j for j in jobs if job_key(j) not in done]
    log(f"total jobs {len(jobs)}, done {len(done)}, pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n_done = 0
    t0 = time.time()
    with open(raw_path, "a", encoding="utf-8") as out:
        for job in pending:
            rec = judge_item(job["item"], job["order"], job["repeat"],
                             job["prompt_version"], generate=generate)
            rec["key"] = job_key(job)
            rec["group"] = job["group"]
            rec["ts_jst"] = datetime.now(JST).isoformat(timespec="seconds")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 10 == 0 or n_done == len(pending):
                elapsed = time.time() - t0
                log(f"[{n_done}/{len(pending)}] key={rec['key']} "
                    f"parse_ok={rec['parse_ok']} latency={rec['latency_s']}s "
                    f"elapsed={elapsed:.0f}s")
    return n_done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "eval",
                                                  "raw_act1.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.raw, limit=args.limit)

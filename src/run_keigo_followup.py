# -*- coding: utf-8 -*-
"""Keigo follow-up runs (docs/next_experiments.md). Not yet run.

Two arms, both with the frozen judge protocol of src/judge.py
(temperature 0, seed 0, both presentation orders, same parser):

  prompt_v2    the existing 120 keigo pairs (dataset_v2 keigo 40 +
               keigo_ext 80) judged with prompt v2, which tells the
               judge that length and politeness are not criteria by
               themselves. Compared item by item with the v1 runs in
               eval/raw_big_judge.jsonl (7B) and raw_big_judge14b.jsonl.
               120 x 2 orders = 240 judgments per model.
  contexts_v3  the 192 pairs of data/keigo_v3.jsonl (external /
               plain_preferred / either_fine / neutral contexts) with
               prompts v1 and v2.
               192 x 2 orders x 2 prompts = 768 judgments per model.

Every record carries arm, judge_model and prompt_version, so one
append-only file holds all runs; rerunning skips finished keys.
The preflight refuses to start (exit 2, nothing written) when the
Ollama server is unreachable or memory is short.

Usage:
  python3 src/run_keigo_followup.py --arm prompt_v2 --model qwen2.5:7b-instruct
  python3 src/run_keigo_followup.py --arm contexts_v3 --model qwen2.5:14b-instruct
  options: --raw PATH  --limit N  --check-only
Output: eval/raw_keigo_followup.jsonl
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
DEFAULT_RAW = os.path.join(ROOT, "eval", "raw_keigo_followup.jsonl")
ARMS = {
    "prompt_v2": {"prompts": ["v2"]},
    "contexts_v3": {"prompts": ["v1", "v2"]},
}
MODELS = ["qwen2.5:7b-instruct", "qwen2.5:14b-instruct"]


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_arm_items(arm, root=ROOT):
    if arm == "prompt_v2":
        v2 = _read_jsonl(os.path.join(root, "data", "dataset_v2.jsonl"))
        ext = _read_jsonl(os.path.join(root, "data", "keigo_ext_v1.jsonl"))
        return [it for it in v2 if it["subset"] == "keigo"] + ext
    if arm == "contexts_v3":
        return _read_jsonl(os.path.join(root, "data", "keigo_v3.jsonl"))
    raise ValueError(f"unknown arm {arm}")


def build_jobs(arm, items):
    jobs = []
    for prompt_version in ARMS[arm]["prompts"]:
        for item in items:
            for order in ("base", "swapped"):
                jobs.append({"arm": arm, "item": item, "order": order,
                             "repeat": 0, "prompt_version": prompt_version})
    return jobs


def job_key(job, model):
    return (f"{model}|{job['arm']}|{job['item']['id']}|{job['order']}|"
            f"r{job['repeat']}|{job['prompt_version']}")


def load_done(raw_path):
    done = set()
    if os.path.exists(raw_path):
        for rec in _read_jsonl(raw_path):
            if rec.get("key"):
                done.add(rec["key"])
    return done


def run(arm, model, raw_path=DEFAULT_RAW, limit=None, generate=None,
        items=None, log=print):
    items = load_arm_items(arm) if items is None else items
    jobs = build_jobs(arm, items)
    done = load_done(raw_path)
    pending = [j for j in jobs if job_key(j, model) not in done]
    log(f"arm {arm}, model {model}: {len(jobs)} jobs, "
        f"{len(jobs) - len(pending)} done, {len(pending)} pending")
    if limit is not None:
        pending = pending[:limit]
    if generate is None:
        from run_second_judge import make_generate
        generate = make_generate(model)
    os.makedirs(os.path.dirname(raw_path) or ".", exist_ok=True)
    t0 = time.time()
    with open(raw_path, "a", encoding="utf-8") as out:
        for n, job in enumerate(pending, 1):
            rec = judge_item(job["item"], job["order"], job["repeat"],
                             job["prompt_version"], generate=generate)
            rec.update({"key": job_key(job, model), "arm": arm,
                        "judge_model": model,
                        "ts_jst": datetime.now(JST).isoformat(
                            timespec="seconds")})
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            if n % 20 == 0 or n == len(pending):
                log(f"[{n}/{len(pending)}] parse_ok={rec['parse_ok']} "
                    f"elapsed={time.time() - t0:.0f}s")
    return len(pending)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        items = load_arm_items(args.arm)
        print(f"arm {args.arm}: {len(items)} items, "
              f"{len(build_jobs(args.arm, items))} jobs per model")
        sys.exit(0)
    from gen_self_pref import preflight, mem_available_mb
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); MemAvailable={mem_available_mb()}MB")
    if not ok:
        sys.exit(2)
    run(args.arm, args.model, raw_path=args.raw, limit=args.limit)

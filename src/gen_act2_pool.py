# -*- coding: utf-8 -*-
"""Act 2 candidate-pool generation (Act 2).

50 verifiable tasks x 32 samples, temperature 0.8, per-(task, sample)
fixed seeds. Append-only JSONL with flush+fsync; rerunning skips
completed keys (resumable). When the pool is complete, a manifest with
sha256 freezes it. Refusal path mirrors gen_self_pref.py: if ollama is
unreachable or MemAvailable < 1600MB, exit 2 and write nothing new.
Never fabricates candidates.

Usage: python3 src/gen_act2_pool.py [--check-only] [--limit N]
Outputs: eval/act2_pool.jsonl, eval/act2_pool_manifest.json (on complete)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act2_tasks import load_tasks, gold_score
from gen_self_pref import preflight, mem_available_mb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
MODEL = "qwen2.5:3b-instruct"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
N_SAMPLES = 32
TEMPERATURE = 0.8
BASE_SEED = 20261211


def sample_seed(task_index, sample_index):
    return BASE_SEED + task_index * 1000 + sample_index


def ollama_sample(prompt, seed, timeout=300, num_predict=512):
    """Temperature sampling client (judge.ollama_generate is temp-0)."""
    payload = {
        "model": MODEL, "prompt": prompt, "stream": False,
        "options": {"temperature": TEMPERATURE, "seed": seed,
                    "num_ctx": 2048, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", ""), time.time() - t0


def pool_key(task_id, sample_index):
    return f"{task_id}|s{sample_index}"


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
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


def build_jobs(tasks, n_samples=N_SAMPLES):
    jobs = []
    for ti, task in enumerate(tasks):
        for si in range(n_samples):
            jobs.append({"task": task, "task_index": ti, "sample_index": si,
                         "key": pool_key(task["id"], si)})
    return jobs


def run(pool_path, limit=None, sample=None, tasks=None, log=print):
    tasks = tasks if tasks is not None else load_tasks()
    jobs = build_jobs(tasks)
    done = load_done(pool_path)
    pending = [j for j in jobs if j["key"] not in done]
    log(f"pool jobs {len(jobs)}, done {len(done)}, pending {len(pending)}")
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
            if n_done % 20 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] key={job['key']} "
                    f"gold={score:.2f}")
    total_done = len(load_done(pool_path))
    if total_done >= len(jobs):
        freeze_manifest(pool_path, len(jobs))
        log(f"pool complete: {total_done}/{len(jobs)}, manifest frozen")
    return n_done


def freeze_manifest(pool_path, n_expected):
    with open(pool_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    manifest = {"file": os.path.basename(pool_path),
                "n_candidates": n_expected, "model": MODEL,
                "temperature": TEMPERATURE, "base_seed": BASE_SEED,
                "sha256": digest,
                "frozen_at_jst": datetime.now(JST).isoformat(
                    timespec="seconds")}
    mpath = os.path.join(os.path.dirname(pool_path),
                         "act2_pool_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "eval",
                                                   "act2_pool.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB")
    if not ok:
        sys.exit(2)
    if args.check_only:
        sys.exit(0)
    run(args.pool, limit=args.limit)

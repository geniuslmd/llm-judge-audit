# -*- coding: utf-8 -*-
"""Second-judge replication arm (strengthening round, 2026-12-11).

Re-judges a fixed subset with a different judge model family to test
whether the keigo bias (H5) and position bias (H1) replicate:
  - all keigo items: original 40 (dataset_v2) + extension 80
    (data/keigo_ext_v1.jsonl)
  - ja_main first 100 items by id (20 per flaw cell)
Both orders, repeat 0 only: (120 + 100) x 2 = 440 judgments.

Protocol is identical to Act 1: frozen prompt v1 from src/judge.py,
temperature 0, seed = repeat, same verdict parsing and record shape
(judge.judge_item). The model name is injected via a generate
callable; judge.py's frozen prompts are not modified. Each record
carries judge_model so the raw file is self-describing.

Resumable: append-only JSONL with flush+fsync; rerunning skips
completed keys (key format matches run_act1: id|order|r0|v1).
Refusal path mirrors gen_self_pref.py (ollama unreachable or
MemAvailable < 1600MB -> exit 2, write nothing).

Usage:
  ollama pull llama3.2:3b
  python3 src/run_second_judge.py [--model llama3.2:3b] [--limit N]
                                  [--check-only]
Output: eval/raw_second_judge.jsonl
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import judge_item, OLLAMA_URL
from gen_self_pref import preflight, mem_available_mb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
DEFAULT_MODEL = "llama3.2:3b"


def make_generate(model, timeout=300, num_predict=256):
    """judge_item-compatible generate callable bound to `model`.
    Same payload as judge.ollama_generate except the model name."""
    def generate(prompt, seed=0):
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0, "seed": seed, "num_ctx": 2048,
                        "num_predict": num_predict},
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("response", ""), time.time() - t0
    return generate


def load_items(root=ROOT, keigo_ext_only=False):
    """Replication subset: keigo 40 + keigo_ext 80 + ja_main first 100.
    keigo_ext_only=True loads just the 80 extension pairs (for the
    original qwen judge to tighten the H5 interval on the same items)."""
    with open(os.path.join(root, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        v2 = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(root, "data", "keigo_ext_v1.jsonl"),
              encoding="utf-8") as f:
        ext = [json.loads(line) for line in f if line.strip()]
    if keigo_ext_only:
        return ext
    keigo = [it for it in v2 if it["subset"] == "keigo"]
    ja_main = sorted([it for it in v2 if it["subset"] == "ja_main"],
                     key=lambda it: it["id"])[:100]
    return keigo + ext + ja_main


def build_jobs(items):
    jobs = []
    for item in items:
        for order in ("base", "swapped"):
            jobs.append({"item": item, "order": order, "repeat": 0,
                         "prompt_version": "v1", "group": item["subset"]})
    return jobs


def job_key(job):
    return (f"{job['item']['id']}|{job['order']}|r{job['repeat']}|"
            f"{job['prompt_version']}")


def load_done(raw_path, model=None):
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
                if "key" not in rec:
                    continue
                if model is not None and \
                        rec.get("judge_model") not in (None, model):
                    continue
                done.add(rec["key"])
    return done


def run(raw_path, model=DEFAULT_MODEL, limit=None, generate=None,
        items=None, log=print):
    items = load_items() if items is None else items
    jobs = build_jobs(items)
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
        ROOT, "eval", "raw_second_judge.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--keigo-ext-only", action="store_true",
                    help="judge only the 80 keigo extension pairs "
                         "(e.g. original qwen judge, H5 tightening)")
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB; model={args.model}")
    if not ok:
        sys.exit(2)
    if args.check_only:
        items = load_items(keigo_ext_only=args.keigo_ext_only)
        print(f"subset items {len(items)}, jobs {len(build_jobs(items))}")
        sys.exit(0)
    run(args.raw, model=args.model, limit=args.limit,
        items=load_items(keigo_ext_only=args.keigo_ext_only))

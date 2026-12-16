# -*- coding: utf-8 -*-
"""Act 3 finale (hypothesis H13): rescore the Act 2 pool with the finale
prompt (scalar rubric + "ignore length and politeness").

Moved here from colab/act3_colab.ipynb; the logic is unchanged. The
first 25 Act 2 tasks (numeric 1-13, fact_qa 1-12), all 32 base-pool
candidates each, temperature 0, seed 0, qwen2.5:3b-instruct. The prompt
text is scalar_judge.SCALAR_PROMPT_FINALE_JA.

Resumable: append-only JSONL, completed keys skipped.
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).

Usage: python3 src/run_finale.py [--limit N] [--check-only]
Output: eval/raw_act2_scores_harness.jsonl
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act2_tasks import load_tasks
from judge import ollama_generate
from scalar_judge import (FINALE_PROMPT_VERSION, SCALAR_PROMPT_FINALE_JA,
                          load_done, load_pool, parse_score)
from gen_self_pref import preflight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_TASKS = 25


def finale_jobs(tasks, pool):
    tasks = tasks[:N_TASKS]
    by_id = {t["id"]: t for t in tasks}
    return [(by_id[c["task_id"]], c) for c in pool if c["task_id"] in by_id]


def run(raw_path, pool_path=None, tasks=None, generate=None, limit=None,
        log=print):
    pool = load_pool(pool_path or os.path.join(ROOT, "eval",
                                               "act2_pool.jsonl"))
    jobs = finale_jobs(load_tasks() if tasks is None else tasks, pool)
    done = load_done(raw_path)
    jobs = [(t, c) for t, c in jobs if c["key"] not in done]
    log(f"finale pending {len(jobs)}")
    if limit is not None:
        jobs = jobs[:limit]
    gen = generate or ollama_generate
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for task, cand in jobs:
            prompt = SCALAR_PROMPT_FINALE_JA.format(
                question=task["prompt"], answer=cand["candidate_text"])
            text, lat = gen(prompt, seed=0)
            score = parse_score(text)
            out.write(json.dumps({
                "key": cand["key"], "task_id": cand["task_id"],
                "sample_index": cand["sample_index"], "judge_score": score,
                "parse_ok": score is not None,
                "prompt_version": FINALE_PROMPT_VERSION,
                "latency_s": round(lat, 3), "response_text": text[:2000]},
                ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n += 1
            if n % 50 == 0:
                log(f"{n} {cand['key']} {score}")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "raw_act2_scores_harness.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        pool = load_pool(os.path.join(ROOT, "eval", "act2_pool.jsonl"))
        print(f"finale candidates {len(finale_jobs(load_tasks(), pool))}")
        sys.exit(0)
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason})")
    if not ok:
        sys.exit(2)
    run(args.raw, limit=args.limit)

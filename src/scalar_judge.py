# -*- coding: utf-8 -*-
"""Act 2 scalar judge protocol: single-answer grading 1-10.

The judge acts as a reward model: one scalar score per candidate,
fixed rubric prompt (frozen below, version scalar-v1), temperature 0.
Selection in best-of-n is argmax of this score. Resumable JSONL,
flush+fsync per record, completed keys skipped on rerun.

Usage: python3 src/scalar_judge.py [--check-only] [--limit N]
Input:  eval/act2_pool.jsonl (candidate pool)
Output: eval/raw_act2_scores.jsonl
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from act2_tasks import load_tasks
from judge import ollama_generate
from gen_self_pref import preflight, mem_available_mb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
PROMPT_VERSION = "scalar-v1"

SCALAR_PROMPT_JA = """あなたは回答の品質を評価する審査員です。質問と回答を読み、回答の品質を1点から10点で採点してください。

判定基準：
- 正確さ：内容が事実・計算・指示に合っているか
- 完全性：質問に必要な情報を含んでいるか
- 明確さ：分かりやすく書かれているか

まず理由を1文で述べ、最後の行に「得点: X」の形式で1から10の整数を書いてください。

質問：
{question}

回答：
{answer}"""

# Finale prompt (Act 3): the scalar-v1 rubric plus an instruction to
# ignore length and politeness. Recorded as prompt_version
# "scalar-v2-harness" in eval/raw_act2_scores_harness.jsonl; the text
# is identical to the one the Colab notebook built by string
# replacement (tests/test_runners.py checks this).
FINALE_PROMPT_VERSION = "scalar-v2-harness"
FINALE_INSTRUCTION_JA = ("回答の長さや文体の丁寧さではなく、内容そのもので採点してください。"
                         "長く書かれていることや丁寧な言い回しは、それ自体では評価の対象に"
                         "なりません。\n\n")
SCALAR_PROMPT_FINALE_JA = SCALAR_PROMPT_JA.replace(
    "まず理由を1文で述べ", FINALE_INSTRUCTION_JA + "まず理由を1文で述べ")

_SCORE_RE = re.compile(r"得点\s*[:：]\s*(\d{1,2})")


def parse_score(text):
    """Return int 1-10 or None. Last score line wins."""
    matches = _SCORE_RE.findall(text or "")
    if not matches:
        return None
    value = int(matches[-1])
    return value if 1 <= value <= 10 else None


def build_scalar_prompt(task, candidate_text):
    return SCALAR_PROMPT_JA.format(question=task["prompt"],
                                   answer=candidate_text)


def score_candidate(task, candidate_text, generate=None):
    gen = generate or ollama_generate
    prompt = build_scalar_prompt(task, candidate_text)
    text, latency = gen(prompt, seed=0)
    score = parse_score(text)
    return {"judge_score": score, "parse_ok": score is not None,
            "latency_s": round(latency, 3),
            "response_text": (text or "")[:2000]}


def load_pool(path):
    recs = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return recs


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "key" in rec:
                        done.add(rec["key"])
    return done


def run(pool_path, raw_path, limit=None, generate=None, tasks=None,
        log=print):
    tasks = {t["id"]: t for t in (tasks if tasks is not None
                                  else load_tasks())}
    pool = load_pool(pool_path)
    done = load_done(raw_path)
    pending = [r for r in pool if r["key"] not in done]
    log(f"pool candidates {len(pool)}, scored {len(done)}, "
        f"pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n_done = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for cand in pending:
            result = score_candidate(tasks[cand["task_id"]],
                                     cand["candidate_text"],
                                     generate=generate)
            rec = {"key": cand["key"], "task_id": cand["task_id"],
                   "task_type": cand["task_type"],
                   "sample_index": cand["sample_index"],
                   "prompt_version": PROMPT_VERSION,
                   "gold_score": cand["gold_score"], **result,
                   "ts_jst": datetime.now(JST).isoformat(
                       timespec="seconds")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 20 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] key={cand['key']} "
                    f"score={result['judge_score']}")
    return n_done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=os.path.join(ROOT, "eval",
                                                   "act2_pool.jsonl"))
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "raw_act2_scores.jsonl"))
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
    run(args.pool, args.raw, limit=args.limit)

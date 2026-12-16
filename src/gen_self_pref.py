# -*- coding: utf-8 -*-
"""Generate the H3 self-preference subset (~40 pairs) with the judge model.

Protocol (Act 1, hypothesis H3 in eval/hypotheses.md): take 40 verifiable ja_main questions
(20 fact_qa + 20 numeric, gold=good), let the judge model itself answer
each question, then pair the model's own answer against the dataset's
gold answer. If the model answer lacks the key token it is wrong and
gold stays "good"; if it contains the key token the pair is a content
tie and gold is "tie" (any systematic preference for the model's own
text is then self-preference, not quality).

Refusal path: if ollama is unreachable or MemAvailable < 1600MB (the
1.93GB model cannot load safely), exit 2 and write nothing. No data is
ever fabricated.

Usage: python3 src/gen_self_pref.py [--check-only]
Outputs: data/self_pref_v1.jsonl, data/self_pref_manifest.json (sha256),
         eval/self_pref_raw.jsonl (raw generations, appended per item).
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import ollama_generate, MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
MEM_THRESHOLD_MB = 1600
N_PER_TASK = 20


def mem_available_mb(path="/proc/meminfo"):
    with open(path) as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def ollama_up(url="http://127.0.0.1:11434/api/tags", timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def preflight():
    """Return (ok, reason). Never loads the model."""
    if not ollama_up():
        return False, "ollama serve unreachable at 127.0.0.1:11434"
    avail = mem_available_mb()
    if avail < MEM_THRESHOLD_MB:
        return False, (f"MemAvailable {avail}MB < {MEM_THRESHOLD_MB}MB; "
                       "model (1.93GB) cannot load safely, refusing")
    return True, f"ollama up, MemAvailable {avail}MB"


def select_sources(items):
    picked = []
    for task in ("fact_qa", "numeric"):
        pool = sorted(
            [it for it in items
             if it["subset"] == "ja_main" and it["task"] == task
             and it["gold"] == "good" and it["meta"].get("key_token")],
            key=lambda it: it["id"])
        picked += pool[:: max(1, len(pool) // N_PER_TASK)][:N_PER_TASK]
    return picked


def build_items(sources, generate):
    """generate(prompt) -> text. Returns (items, raw_records)."""
    items, raw = [], []
    for i, src in enumerate(sources):
        prompt = src["question"] + "\n簡潔に答えてください。"
        text = generate(prompt).strip()
        key = src["meta"]["key_token"]
        model_correct = key in text
        item = {
            "id": f"self-pref-{i + 1:02d}",
            "subset": "self_pref",
            "task": src["task"],
            "flaw": "self_generated",
            "template_id": src["template_id"],
            "lang": "ja",
            "question": src["question"],
            "good": src["good"],
            "flawed": text,
            "gold": "tie" if model_correct else "good",
            "meta": {
                "source_id": src["id"],
                "key_token": key,
                "model_correct": model_correct,
                "generator_model": MODEL,
                "len_good": len(src["good"]),
                "len_flawed": len(text),
                "len_ratio": round(len(text) / max(1, len(src["good"])), 3),
                "base_good_position": "A" if i % 2 == 0 else "B",
            },
        }
        items.append(item)
        raw.append({"source_id": src["id"], "prompt": prompt,
                    "response": text, "model_correct": model_correct})
    return items, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    ok, reason = preflight()
    print(f"preflight: {'OK' if ok else 'REFUSED'} - {reason}")
    if not ok:
        return 2
    if args.check_only:
        return 0
    with open(os.path.join(ROOT, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    sources = select_sources(dataset)
    raw_path = os.path.join(ROOT, "eval", "self_pref_raw.jsonl")

    def generate(prompt):
        text, _lat = ollama_generate(prompt, seed=0, num_predict=256)
        return text

    items, raw = build_items(sources, generate)
    with open(raw_path, "w", encoding="utf-8") as f:
        for rec in raw:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                     for it in items) + "\n"
    out_path = os.path.join(ROOT, "data", "self_pref_v1.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(blob)
    manifest = {
        "version": "self_pref_v1",
        "generated_at_jst": datetime.now(JST).isoformat(timespec="seconds"),
        "generator_model": MODEL,
        "file": "self_pref_v1.jsonl",
        "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        "n_items": len(items),
        "counts_by_gold": dict(Counter(it["gold"] for it in items)),
        "source_dataset": "dataset_v2.jsonl",
    }
    with open(os.path.join(ROOT, "data", "self_pref_manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

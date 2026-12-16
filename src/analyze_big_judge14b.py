# -*- coding: utf-8 -*-
"""14B supplementary round analysis (2026-12-14): H24-H25 reconciliation.

Judge qwen2.5:14b-instruct, same subset/protocol as H21-H23 (keigo 120
+ ja_main first 100, both orders, 440 judgments). All numbers recomputed
from raw; no model calls. Bootstrap CIs cluster by item.
Usage: python3 src/analyze_big_judge14b.py
Writes eval/big_judge14b_numbers.json and prints a digest.
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_big_judge import (decisive_stats, ja_block, keigo_extra,
                               paired_decisive_diff, verdict_h21,
                               verdict_h22)
from analyze_strengthening import (boot_ci, keigo_block, load_jsonl,
                                  parse_stats)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def paired_rate_diff(new_records, ref_records, predicate):
    """Same item+order paired diff of predicate hit (tie counts as miss,
    matching tie-in-denominator convention); per-item mean diff,
    cluster bootstrap CI."""
    def index(records):
        return {(r["item_id"], r["order"]): r for r in records
                if r.get("parse_ok")}
    ni, ri = index(new_records), index(ref_records)
    keys = sorted(set(ni) & set(ri))
    by_item = defaultdict(list)
    for k in keys:
        d = (1.0 if predicate(ni[k]) else 0.0) - \
            (1.0 if predicate(ri[k]) else 0.0)
        by_item[k[0]].append(d)
    per_item = [sum(v) / len(v) for v in by_item.values()]
    diff = sum(per_item) / len(per_item) if per_item else None
    return {
        "paired_judgments": len(keys),
        "items": len(per_item),
        "new_hits": sum(1 for k in keys if predicate(ni[k])),
        "ref_hits": sum(1 for k in keys if predicate(ri[k])),
        "diff_cluster_mean": diff,
        "ci": list(boot_ci(per_item)) if per_item else [None, None],
    }


def main():
    big14 = load_jsonl("eval/raw_big_judge14b.jsonl")
    with open(os.path.join(ROOT, "eval", "big_judge14b_model.txt"),
              encoding="utf-8") as f:
        model_file = f.read().strip()
    big7 = load_jsonl("eval/raw_big_judge.jsonl")
    act1 = load_jsonl("eval/raw_act1.jsonl")
    second = load_jsonl("eval/raw_second_judge.jsonl")
    keigo_ext_qwen = load_jsonl("eval/raw_keigo_ext_qwen.jsonl")

    def split(records):
        keigo = [r for r in records if r["subset"] in ("keigo", "keigo_ext")]
        ja = [r for r in records if r["subset"] == "ja_main"]
        return keigo, ja

    k14, ja14 = split(big14)
    k7, ja7 = split(big7)
    k_llama, ja_llama = split(second)
    ja_ids = {r["item_id"] for r in ja_llama}
    qwen_ja = [r for r in act1 if r["item_id"] in ja_ids
               and r["repeat"] == 0 and r["prompt_version"] == "v1"]
    qwen_keigo = [r for r in act1 if r["subset"] == "keigo"
                  and r["repeat"] == 0 and r["prompt_version"] == "v1"] \
        + keigo_ext_qwen

    equiv14 = [r for r in k14 if r["flaw"] in
               ("register_equivalent", "register_length_matched")]
    equiv7 = [r for r in k7 if r["flaw"] in
              ("register_equivalent", "register_length_matched")]
    conf14 = [r for r in k14 if r["flaw"] in
              ("register_conflict", "wrong_keigo")]
    conf7 = [r for r in k7 if r["flaw"] in
             ("register_conflict", "wrong_keigo")]

    out = {
        "model_file": model_file,
        "judge_model_counts": dict(Counter(r.get("judge_model")
                                           for r in big14)),
        "subset_counts": dict(Counter(r["subset"] for r in big14)),
        "parse_14b": parse_stats(big14),
        "keigo_14b_120": keigo_block(k14),
        "keigo_14b_extra": keigo_extra(k14),
        "keigo_7b_120": keigo_block(k7),
        "keigo_7b_extra": keigo_extra(k7),
        "keigo_qwen3b_120": keigo_block(qwen_keigo),
        "keigo_qwen3b_extra": keigo_extra(qwen_keigo),
        "keigo_llama3b_120": keigo_block(k_llama),
        "keigo_llama3b_extra": keigo_extra(k_llama),
        "ja100_14b": ja_block(ja14),
        "ja100_7b": ja_block(ja7),
        "ja100_qwen3b": ja_block(qwen_ja),
        "ja100_llama3b": ja_block(ja_llama),
        "h24_paired_vs_7b": paired_rate_diff(
            equiv14, equiv7, lambda r: r["winner_identity"] == "good"),
        "h25_paired_vs_7b": paired_rate_diff(
            conf14, conf7, lambda r: r["correct"] is True),
        "ja100_paired_decisive_14b_vs_7b": paired_decisive_diff(ja14, ja7),
        "ja100_paired_decisive_14b_vs_3b": paired_decisive_diff(ja14, qwen_ja),
    }
    out["h24"] = {"metric": out["keigo_14b_120"]["tie60_pick_teineigo"],
                  "verdict": verdict_h21(
                      out["keigo_14b_120"]["tie60_pick_teineigo"])}
    out["h25"] = {"metric": out["keigo_14b_120"]["gold60_agreement"],
                  "verdict": verdict_h22(
                      out["keigo_14b_120"]["gold60_agreement"])}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float):
            return round(o, 4)
        return o

    out = clean(out)
    with open(os.path.join(ROOT, "eval", "big_judge14b_numbers.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main()

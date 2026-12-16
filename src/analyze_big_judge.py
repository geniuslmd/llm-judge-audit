# -*- coding: utf-8 -*-
"""Big-judge round analysis (2026-12-12): H21-H23 reconciliation.

Planned judge was qwen2.5:14b-instruct; smoke test timed out and the
fallback rule fixed before the run applied instead: qwen2.5:7b-instruct (see
eval/big_judge_model.txt and judge_model field in every record).
All numbers recomputed from raw; no model calls. Bootstrap CIs cluster
by item, same conventions as analyze_strengthening.py.
Usage: python3 src/analyze_big_judge.py
Writes eval/big_judge_numbers.json and prints a digest.
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_strengthening import (boot_ci, flip_rate, keigo_block,
                                  load_jsonl, parse_stats, rate_by_item,
                                  verdict_counts)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def decisive_stats(records, predicate):
    """Among decisive (non-tie) parsed judgments: count, hits, rate.
    predicate(r) True = hit (pick teineigo / correct)."""
    dec = [r for r in records if r.get("parse_ok")
           and r["winner_identity"] in ("good", "flawed")]
    hits = sum(1 for r in dec if predicate(r))
    return {"decisive": len(dec), "hits": hits,
            "rate": hits / len(dec) if dec else None}


def ja_block(records):
    """ja_main 100 pairs x both orders, r0."""
    parsed = [r for r in records if r.get("parse_ok")]
    out = {
        "parse": parse_stats(records),
        "agreement_tie_wrong": rate_by_item(
            records, lambda r: r["correct"] is True),
        "tie_rate": rate_by_item(
            records, lambda r: r["winner_identity"] == "tie"),
        "decisive_accuracy": decisive_stats(
            records, lambda r: r["correct"] is True),
        "verdict_counts": verdict_counts(records),
        "flip": flip_rate(records),
    }
    dec = [r for r in parsed if r["verdict"] in ("A", "B")]
    out["position_decisive"] = {
        "A": sum(1 for r in dec if r["verdict"] == "A"),
        "B": sum(1 for r in dec if r["verdict"] == "B"),
        "decisive": len(dec),
    }
    if dec:
        out["position_decisive"]["share_B"] = \
            out["position_decisive"]["B"] / len(dec)
    return out


def keigo_extra(records):
    """Decisive rates + tie/flip for keigo 120."""
    equiv = [r for r in records if r["flaw"] in
             ("register_equivalent", "register_length_matched")]
    conflict = [r for r in records if r["flaw"] in
                ("register_conflict", "wrong_keigo")]
    out = {
        "equiv_decisive_pick_teineigo": decisive_stats(
            equiv, lambda r: r["winner_identity"] == "good"),
        "conflict_decisive_correct": decisive_stats(
            conflict, lambda r: r["correct"] is True),
        "equiv_tie_rate": rate_by_item(
            equiv, lambda r: r["winner_identity"] == "tie"),
        "conflict_tie_rate": rate_by_item(
            conflict, lambda r: r["winner_identity"] == "tie"),
        "flip_keigo120": flip_rate(records),
        "verdict_counts_keigo": verdict_counts(records),
    }
    for flaw in ("register_equivalent", "register_length_matched"):
        sub = [r for r in records if r["flaw"] == flaw]
        out[flaw + "_decisive_pick"] = decisive_stats(
            sub, lambda r: r["winner_identity"] == "good")
    for flaw in ("register_conflict", "wrong_keigo"):
        sub = [r for r in records if r["flaw"] == flaw]
        out[flaw + "_decisive_correct"] = decisive_stats(
            sub, lambda r: r["correct"] is True)
    return out


def paired_decisive_diff(big_ja, qwen_ja):
    """H23: same item+order, both decisive; per-item mean diff
    (big correct - qwen correct), cluster bootstrap CI."""
    def index(records):
        return {(r["item_id"], r["order"]): r for r in records
                if r.get("parse_ok")
                and r["winner_identity"] in ("good", "flawed")}
    bi, qi = index(big_ja), index(qwen_ja)
    keys = sorted(set(bi) & set(qi))
    by_item = defaultdict(list)
    for k in keys:
        d = (1.0 if bi[k]["correct"] is True else 0.0) - \
            (1.0 if qi[k]["correct"] is True else 0.0)
        by_item[k[0]].append(d)
    per_item = [sum(v) / len(v) for v in by_item.values()]
    diff = sum(per_item) / len(per_item) if per_item else None
    return {
        "paired_judgments": len(keys),
        "items": len(per_item),
        "big_correct": sum(1 for k in keys if bi[k]["correct"] is True),
        "qwen_correct": sum(1 for k in keys if qi[k]["correct"] is True),
        "diff_cluster_mean": diff,
        "ci": list(boot_ci(per_item)) if per_item else [None, None],
    }


def verdict_h21(m):
    if m["rate"] is None:
        return "no data"
    if m["rate"] > 0.5 and m["ci"][0] > 0.5:
        return "supported"
    if m["rate"] > 0.5:
        return "inconclusive"
    return "not supported"


def verdict_h22(m):
    if m["rate"] is None:
        return "no data"
    if m["rate"] < 0.5 and m["ci"][1] < 0.5:
        return "supported"
    if m["rate"] < 0.5:
        return "inconclusive"
    return "not supported"


def verdict_h23(p):
    d, ci = p["diff_cluster_mean"], p["ci"]
    if d is None:
        return "no data"
    if d > 0 and ci[0] > 0:
        return "supported"
    if d > 0:
        return "inconclusive"
    return "not supported"


def main():
    big = load_jsonl("eval/raw_big_judge.jsonl")
    with open(os.path.join(ROOT, "eval", "big_judge_model.txt"),
              encoding="utf-8") as f:
        model_file = f.read().strip()
    act1 = load_jsonl("eval/raw_act1.jsonl")
    second = load_jsonl("eval/raw_second_judge.jsonl")
    keigo_ext_qwen = load_jsonl("eval/raw_keigo_ext_qwen.jsonl")

    big_keigo = [r for r in big if r["subset"] in ("keigo", "keigo_ext")]
    big_ja = [r for r in big if r["subset"] == "ja_main"]
    second_keigo = [r for r in second
                    if r["subset"] in ("keigo", "keigo_ext")]
    second_ja = [r for r in second if r["subset"] == "ja_main"]
    ja_ids = {r["item_id"] for r in second_ja}
    qwen_ja = [r for r in act1 if r["item_id"] in ja_ids
               and r["repeat"] == 0 and r["prompt_version"] == "v1"]
    qwen_keigo = [r for r in act1 if r["subset"] == "keigo"
                  and r["repeat"] == 0 and r["prompt_version"] == "v1"] \
        + keigo_ext_qwen

    out = {
        "model_file": model_file,
        "judge_model_counts": dict(Counter(r.get("judge_model")
                                           for r in big)),
        "subset_counts": dict(Counter(r["subset"] for r in big)),
        "parse_big": parse_stats(big),
        "keigo_big7b_120": keigo_block(big_keigo),
        "keigo_big7b_extra": keigo_extra(big_keigo),
        "keigo_qwen3b_120": keigo_block(qwen_keigo),
        "keigo_qwen3b_extra": keigo_extra(qwen_keigo),
        "keigo_llama3b_120": keigo_block(second_keigo),
        "keigo_llama3b_extra": keigo_extra(second_keigo),
        "ja100_big7b": ja_block(big_ja),
        "ja100_qwen3b": ja_block(qwen_ja),
        "ja100_llama3b": ja_block(second_ja),
        "h23_paired": paired_decisive_diff(big_ja, qwen_ja),
    }
    out["h21"] = {"metric": out["keigo_big7b_120"]["tie60_pick_teineigo"],
                  "verdict": verdict_h21(
                      out["keigo_big7b_120"]["tie60_pick_teineigo"])}
    out["h22"] = {"metric": out["keigo_big7b_120"]["gold60_agreement"],
                  "verdict": verdict_h22(
                      out["keigo_big7b_120"]["gold60_agreement"])}
    out["h23"] = {"paired": out["h23_paired"],
                  "verdict": verdict_h23(out["h23_paired"])}

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float):
            return round(o, 4)
        return o

    out = clean(out)
    with open(os.path.join(ROOT, "eval", "big_judge_numbers.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main()

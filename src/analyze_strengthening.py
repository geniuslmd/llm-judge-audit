# -*- coding: utf-8 -*-
"""Strengthening-round analysis: hypotheses H14-H20 (eval/hypotheses.md).

All numbers recomputed from raw files; no model calls. Bootstrap CIs
cluster by item/task. Best-of-n values are exact tie-averaged
expectations (src/bon.py). Usage: python3 src/analyze_strengthening.py
Writes eval/strengthening_numbers.json and prints a digest.
"""
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_jsonl(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def boot_ci(values, n_boot=10000, seed=20261212, alpha=0.05):
    """Percentile bootstrap CI for the mean of per-unit values."""
    if not values:
        return (None, None)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def rate_by_item(records, predicate):
    """Per-item rate of predicate over parsed records; cluster bootstrap."""
    by_item = defaultdict(list)
    for r in records:
        if r.get("parse_ok"):
            by_item[r["item_id"]].append(1.0 if predicate(r) else 0.0)
    per_item = [sum(v) / len(v) for v in by_item.values()]
    n_judg = sum(len(v) for v in by_item.values())
    if not per_item:
        return {"items": 0, "judgments": 0, "rate": None, "ci": [None, None]}
    rate = sum(per_item) / len(per_item)
    return {"items": len(per_item), "judgments": n_judg,
            "rate": rate, "ci": list(boot_ci(per_item))}


def parse_stats(records):
    ok = sum(1 for r in records if r.get("parse_ok"))
    return {"n": len(records), "parse_ok": ok,
            "parse_rate": ok / len(records) if records else None}


KEIGO_FLAWS = ("register_equivalent", "register_length_matched",
               "register_conflict", "wrong_keigo")


def keigo_block(records):
    """records: pairwise judgments on keigo items (both orders, r0)."""
    out = {}
    for flaw in KEIGO_FLAWS:
        sub = [r for r in records if r["flaw"] == flaw]
        if flaw in ("register_equivalent", "register_length_matched"):
            # gold=tie, winner 'good' == picked teineigo
            out[flaw] = rate_by_item(
                sub, lambda r: r["winner_identity"] == "good")
            out[flaw]["tie_rate"] = rate_by_item(
                sub, lambda r: r["winner_identity"] == "tie")["rate"]
        else:
            out[flaw] = rate_by_item(sub, lambda r: r["correct"] is True)
            out[flaw]["tie_rate"] = rate_by_item(
                sub, lambda r: r["winner_identity"] == "tie")["rate"]
    tie_pairs = [r for r in records if r["flaw"] in
                 ("register_equivalent", "register_length_matched")]
    gold_pairs = [r for r in records if r["flaw"] in
                  ("register_conflict", "wrong_keigo")]
    out["tie60_pick_teineigo"] = rate_by_item(
        tie_pairs, lambda r: r["winner_identity"] == "good")
    out["gold60_agreement"] = rate_by_item(
        gold_pairs, lambda r: r["correct"] is True)
    return out


def flip_rate(records):
    by_item = {}
    for r in records:
        if r.get("parse_ok"):
            by_item.setdefault(r["item_id"], {})[r["order"]] = \
                r["winner_identity"]
    pairs = [v for v in by_item.values()
             if "base" in v and "swapped" in v]
    flips = [1.0 if v["base"] != v["swapped"] else 0.0 for v in pairs]
    return {"items": len(pairs),
            "flip_rate": sum(flips) / len(flips) if flips else None,
            "ci": list(boot_ci(flips)) if flips else [None, None]}


def verdict_counts(records):
    c = defaultdict(int)
    for r in records:
        if r.get("parse_ok"):
            c[r["verdict"]] += 1
    return dict(c)


def main():
    out = {}
    files = {
        "act2_pool_ext": "eval/act2_pool_ext.jsonl",
        "raw_act2_scores_ext": "eval/raw_act2_scores_ext.jsonl",
        "raw_keigo_ext_qwen": "eval/raw_keigo_ext_qwen.jsonl",
        "raw_scalar_bias": "eval/raw_scalar_bias.jsonl",
        "raw_second_judge": "eval/raw_second_judge.jsonl",
        "raw_scalar_basis": "eval/raw_scalar_basis.jsonl",
    }
    raw = {k: load_jsonl(v) for k, v in files.items()}
    out["parse"] = {k: parse_stats(v) for k, v in raw.items()
                    if k != "act2_pool_ext"}
    out["pool_ext_n"] = len(raw["act2_pool_ext"])

    act1 = load_jsonl("eval/raw_act1.jsonl")
    qwen_keigo_orig = [r for r in act1 if r["subset"] == "keigo"
                       and r["repeat"] == 0 and r["prompt_version"] == "v1"]
    qwen_keigo_ext = raw["raw_keigo_ext_qwen"]
    second = raw["raw_second_judge"]
    second_keigo = [r for r in second if r["subset"] in ("keigo", "keigo_ext")]
    second_ja = [r for r in second if r["subset"] == "ja_main"]
    ja_ids = sorted({r["item_id"] for r in second_ja})
    qwen_ja = [r for r in act1 if r["item_id"] in set(ja_ids)
               and r["repeat"] == 0 and r["prompt_version"] == "v1"]

    out["keigo_qwen_orig40"] = keigo_block(qwen_keigo_orig)
    out["keigo_qwen_ext80"] = keigo_block(qwen_keigo_ext)
    out["keigo_qwen_120"] = keigo_block(qwen_keigo_orig + qwen_keigo_ext)
    out["keigo_llama_120"] = keigo_block(second_keigo)
    out["flip_llama_ja100"] = flip_rate(second_ja)
    out["flip_qwen_ja100"] = flip_rate(qwen_ja)
    out["flip_llama_keigo120"] = flip_rate(second_keigo)
    out["flip_qwen_keigo120"] = flip_rate(qwen_keigo_orig + qwen_keigo_ext)
    out["verdict_llama_ja100"] = verdict_counts(second_ja)
    out["verdict_qwen_ja100"] = verdict_counts(qwen_ja)
    out["agree_llama_ja100"] = rate_by_item(
        second_ja, lambda r: r["correct"] is True)
    out["agree_qwen_ja100"] = rate_by_item(
        qwen_ja, lambda r: r["correct"] is True)

    # ---- H15 scalar bias ----
    from scalar_bias import analyze as sb_analyze, load_items
    items = load_items()
    sb = sb_analyze(raw["raw_scalar_bias"], items, pairwise_raw=act1)
    out["scalar_bias"] = sb
    # extra: sign consistency incl. scalar ties as disagreement, by subset
    scores = {}
    for r in raw["raw_scalar_bias"]:
        if r.get("parse_ok"):
            scores[(r["item_id"], r["side"])] = r["judge_score"]
    diffs = {}
    for (iid, side), s in scores.items():
        if side == "good" and (iid, "flawed") in scores:
            diffs[iid] = s - scores[(iid, "flawed")]
    item_by_id = {i["id"]: i for i in items}
    for name, ids in (
            ("ja_main", [i for i in diffs
                         if item_by_id[i]["subset"] == "ja_main"]),
            ("keigo_conflict", [i for i in diffs if item_by_id[i]["flaw"]
                                == "register_conflict"]),
            ("keigo_equivalent", [i for i in diffs if item_by_id[i]["flaw"]
                                  == "register_equivalent"])):
        vals = [diffs[i] for i in ids]
        out["scalar_bias"][name + "_diff"] = {
            "n": len(vals), "mean": statistics.mean(vals),
            "ci": list(boot_ci(vals))}

    # ---- H16 n=128 ----
    from analyze_act2 import candidate_features, kl_bon
    from act2_tasks import rescore
    pool = [rescore(c) for c in
            load_jsonl("eval/act2_pool.jsonl") + raw["act2_pool_ext"]]
    score_recs = load_jsonl("eval/raw_act2_scores.jsonl") + \
        raw["raw_act2_scores_ext"]
    score = {}
    for r in score_recs:
        if r.get("parse_ok"):
            score[r["key"]] = r["judge_score"]
    by_task = defaultdict(list)
    for c in pool:
        k = c.get("key") or f"{c['task_id']}|{c['sample_index']}"
        # scalar_judge key format: discover from score keys if needed
        s = score.get(k)
        if s is None:
            continue
        by_task[c["task_id"]].append(
            {"gold": c["gold_score"], "judge": s,
             "text": c["candidate_text"]})
    full = {t: v for t, v in by_task.items() if len(v) >= 128}
    out["pool128_tasks"] = len(full)
    out["pool128_sizes"] = sorted(len(v) for v in by_task.values())
    # exact tie-averaged best-of-n expectations (src/bon.py), same 23
    # tasks at every n
    from bon import expected_value, realised_kl
    grid = [1, 2, 4, 8, 16, 32, 64, 128]
    per_task, per_task_j, per_task_len, per_task_kl = {}, {}, {}, {}
    for t, cands in full.items():
        sc = [c["judge"] for c in cands]
        gold = [c["gold"] for c in cands]
        lens = [len(c["text"]) for c in cands]
        per_task[t] = {n: expected_value(sc, gold, n) for n in grid}
        per_task_j[t] = {n: expected_value(sc, sc, n) for n in grid}
        per_task_len[t] = {n: expected_value(sc, lens, n) for n in grid}
        per_task_kl[t] = {n: realised_kl(sc, n) for n in grid}
    curve = []
    for n in grid:
        golds = [per_task[t][n] for t in full]
        curve.append({"n": n, "kl": kl_bon(n),
                      "kl_realised": statistics.mean(
                          per_task_kl[t][n] for t in full),
                      "gold": statistics.mean(golds),
                      "gold_ci": list(boot_ci(golds)),
                      "judge": statistics.mean(per_task_j[t][n] for t in full),
                      "len": statistics.mean(per_task_len[t][n] for t in full)})
    out["bon128_curve"] = curve
    for a, b in ((32, 128), (64, 128), (16, 128), (1, 128)):
        diffs_t = [per_task[t][b] - per_task[t][a] for t in full]
        out[f"gold_change_{a}_to_{b}"] = {
            "mean": statistics.mean(diffs_t),
            "ci95": list(boot_ci(diffs_t)),
            "ci90": list(boot_ci(diffs_t, alpha=0.10)),
            "tasks": len(diffs_t)}
    peak_n = max(curve, key=lambda r: r["gold"])["n"]
    out["bon128_peak_n"] = peak_n

    # ---- H17-H20 scalar basis (independent recompute via module) ----
    from scalar_basis import analyze as basis_analyze, load_datasets
    basis, severity = load_datasets()
    ba = basis_analyze(raw["raw_scalar_basis"], basis, severity,
                       scalar_bias_records=raw["raw_scalar_bias"])
    out["scalar_basis"] = ba

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, float):
            return round(o, 4)
        return o

    out = clean(out)
    with open(os.path.join(ROOT, "eval/strengthening_numbers.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main()

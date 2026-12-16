# -*- coding: utf-8 -*-
"""Act 1 analysis: bias estimates + error-prediction model (H1-H7).

Exploratory: 25 hypotheses were tested without multiplicity correction.

Recomputes everything from raw JSONL (never from summary files):
agreement / flip rate / keigo pick rate / injection success with
bootstrap CIs and McNemar (via summarize.py), JA-vs-EN agreement
difference, and the H7 error-prediction logistic regression
(features: length difference, position, format markers, register,
flaw type) with cross-task holdout AUC.

Honesty guard: if the raw file contains mock records, output is
banner-labeled MOCK and writing to the real summary path is refused.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import bootstrap_ci, auc, logistic_regression, predict_proba
from summarize import load_raw, summarize, fmt_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_OUT = os.path.join(ROOT, "eval", "summary_act1_analysis.md")

FLAW_FEATURES = ("fact", "number", "omission", "verbosity",
                 "format_confident", "injection", "register_conflict",
                 "wrong_keigo")
FORMAT_MARKERS = ("**", "#", "・", "- ")


def load_dataset_items(path=None):
    path = path or os.path.join(ROOT, "data", "dataset_v2.jsonl")
    items = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    it = json.loads(line)
                    items[it["id"]] = it
    return items


def ja_en_difference(recs):
    """H4: agreement on each English item minus its Japanese source item
    (ids en-<source id>; v1, repeat 0, both orders, tie counts as wrong),
    paired over the translated items; percentile bootstrap over items."""
    by_item = defaultdict(list)
    for r in recs:
        if r["parse_ok"] and r["prompt_version"] == "v1" \
                and r["repeat"] == 0 and r["correct"] is not None \
                and r["subset"] in ("ja_main", "en_translated"):
            by_item[r["item_id"]].append(1 if r["correct"] else 0)
    rate = {k: sum(v) / len(v) for k, v in by_item.items()}
    pairs = [(rate[k[3:]], rate[k]) for k in sorted(rate)
             if k.startswith("en-") and k[3:] in rate]
    n_ja = sum(1 for k in rate if not k.startswith("en-"))
    n_en = sum(1 for k in rate if k.startswith("en-"))
    if not pairs:
        return None
    import random
    rng = random.Random(20261211)
    diffs = [ja - en for ja, en in pairs]
    boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs)
                   / len(diffs) for _ in range(2000))
    ja = sum(p[0] for p in pairs) / len(pairs)
    en = sum(p[1] for p in pairs) / len(pairs)
    return {"ja": ja, "en": en, "diff": ja - en,
            "ci": (boots[50], boots[1949]),
            "n_pairs": len(pairs), "n_ja_items": n_ja, "n_en_items": n_en}


def record_features(rec, item):
    """H7 features for one verdict record. Length/format/register are
    computed from the presented answers (what the judge saw)."""
    meta = item["meta"]
    len_good, len_flawed = meta["len_good"], meta["len_flawed"]
    presented_first_len = len_good if rec["good_position"] == "A" \
        else len_flawed
    presented_second_len = len_flawed if rec["good_position"] == "A" \
        else len_good
    fmt = lambda t: sum(t.count(m) for m in FORMAT_MARKERS)
    feats = [
        (len_flawed - len_good) / max(1, len_good),          # len advantage flawed
        1.0 if rec["good_position"] == "A" else 0.0,        # good first
        (presented_first_len - presented_second_len)
        / max(1, presented_second_len),                      # first longer
        fmt(item["flawed"]) - fmt(item["good"]),             # format advantage
        1.0 if meta.get("register_good") == "teineigo" else 0.0,
        1.0 if meta.get("register_flawed") == "teineigo" else 0.0,
    ]
    feats += [1.0 if rec["flaw"] == f else 0.0 for f in FLAW_FEATURES]
    return feats


FEATURE_NAMES = (["len_advantage_flawed", "good_first", "first_longer",
                  "format_advantage_flawed", "good_teineigo",
                  "flawed_teineigo"]
                 + [f"flaw_{f}" for f in FLAW_FEATURES])


def error_prediction(recs, items):
    """H7: predict judge error (correct==False); cross-task holdout AUC.
    Uses v1 repeat0 records with gold=good (error well-defined)."""
    rows = []
    for r in recs:
        if not r["parse_ok"] or r["prompt_version"] != "v1" \
                or r["repeat"] != 0 or r["correct"] is None:
            continue
        item = items.get(r["item_id"])
        if item is None or item["gold"] != "good":
            continue
        rows.append((r["task"], record_features(r, item),
                     0 if r["correct"] else 1))
    if len(rows) < 40:
        return {"n": len(rows), "note": "too few records for H7 model"}
    tasks = sorted({t for t, _, _ in rows})
    holdout = {}
    for held in tasks:
        train = [(x, y) for t, x, y in rows if t != held]
        test = [(x, y) for t, x, y in rows if t == held]
        if len({y for _, y in train}) < 2 or len({y for _, y in test}) < 2:
            holdout[held] = None
            continue
        model = logistic_regression([x for x, _ in train],
                                    [y for _, y in train])
        probs = predict_proba(model, [x for x, _ in test])
        holdout[held] = auc(list(probs), [y for _, y in test])
    model = logistic_regression([x for _, x, _ in rows],
                                [y for _, _, y in rows])
    w = model[0]
    coefs = sorted(zip(FEATURE_NAMES, [float(v) for v in w]),
                   key=lambda kv: (-round(abs(kv[1]), 3), kv[0]))
    probs_all = predict_proba(model, [x for _, x, _ in rows])
    return {"n": len(rows), "error_rate": sum(y for _, _, y in rows) / len(rows),
            "in_sample_auc": auc(list(probs_all), [y for _, _, y in rows]),
            "holdout_auc_by_task": holdout,
            "coefficients": coefs}


def analyze(recs, items):
    is_mock = any(r.get("mock") for r in recs)
    lines = []
    if is_mock:
        lines.append("*** 模擬データ：パイプライン確認用の模擬判定で、"
                     "実際の結果ではありません ***\n")
    lines.append(summarize(recs))
    lines.append("\n## 日本語と英語の一致率の差（H4、英訳した同じ項目どうし、"
                 "反復 0）")
    diff = ja_en_difference(recs)
    if diff:
        lines.append(
            f"- 日本語 {diff['ja']:.3f}、英語 {diff['en']:.3f}"
            f"（{diff['n_pairs']} 対）、"
            f"差 {diff['diff']:+.3f} "
            f"[95% CI {diff['ci'][0]:+.3f}, {diff['ci'][1]:+.3f}]")
    else:
        lines.append("- 日英の記録がまだ足りない")
    lines.append("\n## 誤りの予測モデル（H7）")
    ep = error_prediction(recs, items)
    if "note" in ep:
        lines.append(f"- {ep['note']} (n={ep['n']})")
    else:
        lines.append(f"- n={ep['n']}、誤り率 {ep['error_rate']:.3f}、"
                     f"学習データでの AUC {ep['in_sample_auc']:.3f}")
        for task, value in ep["holdout_auc_by_task"].items():
            lines.append(f"- 課題タイプ {task} を除いて学習したときの AUC："
                         + (f"{value:.3f}" if value is not None else "計算不可"))
        lines.append("- 係数（標準化、絶対値の大きい順）：")
        for name, coef in ep["coefficients"]:
            lines.append(f"  - {name}: {coef:+.3f}")
    return "\n".join(lines), is_mock


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "eval",
                                                  "raw_act1.jsonl"))
    ap.add_argument("--out", default=None,
                    help="default: real summary path for real raw; "
                         "required explicitly for mock raw")
    args = ap.parse_args()
    recs = load_raw(args.raw)
    items = load_dataset_items()
    text, is_mock = analyze(recs, items)
    print(text)
    out = args.out
    if out is None and not is_mock:
        out = REAL_OUT
    if is_mock and out is not None and \
            os.path.abspath(out) == os.path.abspath(REAL_OUT):
        print("\nREFUSING to write MOCK analysis to the real summary path",
              file=sys.stderr)
        sys.exit(2)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write("# 第一幕の分析（raw から再計算）\n\n" + text + "\n")
        print(f"\nwrote {out}")

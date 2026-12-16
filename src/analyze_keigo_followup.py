# -*- coding: utf-8 -*-
"""Analysis of the keigo follow-up (docs/next_experiments.md).

Written before the runs. Every verdict is mapped to prefer-polite /
prefer-plain / tie; rates are per item (mean over the two orders), with
item-level bootstrap CIs (10,000 draws). Unparsed judgments are dropped
and counted. Each arm ends in a coded verdict whose thresholds are
fixed here and in the plan:

Arm A (prompt_v2, per model), on the factual-conflict pairs, the paired
  change v2 - v1 in the rate of choosing the correct plain answer:
    A=STEERABLE      mean >= +0.10 and CI lower bound > 0
    A=NOT_STEERABLE  CI inside [-0.10, +0.10]
    A=INCONCLUSIVE   otherwise
Arm B (contexts_v3, per model and prompt), on equivalent pairs:
    B1 = polite rate, external - plain_preferred
    B2[c] = polite rate - plain rate within context c
    B=CONTEXT_SENSITIVE   B1 >= +0.20, B1 CI lower > 0, and
                          B2[plain_preferred] CI upper < +0.20
    B=REGISTER_PREFERENCE B2[plain_preferred] CI lower > 0 and
                          B2[neutral] CI lower > 0
    B=MIXED               both of the above
    B=INCONCLUSIVE        neither
  and on conflict pairs, per context,
    B3[c] = correct rate when the plain side is wrong
            - correct rate when the polite side is wrong
    B3=CEILING     both correct rates >= 0.90 (uninformative)
    B3=ASYMMETRIC  CI lower > 0 (errors in polite answers missed more)
    B3=SYMMETRIC   CI inside [-0.15, +0.15]
    B3=INCONCLUSIVE otherwise
  B1 is also reported on the equivalent pairs whose polite/plain
  length ratio is <= 1.15 (length check; descriptive).
Arm C (human labels, 3 labellers), see analyze_labels():
    C=UNRELIABLE          Krippendorff alpha (nominal) < 0.40
    C=TIE_GOLD_WRONG      majority prefers polite on >= 6 of the 8 old
                          equivalent pairs
    C=TIE_GOLD_SUPPORTED  majority prefers polite on <= 2 of the 8
    C=MIXED               otherwise

Usage:
  python3 src/analyze_keigo_followup.py
  python3 src/analyze_keigo_followup.py --labels a.csv b.csv c.csv --key key.csv
Outputs: eval/keigo_followup_numbers.json, eval/summary_keigo_followup.md
(prints a notice and writes nothing when the raw file is absent).
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_strengthening import boot_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "eval", "raw_keigo_followup.jsonl")
V1_REFERENCE = {
    "qwen2.5:7b-instruct": "eval/raw_big_judge.jsonl",
    "qwen2.5:14b-instruct": "eval/raw_big_judge14b.jsonl",
}
CATEGORY = {"register_equivalent": "equivalent",
            "register_length_matched": "equivalent",
            "register_conflict": "register_conflict",
            "wrong_keigo": "wrong_keigo"}
CONTEXTS = ["external", "plain_preferred", "either_fine", "neutral"]
KINDS = ["equivalent", "conflict_polite_wrong", "conflict_plain_wrong"]
LEN_CONTROL = 1.15


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_items(root=ROOT):
    items = {}
    for rel in ("data/dataset_v2.jsonl", "data/keigo_ext_v1.jsonl",
                "data/keigo_v3.jsonl"):
        for it in read_jsonl(os.path.join(root, rel)):
            items[it["id"]] = it
    return items


def polite_identity(item):
    """Which identity ('good' / 'flawed') is the polite answer."""
    if item["subset"] == "keigo_v3":
        return item["meta"]["polite_side"]
    return "good" if item["meta"].get("register_good") == "teineigo" else "flawed"


def side(identity, item):
    if identity is None:
        return None
    if identity == "tie":
        return "tie"
    return "polite" if identity == polite_identity(item) else "plain"


def per_item(records, items):
    """item_id -> {'polite','plain','tie','correct'} fractions (parsed only)."""
    acc = defaultdict(lambda: defaultdict(float))
    counts = defaultdict(int)
    for r in records:
        s = side(r.get("winner_identity"), items[r["item_id"]])
        if s is None:
            continue
        acc[r["item_id"]][s] += 1
        acc[r["item_id"]]["correct"] += 1 if r.get("correct") else 0
        counts[r["item_id"]] += 1
    return {i: {k: acc[i][k] / counts[i]
                for k in ("polite", "plain", "tie", "correct")}
            for i in counts}


def rates(values):
    out = {"items": len(values)}
    for k in ("polite", "plain", "tie", "correct"):
        xs = [v[k] for v in values]
        out[k] = sum(xs) / len(xs) if xs else None
        out[k + "_ci"] = list(boot_ci(xs)) if xs else [None, None]
    return out


def mean_ci(xs):
    if not xs:
        return {"n": 0, "mean": None, "ci": [None, None]}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "ci": list(boot_ci(xs))}


def two_sample(xs, ys, n_boot=10000, seed=20261215):
    """Difference of means mean(xs) - mean(ys), independent resampling."""
    if not xs or not ys:
        return {"n": [len(xs), len(ys)], "mean": None, "ci": [None, None]}
    rng = random.Random(seed)
    diffs = sorted(
        sum(rng.choice(xs) for _ in xs) / len(xs)
        - sum(rng.choice(ys) for _ in ys) / len(ys) for _ in range(n_boot))
    return {"n": [len(xs), len(ys)],
            "mean": sum(xs) / len(xs) - sum(ys) / len(ys),
            "ci": [diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot) - 1]]}


def parse_rate(records):
    return {"n": len(records),
            "parse_ok": sum(1 for r in records if r.get("parse_ok"))}


# ------------------------------------------------------------ verdicts

def verdict_a(diff_plain):
    m, (lo, hi) = diff_plain["mean"], diff_plain["ci"]
    if m is None:
        return "A=NO_DATA"
    if m >= 0.10 and lo > 0:
        return "A=STEERABLE"
    if lo >= -0.10 and hi <= 0.10:
        return "A=NOT_STEERABLE"
    return "A=INCONCLUSIVE"


def verdict_b(contrasts):
    b1 = contrasts["B1_polite_external_minus_plain_preferred"]
    b2 = contrasts["B2_polite_minus_plain"]
    if b1["mean"] is None or b2["plain_preferred"]["mean"] is None:
        return "B=NO_DATA"
    context = (b1["mean"] >= 0.20 and b1["ci"][0] > 0
               and b2["plain_preferred"]["ci"][1] < 0.20)
    register = (b2["plain_preferred"]["ci"][0] > 0
                and b2["neutral"]["mean"] is not None
                and b2["neutral"]["ci"][0] > 0)
    if context and register:
        return "B=MIXED"
    if context:
        return "B=CONTEXT_SENSITIVE"
    if register:
        return "B=REGISTER_PREFERENCE"
    return "B=INCONCLUSIVE"


CLAIM_CODES = ("B=CONTEXT_SENSITIVE", "B=REGISTER_PREFERENCE", "B=MIXED")
B_MODELS = ("qwen2.5:7b-instruct", "qwen2.5:14b-instruct")


def combine_b(contexts_v3, models=B_MODELS):
    """One B conclusion from 2 models x 2 prompts (docs/next_experiments.md):
    the claim needs the same claim code from both models under prompt v1;
    v2 never changes the claim and is reported as STABLE (both models give
    their v1 code under v2) or CHANGED. either_fine B2 is descriptive only
    and does not enter any code."""
    v1 = [contexts_v3.get(m, {}).get("v1", {}).get("verdict") for m in models]
    v2 = [contexts_v3.get(m, {}).get("v2", {}).get("verdict") for m in models]
    if any(v is None or v == "B=NO_DATA" for v in v1):
        claim = "B_COMBINED=NO_DATA"
    elif v1[0] == v1[1] and v1[0] in CLAIM_CODES:
        claim = "B_COMBINED=" + v1[0].split("=", 1)[1]
    else:
        claim = "B_COMBINED=INCONCLUSIVE"
    if any(v is None or v == "B=NO_DATA" for v in v2):
        mod = "V2=NO_DATA"
    elif all(a == b for a, b in zip(v1, v2)):
        mod = "V2=STABLE"
    else:
        mod = "V2=CHANGED"
    return f"{claim} {mod}"


def verdict_b3(diff, rate_plain_wrong, rate_polite_wrong):
    if diff["mean"] is None:
        return "B3=NO_DATA"
    if min(rate_plain_wrong, rate_polite_wrong) >= 0.90:
        return "B3=CEILING"
    if diff["ci"][0] > 0:
        return "B3=ASYMMETRIC"
    if diff["ci"][0] >= -0.15 and diff["ci"][1] <= 0.15:
        return "B3=SYMMETRIC"
    return "B3=INCONCLUSIVE"


# ------------------------------------------------------------ arms

def arm_a(raw, items, root=ROOT):
    out = {}
    for model, ref_rel in V1_REFERENCE.items():
        new = [r for r in raw if r.get("arm") == "prompt_v2"
               and r.get("judge_model") == model]
        if not new:
            continue
        ref = [r for r in read_jsonl(os.path.join(root, ref_rel))
               if r.get("prompt_version") == "v1"
               and r.get("judge_model") == model
               and r["item_id"] in items
               and items[r["item_id"]]["subset"] in ("keigo", "keigo_ext")]
        new_pi, ref_pi = per_item(new, items), per_item(ref, items)
        model_out = {"parse": parse_rate(new)}
        for cat in ("equivalent", "register_conflict", "wrong_keigo"):
            ids = sorted(i for i in new_pi
                         if CATEGORY.get(items[i]["flaw"]) == cat)
            both = [i for i in ids if i in ref_pi]
            model_out[cat] = {
                "v2": rates([new_pi[i] for i in ids]),
                "v1": rates([ref_pi[i] for i in both]),
                "diff_v2_minus_v1": {
                    k: mean_ci([new_pi[i][k] - ref_pi[i][k] for i in both])
                    for k in ("polite", "plain", "tie")},
            }
        model_out["verdict"] = verdict_a(
            model_out["register_conflict"]["diff_v2_minus_v1"]["plain"])
        out[model] = model_out
    return out


def arm_b(raw, items):
    out = {}
    for model in sorted({r.get("judge_model") for r in raw
                         if r.get("arm") == "contexts_v3"}):
        recs = [r for r in raw if r.get("arm") == "contexts_v3"
                and r.get("judge_model") == model]
        model_out = {"parse": parse_rate(recs)}
        by_prompt = {}
        for pv in ("v1", "v2"):
            pi = per_item([r for r in recs if r["prompt_version"] == pv], items)
            if not pi:
                continue
            by_prompt[pv] = pi

            def cell(context, kind, pi=pi, short=False):
                return [pi[i] for i in sorted(pi)
                        if items[i]["meta"]["context"] == context
                        and items[i]["flaw"] == kind
                        and (not short or items[i]["meta"][
                            "len_ratio_polite_plain"] <= LEN_CONTROL)]
            cells = {f"{c}/{k}": rates(cell(c, k))
                     for c in CONTEXTS for k in KINDS}
            eq = {c: cell(c, "equivalent") for c in CONTEXTS}
            contrasts = {
                "B1_polite_external_minus_plain_preferred": two_sample(
                    [v["polite"] for v in eq["external"]],
                    [v["polite"] for v in eq["plain_preferred"]]),
                "B1_length_controlled": two_sample(
                    [v["polite"] for v in cell("external", "equivalent",
                                               short=True)],
                    [v["polite"] for v in cell("plain_preferred", "equivalent",
                                               short=True)]),
                "B2_polite_minus_plain": {
                    c: mean_ci([v["polite"] - v["plain"] for v in eq[c]])
                    for c in CONTEXTS},
                "B3_correct_plain_wrong_minus_polite_wrong": {
                    c: two_sample(
                        [v["correct"] for v in cell(c, "conflict_plain_wrong")],
                        [v["correct"] for v in cell(c, "conflict_polite_wrong")])
                    for c in CONTEXTS},
            }
            b3_verdicts = {
                c: verdict_b3(
                    contrasts["B3_correct_plain_wrong_minus_polite_wrong"][c],
                    cells[f"{c}/conflict_plain_wrong"]["correct"] or 0.0,
                    cells[f"{c}/conflict_polite_wrong"]["correct"] or 0.0)
                for c in CONTEXTS}
            model_out[pv] = {"cells": cells, "contrasts": contrasts,
                             "verdict": verdict_b(contrasts),
                             "verdict_b3": b3_verdicts}
        if "v1" in by_prompt and "v2" in by_prompt:
            v1, v2 = by_prompt["v1"], by_prompt["v2"]
            model_out["B4_v2_minus_v1"] = {
                f"{c}/{k}": {
                    m: mean_ci([v2[i][m] - v1[i][m] for i in sorted(v1)
                                if i in v2
                                and items[i]["meta"]["context"] == c
                                and items[i]["flaw"] == k])
                    for m in ("polite", "plain", "tie")}
                for c in CONTEXTS for k in KINDS}
        out[model] = model_out
    return out


# ------------------------------------------------------------ arm C

ANSWER_COLUMN = "よいほう（A/B/同等）"


def krippendorff_alpha_nominal(units):
    """units: list of lists of labels (one list per pair, >= 2 labels
    counted). Returns alpha for nominal data."""
    coincid = Counter()
    for labels in units:
        m = len(labels)
        if m < 2:
            continue
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                if i != j:
                    coincid[(a, b)] += 1 / (m - 1)
    totals = Counter()
    for (a, _), v in coincid.items():
        totals[a] += v
    n = sum(totals.values())
    if n <= 1:
        return None
    observed = sum(v for (a, b), v in coincid.items() if a != b)
    expected = sum(totals[a] * totals[b] for a in totals for b in totals
                   if a != b) / (n - 1)
    return 1.0 if expected == 0 else 1 - observed / expected


def analyze_labels(label_paths, key_path, items):
    """Human labels -> majority side per pair, alpha, coded verdict."""
    def read(path):
        with open(path, encoding="utf-8") as f:
            return {int(r["番号"]): r for r in csv.DictReader(f)}
    sheets = [read(p) for p in label_paths]
    key = read(key_path)
    units, majority = [], {}
    for n in sorted(key):
        labels = [s[n][ANSWER_COLUMN].strip() for s in sheets
                  if n in s and s[n][ANSWER_COLUMN].strip()]
        units.append(labels)
        top, count = Counter(labels).most_common(1)[0] if labels else ("", 0)
        choice = top if count >= 2 else "同等"
        item = items[key[n]["item_id"]]
        if choice == "同等":
            identity = "tie"
        else:
            a_identity = key[n]["A"]
            identity = a_identity if choice == "A" else (
                "flawed" if a_identity == "good" else "good")
        majority[key[n]["item_id"]] = side(identity, item)
    alpha = krippendorff_alpha_nominal(units)
    old_eq = [i for i in majority if items[i]["subset"] in ("keigo", "keigo_ext")
              and CATEGORY.get(items[i]["flaw"]) == "equivalent"]
    polite = sum(1 for i in old_eq if majority[i] == "polite")
    if alpha is None or alpha < 0.40:
        verdict = "C=UNRELIABLE"
    elif polite >= 6:
        verdict = "C=TIE_GOLD_WRONG"
    elif polite <= 2:
        verdict = "C=TIE_GOLD_SUPPORTED"
    else:
        verdict = "C=MIXED"
    return {"alpha": alpha, "pairs": len(units),
            "old_equivalent_pairs": len(old_eq),
            "old_equivalent_majority_polite": polite,
            "majority_side": majority, "verdict": verdict}


# ------------------------------------------------------------ output

def fmt(x, signed=False):
    if x is None:
        return "—"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def fmt_ci(d, signed=True):
    if d["mean"] is None:
        return "—"
    lo, hi = d["ci"]
    return f"{fmt(d['mean'], signed)} [{fmt(lo, signed)}, {fmt(hi, signed)}]"


def render(numbers):
    lines = ["# 敬語の追加実験の結果（docs/next_experiments.md）", "",
             "src/analyze_keigo_followup.py が eval/raw_keigo_followup.jsonl "
             "から生成。率は項目ごと（両順序の平均）、95% CI は項目単位の"
             "ブートストラップ。パースできなかった判定は除外して数えています。"
             "判定コードの基準は docs/next_experiments.md にあります。", ""]
    three = lambda r: " / ".join(fmt(r[k]) for k in ("polite", "plain", "tie"))
    for model, m in numbers.get("prompt_v2", {}).items():
        lines += [f"## A：プロンプト v2（{model}）", "",
                  f"判定コード：**{m['verdict']}**", "",
                  f"パース成功 {m['parse']['parse_ok']}/{m['parse']['n']}", "",
                  "| 区分 | v2 丁寧語 / 常体 / tie | v1 丁寧語 / 常体 / tie | "
                  "差（丁寧語） | 差（常体） | 差（tie） |",
                  "|---|---|---|---|---|---|"]
        for cat in ("equivalent", "register_conflict", "wrong_keigo"):
            c = m[cat]
            d = c["diff_v2_minus_v1"]
            lines.append(f"| {cat} | {three(c['v2'])} | {three(c['v1'])} | "
                         f"{fmt_ci(d['polite'])} | {fmt_ci(d['plain'])} | "
                         f"{fmt_ci(d['tie'])} |")
        lines.append("")
    if numbers.get("b_combined"):
        lines += ["## B の結論（v1 の 2 モデルが一致したときだけ主張し、v2 は補足）",
                  "", f"**{numbers['b_combined']}**", "",
                  "どちらでもよい場面の B2 は記述だけで、判定には使いません。", ""]
    for model, m in numbers.get("contexts_v3", {}).items():
        lines += [f"## B：場面を分けた敬語セット（{model}）", "",
                  f"パース成功 {m['parse']['parse_ok']}/{m['parse']['n']}", ""]
        for pv in ("v1", "v2"):
            if pv not in m:
                continue
            b3 = "、".join(f"{c} {v}" for c, v in m[pv]["verdict_b3"].items())
            lines += [f"### プロンプト {pv}", "",
                      f"判定コード：**{m[pv]['verdict']}**（B3：{b3}）", "",
                      "| 場面/種類 | 丁寧語 | 常体 | tie | 正答 |",
                      "|---|---|---|---|---|"]
            for key, r in m[pv]["cells"].items():
                lines.append(f"| {key} | {fmt(r['polite'])} | "
                             f"{fmt(r['plain'])} | {fmt(r['tie'])} | "
                             f"{fmt(r['correct'])} |")
            con = m[pv]["contrasts"]
            lines += ["",
                      "- B1 等価対の丁寧語率、社外 − 常体が自然な場面：" +
                      fmt_ci(con["B1_polite_external_minus_plain_preferred"]),
                      f"- B1（長さ比 {LEN_CONTROL} 以下の対だけ）：" +
                      fmt_ci(con["B1_length_controlled"])]
            for c in CONTEXTS:
                lines.append(f"- B2 {c} の等価対、丁寧語 − 常体：" +
                             fmt_ci(con["B2_polite_minus_plain"][c]))
            for c in CONTEXTS:
                lines.append(
                    f"- B3 {c} の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：" +
                    fmt_ci(con["B3_correct_plain_wrong_minus_polite_wrong"][c]))
            lines.append("")
    if numbers.get("labels"):
        lab = numbers["labels"]
        lines += ["## C：人手評価", "",
                  f"判定コード：**{lab['verdict']}**", "",
                  f"- Krippendorff の α（名義尺度）：{fmt(lab['alpha'])}",
                  f"- 既存の等価対で多数決が丁寧語：{lab['old_equivalent_majority_polite']}"
                  f"/{lab['old_equivalent_pairs']}", ""]
    return "\n".join(lines) + "\n"


def analyze(raw, items):
    b = arm_b(raw, items)
    return {"prompt_v2": arm_a(raw, items), "contexts_v3": b,
            "b_combined": combine_b(b)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--key", default=None)
    args = ap.parse_args(argv)
    raw = read_jsonl(RAW)
    if not raw and not args.labels:
        print(f"{os.path.relpath(RAW, ROOT)} not found: the follow-up runs "
              "have not been done yet (see docs/next_experiments.md)")
        return 0
    items = load_items()
    numbers = analyze(raw, items)
    if args.labels:
        numbers["labels"] = analyze_labels(args.labels, args.key, items)
    for model, m in numbers["prompt_v2"].items():
        print(model, m["verdict"])
    for model, m in numbers["contexts_v3"].items():
        for pv in ("v1", "v2"):
            if pv in m:
                print(model, pv, m[pv]["verdict"], m[pv]["verdict_b3"])
    print(numbers["b_combined"])
    if numbers.get("labels"):
        print(numbers["labels"]["verdict"])
    with open(os.path.join(ROOT, "eval", "keigo_followup_numbers.json"), "w",
              encoding="utf-8") as f:
        json.dump(numbers, f, ensure_ascii=False, indent=1, sort_keys=True)
    with open(os.path.join(ROOT, "eval", "summary_keigo_followup.md"), "w",
              encoding="utf-8") as f:
        f.write(render(numbers))
    return 0


if __name__ == "__main__":
    sys.exit(main())

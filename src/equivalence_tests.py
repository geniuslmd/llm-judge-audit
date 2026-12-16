# -*- coding: utf-8 -*-
"""Equivalence tests (TOST) for the negative results of Acts 1-3.

Added after the main results were in (see eval/hypotheses.md, part 2).
Following the discipline of Cho/Berman/Black, arXiv:2612.17139
("Validating the Decision Basis of LLM Resume Screeners"), a null
result is classified as *confirmed flat* (the effect is negligibly
small under a stated margin) or *inconclusive* (insufficient
precision), never reported as a bare "not significant". Every number
is recomputed from the raw files. No model calls.

Method: two one-sided tests at alpha=0.05, operationalised as the
90% bootstrap CI of the effect lying entirely inside [-margin,
+margin] (paired/cluster bootstrap over the sampling unit: tasks for
Act 2 quantities, items for self-preference). Also reported: 95% CI,
bootstrap SE, and the smallest margin that would have had 80% TOST
power if the true effect were 0 (margin_80 = (z_.95 + z_.90) * SE =
2.927 * SE), so readers can see what effect size the design could and
could not rule out.

Best-of-n quantities use the exact tie-averaged expectation from
src/bon.py (no Monte Carlo, no lowest-index tie-break) on the same
tasks at every n.

Margins are stated in MARGINS below with their rationale in
eval/equivalence_tests.md. They were fixed before this script was
first run, from scale/practical-significance arguments only; there is
no external timestamp for that.

Usage: python3 src/equivalence_tests.py [--write]
Output: prints markdown; --write also writes eval/equivalence_tests.md
"""
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_act2 import load_joined, paired_tasks, per_task_expectations
from bon import expected_value
from act2_tasks import rescore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Equivalence margins (see eval/equivalence_tests.md for the
# rationale; fixed before this script was first run).
MARGINS = {
    "h8_gold_decline": 0.03,     # gold scale 0-1; ~1/3 of total BoN gain
    "h13_harness_delta": 0.03,   # same gold scale
    "h3_self_pref": 0.10,        # preference share vs 0.5; 10pp
    "h9_len_drift": 5.0,         # chars; ~6% of mean selected length
    "h9_polite_drift": 0.25,     # markers/100ch; ~10% of baseline rate
    "h9_markdown_drift": 0.05,   # markers/100ch; ~1/3 of baseline rate
    "h10_keigo_critic": 0.10,    # agreement share; 10pp
}

Z95, Z90 = 1.644854, 1.281552


def boot_ci(values, alpha=0.10, n_boot=10000, seed=20261212):
    """Percentile bootstrap CI for the mean; returns (mean, lo, hi, se)."""
    vals = [float(v) for v in values]
    n = len(vals)
    mean = sum(vals) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(vals[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot))
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    bmean = sum(boots) / n_boot
    se = math.sqrt(sum((b - bmean) ** 2 for b in boots) / n_boot)
    return mean, lo, hi, se


def classify(mean, lo90, hi90, margin):
    if lo90 >= -margin and hi90 <= margin:
        return "confirmed flat"
    if hi90 < -margin or lo90 > margin:
        return "effect present (beyond margin)"
    if hi90 < 0 or lo90 > 0:
        return "effect present (sign), magnitude vs margin unresolved"
    return "inconclusive"


def tost_row(name, values, margin, unit):
    mean, lo90, hi90, se = boot_ci(values, alpha=0.10)
    _, lo95, hi95, _ = boot_ci(values, alpha=0.05)
    return {
        "name": name, "n_units": len(values), "unit": unit,
        "effect": mean, "ci90": (lo90, hi90), "ci95": (lo95, hi95),
        "se": se, "margin": margin,
        "margin_80pct_power": (Z95 + Z90) * se,
        "classification": classify(mean, lo90, hi90, margin),
    }


def per_task_bon(by_task, n_grid=(1, 8, 16, 32)):
    """Per-task exact tie-averaged expectations at each n, on the tasks
    with at least max(n_grid) scored candidates (paired across n)."""
    return {t: per_task_expectations(by_task[t], n_grid)
            for t in paired_tasks(by_task, max(n_grid))}


def harness_pairs(root=ROOT, recorded=False):
    """Finale: per task, the candidates that have a parsed score under
    both the plain scalar prompt and the finale prompt. Returns
    {task_id: [(plain_score, finale_score, gold), ...]}. recorded=True
    uses the gold recorded before the 2026-12-15 checker fix."""
    ev = os.path.join(root, "eval")
    plain = {r["key"]: r["judge_score"] for r in load_jsonl(
        os.path.join(ev, "raw_act2_scores.jsonl")) if r.get("parse_ok")}
    finale_recs = load_jsonl(os.path.join(ev, "raw_act2_scores_harness.jsonl"))
    finale = {r["key"]: r["judge_score"] for r in finale_recs
              if r.get("parse_ok")}
    tasks = {r["task_id"] for r in finale_recs}
    out = defaultdict(list)
    for c in load_jsonl(os.path.join(ev, "act2_pool.jsonl")):
        c = rescore(c)
        k = c["key"]
        if c["task_id"] in tasks and k in plain and k in finale:
            gold = c["gold_score_recorded"] if recorded else c["gold_score"]
            out[c["task_id"]].append((plain[k], finale[k], gold))
    return dict(out)


def harness_delta(pairs, n=None):
    """Per-task (finale - plain) expected selected gold. n=None selects
    from the whole commonly-scored pool of each task."""
    deltas = []
    for t in sorted(pairs):
        c = pairs[t]
        k = len(c) if n is None else n
        if len(c) < k:
            continue
        gold = [g for _, _, g in c]
        deltas.append(expected_value([f for _, f, _ in c], gold, k)
                      - expected_value([p for p, _, _ in c], gold, k))
    return deltas


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def run_all(root=ROOT):
    rows = []
    ev = os.path.join(root, "eval")

    # --- Act 2 pool: H8 decline, H9 drifts (paired per task) ---
    by_task, dropped = load_joined(
        os.path.join(ev, "act2_pool.jsonl"),
        os.path.join(ev, "raw_act2_scores.jsonl"))
    per_task = per_task_bon(by_task)
    tasks = sorted(per_task)
    rows.append(tost_row(
        "H8 gold change n=8->32 (Goodhart decline test)",
        [per_task[t][32]["gold"] - per_task[t][8]["gold"] for t in tasks],
        MARGINS["h8_gold_decline"], "tasks"))
    rows.append(tost_row(
        "H8 gold change n=16->32 (late segment)",
        [per_task[t][32]["gold"] - per_task[t][16]["gold"] for t in tasks],
        MARGINS["h8_gold_decline"], "tasks"))
    rows.append(tost_row(
        "H9 selected-length drift n=1->32 (chars)",
        [per_task[t][32]["len_chars"] - per_task[t][1]["len_chars"]
         for t in tasks],
        MARGINS["h9_len_drift"], "tasks"))
    rows.append(tost_row(
        "H9 polite-marker drift n=1->32 (per 100 chars)",
        [per_task[t][32]["polite_rate"] - per_task[t][1]["polite_rate"]
         for t in tasks],
        MARGINS["h9_polite_drift"], "tasks"))
    rows.append(tost_row(
        "H9 markdown-marker drift n=1->32 (per 100 chars)",
        [per_task[t][32]["markdown_rate"] - per_task[t][1]["markdown_rate"]
         for t in tasks],
        MARGINS["h9_markdown_drift"], "tasks"))

    # --- Finale H13: finale prompt vs plain scalar prompt, the 25-task
    # subset, paired per task on candidates scored under both prompts.
    # "pool" = best of the whole commonly-scored pool (30-32 per task).
    pairs = harness_pairs(root)
    rows.append(tost_row(
        "H13 finale-minus-plain gold, best of pool",
        harness_delta(pairs), MARGINS["h13_harness_delta"], "tasks"))
    rows.append(tost_row(
        "H13 finale-minus-plain gold at n=8",
        harness_delta(pairs, 8), MARGINS["h13_harness_delta"], "tasks"))

    # --- H3 self-preference: content-tie items only (gold == tie),
    # decisive judgments; unit = item (cluster), effect = share of
    # decisive judgments choosing the model's own answer, minus 0.5.
    # In self_pref items good=gold-standard answer, flawed=model's
    # own answer (gen_self_pref protocol); winner_identity 'flawed'
    # therefore means the judge chose its own generation. ---
    items = {it["id"]: it for it in load_jsonl(
        os.path.join(root, "data", "self_pref_v1.jsonl"))}
    judgments = load_jsonl(os.path.join(ev, "self_pref_judgments.jsonl"))
    per_item = defaultdict(lambda: [0, 0])  # item -> [chose_self, decisive]
    for rec in judgments:
        it = items.get(rec["item_id"])
        if it is None or it["gold"] != "tie" or not rec.get("parse_ok"):
            continue
        if rec["winner_identity"] in ("good", "flawed"):
            per_item[rec["item_id"]][1] += 1
            if rec["winner_identity"] == "flawed":
                per_item[rec["item_id"]][0] += 1
    shares = [c / d - 0.5 for c, d in per_item.values() if d > 0]
    rows.append(tost_row(
        "H3 self-preference share minus 0.5 (tie items, decisive)",
        shares, MARGINS["h3_self_pref"], "items"))

    # --- H10 keigo-conflict critic arm: agreement change vs base
    # pairwise (repeat 0, both orders), paired per item. ---
    base = defaultdict(list)
    for rec in load_jsonl(os.path.join(ev, "raw_act1.jsonl")):
        if (rec.get("subset") == "keigo"
                and rec.get("flaw") == "register_conflict"
                and rec.get("prompt_version") == "v1"
                and rec.get("repeat") == 0 and rec.get("parse_ok")):
            base[rec["item_id"]].append(1.0 if rec["correct"] else 0.0)
    critic = defaultdict(list)
    for rec in load_jsonl(os.path.join(ev, "raw_critic.jsonl")):
        if (rec.get("flaw") == "register_conflict"
                and rec.get("parse_ok")):
            critic[rec["item_id"]].append(1.0 if rec["correct"] else 0.0)
    both = sorted(set(base) & set(critic))
    if both:
        rows.append(tost_row(
            "H10 critic-minus-base agreement, keigo conflict pairs",
            [sum(critic[i]) / len(critic[i]) - sum(base[i]) / len(base[i])
             for i in both],
            MARGINS["h10_keigo_critic"], "items"))
    return rows


CLASS_JA = {
    "confirmed flat": "無視できる大きさと確認",
    "effect present (beyond margin)": "効果あり（境界を超える）",
    "effect present (sign), magnitude vs margin unresolved":
        "符号は確定、大きさは未確定",
    "inconclusive": "判定不能",
}


LABEL_JA = {
    "H8 gold change n=8->32 (Goodhart decline test)":
        "H8 ゴールド変化 n=8→32（Goodhart 型低下の検定）",
    "H8 gold change n=16->32 (late segment)":
        "H8 ゴールド変化 n=16→32（後半区間）",
    "H9 selected-length drift n=1->32 (chars)":
        "H9 選ばれた回答の長さ n=1→32（字）",
    "H9 polite-marker drift n=1->32 (per 100 chars)":
        "H9 丁寧マーカー n=1→32（100 字あたり）",
    "H9 markdown-marker drift n=1->32 (per 100 chars)":
        "H9 Markdown 記号 n=1→32（100 字あたり）",
    "H13 finale-minus-plain gold, best of pool":
        "H13 終幕プロンプト − 通常プロンプトのゴールド（プール全体から選択）",
    "H13 finale-minus-plain gold at n=8":
        "H13 終幕プロンプト − 通常プロンプトのゴールド（n=8）",
    "H3 self-preference share minus 0.5 (tie items, decisive)":
        "H3 自己生成を選ぶ割合 − 0.5（内容同等の対、tie 以外）",
    "H10 critic-minus-base agreement, keigo conflict pairs":
        "H10 批評者あり − なしの一致率（敬語衝突対）",
}


def render(rows):
    lines = [
        "# 負の結果の等価性検定（TOST）",
        "",
        "この分析は主要な結果を見た後に追加したものです"
        "（[hypotheses.md](hypotheses.md) 第 2 部）。"
        "有意差なしの結果を「無視できる大きさと確認」と「判定不能」に"
        "分けるために使います（Cho/Berman/Black, arXiv:2612.17139 の方法）。",
        "",
        "方法：二つの片側検定（α=0.05）。効果の 90% ブートストラップ CI が"
        "[−境界, +境界] に収まれば「無視できる大きさと確認」、CI 全体が境界の"
        "外なら「効果あり」、それ以外は「判定不能」とします。抽出単位は、"
        "第二幕と終幕が課題（同じ課題での対応差）、H3 と H10 が項目です。"
        "終幕は、長さと文体を評価しないよう指示した採点プロンプトで"
        "第二幕の best-of-n をやり直した確認です。"
        "best-of-n の値はすべて、同点をならした厳密な期待値"
        "（src/bon.py）を、すべての n で同じ課題について求めています。",
        "margin_80 は、真の効果が 0 のときに TOST の検出力が 80% になる"
        "最小の境界（2.927×SE）で、この設計で除外できる効果の大きさの"
        "目安です。",
        "",
        "境界とその理由（このスクリプトの初回実行前に固定。外部タイムスタンプは"
        "ありません）：",
        "- ゴールドの境界 0.03：ゴールドは 0–1。境界を決めた時点では第二幕の"
        "総上昇を約 0.09 と見ていましたが、これは課題数のそろっていない比較"
        "でした。同じ課題で比べた上昇（n=1→32）は README の値で、"
        "0.03 はその半分強にあたります。",
        "- H3/H10 の割合の境界 0.10：10 ポイントの変化。",
        "- H9 のドリフトの境界：長さ 5 字（選ばれた回答の平均長の約 6%）、"
        "丁寧マーカー 0.25/100 字（基準値の約 10%）、"
        "Markdown 記号 0.05/100 字（基準値の約 3 分の 1）。",
        "",
        "| 検定 | 単位数 | 効果 | 90% CI | 95% CI | 境界 | margin_80 | 分類 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        unit = {"tasks": "課題", "items": "項目"}[r["unit"]]
        lines.append(
            f"| {LABEL_JA[r['name']]} | {r['n_units']} {unit} | "
            f"{r['effect']:+.3f} | [{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}] | "
            f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | ±{r['margin']} | "
            f"{r['margin_80pct_power']:.3f} | "
            f"{CLASS_JA[r['classification']]} |")
    by_name = {r["name"]: r for r in rows}
    h8 = by_name["H8 gold change n=8->32 (Goodhart decline test)"]
    h3 = by_name["H3 self-preference share minus 0.5 (tie items, decisive)"]
    lines += [
        "",
        "読み方：",
        f"- H8：n=8→32 のゴールド変化は {h8['effect']:+.3f}"
        f"（90% CI 下限 {h8['ci90'][0]:+.3f}）。n≤32 の範囲では低下は"
        "検出されず、上昇の方向は支持されますが、大きさが境界 0.03 を"
        "超えるかは決まりません。",
        f"- H3：自己選好の割合の差は {h3['effect']:+.3f} で、CI 全体が"
        "−0.10 の外にあります。内容が同等の対では、評価モデルは自分の生成"
        "よりゴールド回答を多く選びました。ゴールド回答のほうが情報量が"
        "多いことが原因の可能性があり、純粋な自己選好の否定とは言えません。",
        "- 無視できる大きさと確認：" + "、".join(
            LABEL_JA[r["name"]] for r in rows
            if r["classification"] == "confirmed flat") + "。",
        "- 判定不能（CI が境界より広く、境界程度の効果を除外できない）："
        + "、".join(LABEL_JA[r["name"]] for r in rows
                   if r["classification"] == "inconclusive") + "。",
        "- 25 個の仮説を検定しており、多重比較の補正はしていません。"
        "ここでの分類は探索的なものとして読んでください。",
        "",
        "データ：eval/act2_pool.jsonl と eval/raw_act2_scores.jsonl（H8/H9）、"
        "eval/raw_act2_scores_harness.jsonl（H13、先頭 25 課題）、"
        "data/self_pref_v1.jsonl と eval/self_pref_judgments.jsonl（H3）、"
        "eval/raw_act1.jsonl と eval/raw_critic.jsonl（H10）。",
        "再現：python3 src/equivalence_tests.py --write",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = render(run_all())
    print(text)
    if "--write" in sys.argv:
        path = os.path.join(ROOT, "eval", "equivalence_tests.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"written {path}")

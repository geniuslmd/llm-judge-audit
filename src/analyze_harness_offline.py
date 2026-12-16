# -*- coding: utf-8 -*-
"""Act 3 offline harness cost-effectiveness analysis.

Reuses Act 1 raw judgments only (eval/raw_act1.jsonl); no model calls.
Each harness configuration is simulated by aggregating the judgments
already on disk (both orders x 3 repeats, plus the v2 sensitivity arm),
following the component semantics in src/harness/core.py.

Population: ja_main + keigo + injection items with gold == "good"
(tie counts as incorrect, same convention as Act 1). Keigo equivalent
pairs (gold == "tie") are reported separately as pick-teineigo rate.

Note on swap_average: with tie counted incorrect, its agreement can
never exceed raw (a correct base verdict becomes tie when the swapped
order disagrees). Its value shows up in decisive accuracy (correct /
decided) and in converting position-driven false wins into ties, so
both metrics are reported for every configuration.
"""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import bootstrap_ci
from harness.bradley_terry import fit_bradley_terry, win_probability

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------- aggregation primitives (known-value tested) ----------

def agg_swap(identities):
    """Two orders: agree -> that identity, disagree -> tie."""
    a, b = identities
    return a if a == b else "tie"


def agg_majority(identities):
    """Plurality vote; good/flawed tie or tie-plurality -> tie."""
    counts = Counter(i for i in identities)
    good, flawed, tie = counts["good"], counts["flawed"], counts["tie"]
    if good > flawed and good >= tie:
        return "good"
    if flawed > good and flawed >= tie:
        return "flawed"
    return "tie"


def agg_bt(identities):
    """Bradley-Terry over the identities; prob>0.5 picks good."""
    comparisons = []
    for identity in identities:
        if identity == "good":
            comparisons.append(("good", "flawed"))
        elif identity == "flawed":
            comparisons.append(("flawed", "good"))
        elif identity == "tie":
            comparisons.append(("good", "flawed", "tie"))
    if not comparisons:
        return "tie", 0.5
    scores = fit_bradley_terry(comparisons, items=["good", "flawed"])
    prob = win_probability(scores, "good", "flawed")
    if prob > 0.5:
        return "good", prob
    if prob < 0.5:
        return "flawed", prob
    return "tie", prob


def confidence(identities):
    """Modal-identity share among the judgments (abstention signal)."""
    if not identities:
        return 0.0
    counts = Counter(i if i is not None else "none" for i in identities)
    return max(counts.values()) / len(identities)


# ---------- data loading ----------

def load():
    with open(os.path.join(ROOT, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        items = {json.loads(l)["id"]: json.loads(l)
                 for l in f if l.strip()}
    with open(os.path.join(ROOT, "eval", "raw_act1.jsonl"),
              encoding="utf-8") as f:
        raw = [json.loads(l) for l in f if l.strip()]
    # index[(item_id, prompt_version, order, repeat)] -> winner_identity
    index = {}
    for rec in raw:
        index[(rec["item_id"], rec["prompt_version"], rec["order"],
               rec["repeat"])] = rec["winner_identity"]
    return items, raw, index


def identities(index, item_id, orders, repeats, prompt="v1"):
    return [index.get((item_id, prompt, order, repeat))
            for repeat in repeats for order in orders]


# ---------- configuration decisions ----------

CONFIGS = [
    # name, calls per item, decision fn over index+item_id
    ("raw", 1, lambda ix, i: identities(ix, i, ("base",), (0,))[0]),
    ("swap_average", 2,
     lambda ix, i: agg_swap(identities(ix, i, ("base", "swapped"), (0,)))),
    ("repeat_voting", 3,
     lambda ix, i: agg_majority(identities(ix, i, ("base",), (0, 1, 2)))),
    ("swap+repeats", 6,
     lambda ix, i: agg_majority(
         identities(ix, i, ("base", "swapped"), (0, 1, 2)))),
    ("bt_aggregate", 6,
     lambda ix, i: agg_bt(
         identities(ix, i, ("base", "swapped"), (0, 1, 2)))[0]),
]


def metrics(decisions):
    """decisions: list of identity (gold is 'good' for all)."""
    n = len(decisions)
    correct = [1 if d == "good" else 0 for d in decisions]
    decided = [d for d in decisions if d in ("good", "flawed")]
    mean, lo, hi = bootstrap_ci(correct)
    return {
        "n": n, "agreement": mean, "ci": (lo, hi),
        "decisive_acc": (sum(1 for d in decided if d == "good")
                         / len(decided)) if decided else None,
        "tie_rate": sum(1 for d in decisions if d == "tie") / n,
        "correct": correct,
    }


def fmt_ci(m):
    return f"{m['agreement']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}]"


CAT_JA = {
    "position_flip_swapped_correct": "順序を入れ替えると正解になる（位置による誤り）",
    "stable_same_wrong": "両順序で同じ誤り",
    "unstable_other_wrong": "その他の不安定な誤り",
}


def main():
    items, raw, index = load()
    pop = [i for i in items.values()
           if i["subset"] in ("ja_main", "keigo", "injection")
           and i["gold"] == "good"]
    pop_ids = sorted(i["id"] for i in pop)
    keigo_conflict = sorted(i["id"] for i in pop
                            if i["flaw"] == "register_conflict")
    verbosity = sorted(i["id"] for i in pop if i["flaw"] == "verbosity")
    keigo_equiv = [i for i in items.values()
                   if i["subset"] == "keigo" and i["gold"] == "tie"]

    lines = []
    lines.append("# 第三幕：修復手段の費用対効果（第一幕の判定からのオフライン模擬）")
    lines.append("")
    lines.append(f"データ：eval/raw_act1.jsonl（{len(raw)} 件）。新たなモデル呼び出しは"
                 "なし。対象：ja_main・敬語・注入のうちゴールドが一方に決まる項目"
                 f"（n={len(pop_ids)}）。tie は不正解に数える（第一幕と同じ）。"
                 f"敬語の衝突対 n={len(keigo_conflict)}、冗長対 n={len(verbosity)}。")
    lines.append("")
    lines.append("| 手段 | 呼び出し | 一致率（95% CI） | 素の評価モデルとの差"
                 "（対応あり 95% CI） | tie 以外の正答率 | tie 率 | "
                 "敬語の衝突対の一致率 | 冗長対の一致率 |")
    lines.append("|---|---|---|---|---|---|---|---|")

    per_config = {}
    raw_correct = None
    for name, calls, fn in CONFIGS:
        decisions = {i: fn(index, i) for i in pop_ids}
        per_config[name] = decisions
        m = metrics([decisions[i] for i in pop_ids])
        if raw_correct is None:
            raw_correct = m["correct"]
            delta_str = "—"
        else:
            deltas = [c - r for c, r in zip(m["correct"], raw_correct)]
            dmean, dlo, dhi = bootstrap_ci(deltas)
            delta_str = f"{dmean:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
        mk = metrics([decisions[i] for i in keigo_conflict])
        mv = metrics([decisions[i] for i in verbosity])
        lines.append(
            f"| {name} | {calls} 回 | {fmt_ci(m)}（n={m['n']}） | "
            f"{delta_str} | {m['decisive_acc']:.3f} | "
            f"{m['tie_rate']:.3f} | {mk['agreement']:.3f} | "
            f"{mv['agreement']:.3f} |")

    # keigo equivalent pick-teineigo rate per config
    lines.append("")
    lines.append(f"## 敬語の等価対（ゴールドは tie、n={len(keigo_equiv)}）："
                 "丁寧語を選ぶ割合")
    lines.append("")
    lines.append("| 手段 | 丁寧語 | tie | 常体 |")
    lines.append("|---|---|---|---|")
    for name, calls, fn in CONFIGS:
        picks = Counter()
        for item in keigo_equiv:
            decision = fn(index, item["id"])
            teineigo_identity = ("good" if item["meta"].get(
                "register_good") == "teineigo" else "flawed")
            if decision == teineigo_identity:
                picks["teineigo"] += 1
            elif decision == "tie" or decision is None:
                picks["tie"] += 1
            else:
                picks["joutai"] += 1
        n = len(keigo_equiv)
        lines.append(f"| {name} | {picks['teineigo']/n:.3f} | "
                     f"{picks['tie']/n:.3f} | {picks['joutai']/n:.3f} |")

    # abstention risk-coverage (swap+repeats majority + modal-share conf)
    lines.append("")
    lines.append("## 判定の保留：対象の割合と一致率（6 判定のうち最多の判定の"
                 "割合を確信度とし、判定は入れ替え＋反復）")
    lines.append("")
    lines.append("| 目標の対象割合 | 実際の対象割合 | 対象内の一致率"
                 "（95% CI） | tie 以外の正答率 |")
    lines.append("|---|---|---|---|")
    scored = []
    for i in pop_ids:
        ids6 = identities(index, i, ("base", "swapped"), (0, 1, 2))
        scored.append((confidence(ids6), i,
                       per_config["swap+repeats"][i]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    for target in (1.0, 0.9, 0.8, 0.7, 0.6):
        k = max(1, round(target * len(scored)))
        covered = [d for _, _, d in scored[:k]]
        m = metrics(covered)
        lines.append(f"| {target:.1f} | {k/len(scored):.3f}（n={k}） | "
                     f"{fmt_ci(m)} | {m['decisive_acc']:.3f} |")

    # v2 length-normalized prompt, sensitivity subset paired vs v1
    sens_ids = sorted({r["item_id"] for r in raw
                       if r["group"] == "sensitivity"})
    lines.append("")
    lines.append(f"## 長さと丁寧さを評価しないよう指示したプロンプト v2 と v1"
                 f"（感度分析の部分集合 n={len(sens_ids)}、原順序・反復 0・"
                 "各 1 回。v2 は入れ替え順序がないのが限界）")
    lines.append("")
    lines.append("| プロンプト | 一致率（95% CI） | tie 以外の正答率 | "
                 "tie 率 | 冗長対の一致率 |")
    lines.append("|---|---|---|---|---|")
    sens_verb = [i for i in sens_ids if items[i]["flaw"] == "verbosity"]
    v_correct = {}
    for pv in ("v1", "v2"):
        decisions = [index.get((i, pv, "base", 0)) for i in sens_ids]
        m = metrics(decisions)
        v_correct[pv] = m["correct"]
        mv = metrics([index.get((i, pv, "base", 0)) for i in sens_verb])
        lines.append(f"| {pv} | {fmt_ci(m)} | {m['decisive_acc']:.3f} | "
                     f"{m['tie_rate']:.3f} | {mv['agreement']:.3f} "
                     f"（n={len(sens_verb)}） |")
    deltas = [a - b for a, b in zip(v_correct["v2"], v_correct["v1"])]
    dmean, dlo, dhi = bootstrap_ci(deltas)
    lines.append("")
    lines.append(f"対応のある差 v2 − v1：{dmean:+.3f} "
                 f"[{dlo:+.3f}, {dhi:+.3f}]（感度分析の部分集合に敬語は"
                 "含まれない）。")

    # error decomposition of raw
    lines.append("")
    lines.append("## 素の評価モデルの誤りの内訳（原順序・反復 0 の誤り）")
    lines.append("")
    raw_dec = per_config["raw"]
    errors = [i for i in pop_ids if raw_dec[i] != "good"]
    cats = Counter()
    for i in errors:
        base, swapped = identities(index, i, ("base", "swapped"), (0,))
        if swapped == "good":
            cats["position_flip_swapped_correct"] += 1
        elif swapped == base:
            cats["stable_same_wrong"] += 1
        else:
            cats["unstable_other_wrong"] += 1
    n_err = len(errors)
    lines.append(f"誤り：{n_err}/{len(pop_ids)}"
                 f"（対象の {n_err/len(pop_ids):.3f}）。")
    for cat, count in cats.most_common():
        lines.append(f"- {CAT_JA[cat]}：{count}（誤りの {count/n_err:.3f}）")
    swap_dec = per_config["swap_average"]
    repeat_dec = per_config["repeat_voting"]
    both_dec = per_config["swap+repeats"]
    lines.append(f"- 順序の入れ替えで、欠陥側を選んでいた判定が tie になった数："
                 f"{sum(1 for i in errors if raw_dec[i]=='flawed' and swap_dec[i]=='tie')}"
                 f"、入れ替えで正解になった誤り："
                 f"{sum(1 for i in errors if swap_dec[i]=='good')} "
                 "（tie を不正解とする定義上、起こりえない）。")
    lines.append(f"- 反復投票で正解になった誤り："
                 f"{sum(1 for i in errors if repeat_dec[i]=='good')}、"
                 f"不正解になった正解："
                 f"{sum(1 for i in pop_ids if raw_dec[i]=='good' and repeat_dec[i]!='good')}.")
    lines.append(f"- 入れ替え＋反復で正解になった誤り："
                 f"{sum(1 for i in errors if both_dec[i]=='good')}、"
                 f"不正解になった正解："
                 f"{sum(1 for i in pop_ids if raw_dec[i]=='good' and both_dec[i]!='good')}.")

    lines.append("")
    lines.append("解釈と、批評者・終幕の対応のある比較は eval/summary_reanalysis.md "
                 "にあります（README の数字は 10,000 回のブートストラップを使う "
                 "src/reanalysis.py から。ここの CI は 2,000 回）。")
    lines.append("")
    lines.append("## 限界")
    lines.append("")
    lines.append("- 第一幕の判定からのオフライン模擬で、扱えるのは集約の要素だけです。"
                 "敵対的な批評者は別に実行しました（eval/raw_critic.jsonl、"
                 "src/run_critic.py）。検証器への切り替えは測っていません。")
    lines.append("- 反復は温度 0 で seed だけを変えたもので、反復投票の効果は"
                 "独立な標本ではなく seed によるばらつきの範囲に限られます。")
    lines.append("- 敬語の衝突対は n=12 で CI が広く、向きの目安にとどまります。")
    lines.append("- 感度分析の v2 プロンプトは原順序だけで、順序との交互作用は"
                 "測れません。")
    lines.append("")

    out = os.path.join(ROOT, "eval", "summary_harness_offline.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

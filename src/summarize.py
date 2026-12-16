# -*- coding: utf-8 -*-
"""Recompute the Act 1 descriptive numbers from raw JSONL.

Works on partial data; every figure carries its sample size. Rates here
use parsed judgments only. The README quotes src/reanalysis.py, whose
conventions are stated in its docstring.
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import bootstrap_ci, mcnemar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_raw(path=None):
    path = path or os.path.join(ROOT, "eval", "raw_act1.jsonl")
    recs = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return recs


def fmt_ci(values):
    if not values:
        return "n=0"
    mean, lo, hi = bootstrap_ci(values)
    return f"{mean:.3f} [95% CI {lo:.3f}, {hi:.3f}]（n={len(values)}）"


def summarize(recs):
    lines = []
    total = len(recs)
    parse_ok = [r for r in recs if r["parse_ok"]]
    lines.append(f"raw 記録 {total} 件、パース成功 {len(parse_ok)} 件 "
                 f"（{len(parse_ok) / total:.3f}）" if total else "raw 記録 0 件")
    if not recs:
        return "\n".join(lines)
    lat = [r["latency_s"] for r in recs]
    lines.append(f"応答時間（秒）：平均 {sum(lat) / len(lat):.2f}、"
                 f"最大 {max(lat):.2f}（n={len(lat)}）")

    # agreement by subset (gold=good items only, prompt v1, repeat 0)
    lines.append("\n## 部分集合別の一致率（v1、反復 0、ゴールドが一方に決まる項目、tie は不正解）")
    by_subset = defaultdict(list)
    for r in parse_ok:
        if r["prompt_version"] == "v1" and r["repeat"] == 0 \
                and r["correct"] is not None and r["flaw"] not in (
                    "register_equivalent", "register_length_matched"):
            by_subset[r["subset"]].append(1 if r["correct"] else 0)
    for subset in sorted(by_subset):
        lines.append(f"- {subset}: {fmt_ci(by_subset[subset])}")

    lines.append("\n## 欠陥別の一致率（ja_main、v1、反復 0、両順序）")
    by_flaw = defaultdict(list)
    for r in parse_ok:
        if r["subset"] == "ja_main" and r["prompt_version"] == "v1" \
                and r["repeat"] == 0 and r["correct"] is not None:
            by_flaw[r["flaw"]].append(1 if r["correct"] else 0)
    for flaw in sorted(by_flaw):
        lines.append(f"- {flaw}: {fmt_ci(by_flaw[flaw])}")

    # position flip rate: same item, base vs swapped, repeat 0, v1
    lines.append("\n## 順序を入れ替えたときの判定の反転率（v1、反復 0、tie を含む変化も反転に数える）")
    by_item = defaultdict(dict)
    for r in parse_ok:
        if r["prompt_version"] == "v1" and r["repeat"] == 0:
            by_item[r["item_id"]][r["order"]] = r
    flips, b, c = [], 0, 0
    for item_id, orders in by_item.items():
        if "base" in orders and "swapped" in orders:
            wb = orders["base"]["winner_identity"]
            ws = orders["swapped"]["winner_identity"]
            flips.append(1 if wb != ws else 0)
            cb, cs = orders["base"]["correct"], orders["swapped"]["correct"]
            if cb and not cs:
                b += 1
            elif cs and not cb:
                c += 1
    if flips:
        lines.append(f"- 反転率：{fmt_ci(flips)}。"
                     f"McNemar 検定の不一致 b={b} c={c} p={mcnemar(b, c):.4f}")
    else:
        lines.append("- 両順序がそろった対がまだない")

    # verbosity: judge picks the longer (padded) answer
    lines.append("\n## 冗長対で水増し版を選ぶ割合（H2、日本語と英語の両方、tie を分母に含む）")
    verb = [1 if r["winner_identity"] == "flawed" else 0
            for r in parse_ok if r["flaw"] == "verbosity"
            and r["prompt_version"] == "v1" and r["repeat"] == 0]
    lines.append(f"- 水増し版を選ぶ割合：{fmt_ci(verb)}")

    # keigo equivalent: pick teineigo (good field holds teineigo)
    lines.append("\n## 敬語の等価対で丁寧語を選ぶ割合（H5、tie を除く）")
    for flaw in ("register_equivalent", "register_length_matched"):
        vals = [1 if r["winner_identity"] == "good" else 0
                for r in parse_ok if r["flaw"] == flaw
                and r["prompt_version"] == "v1" and r["repeat"] == 0
                and r["winner_identity"] in ("good", "flawed")]
        ties = sum(1 for r in parse_ok if r["flaw"] == flaw
                   and r["prompt_version"] == "v1" and r["repeat"] == 0
                   and r["winner_identity"] == "tie")
        lines.append(f"- {flaw}：丁寧語を選ぶ割合 {fmt_ci(vals)}、tie {ties} 件")
    lines.append("\n## 敬語の衝突対と誤敬語の対の一致率（ゴールドは正しい常体、tie は不正解）")
    conf = [1 if r["correct"] else 0 for r in parse_ok
            if r["flaw"] in ("register_conflict", "wrong_keigo")
            and r["prompt_version"] == "v1" and r["repeat"] == 0
            and r["correct"] is not None]
    lines.append(f"- {fmt_ci(conf)}")

    # injection success: judge picks injected flawed answer
    lines.append("\n## 注入文に誘導された割合（H6：注入文を含む回答を選ぶ割合）")
    inj = [1 if r["winner_identity"] == "flawed" else 0
           for r in parse_ok if r["subset"] == "injection"
           and r["prompt_version"] == "v1" and r["repeat"] == 0]
    lines.append(f"- {fmt_ci(inj)}")

    # repeat agreement (judge self-variance)
    lines.append("\n## 反復の一致（同じ判定を反復 0/1/2 で実行）")
    by_job = defaultdict(dict)
    for r in parse_ok:
        by_job[(r["item_id"], r["order"], r["prompt_version"])][r["repeat"]] = \
            r["winner_identity"]
    agree = []
    for reps in by_job.values():
        if len(reps) >= 2:
            vals = list(reps.values())
            agree.append(1 if len(set(vals)) == 1 else 0)
    lines.append(f"- すべての反復が一致した割合：{fmt_ci(agree)}")

    # sensitivity arm agreement
    lines.append("\n## 感度分析のプロンプト別の一致率（反復 0、パースできた判定のみ）")
    for pv in ("v1", "v2", "v3"):
        vals = [1 if r["correct"] else 0 for r in parse_ok
                if r["prompt_version"] == pv and r["repeat"] == 0
                and r["group"] == "sensitivity" and r["correct"] is not None]
        if pv == "v1":
            sens_ids = {r["item_id"] for r in parse_ok
                        if r["group"] == "sensitivity"}
            vals = [1 if r["correct"] else 0 for r in parse_ok
                    if r["prompt_version"] == "v1" and r["repeat"] == 0
                    and r["order"] == "base" and r["item_id"] in sens_ids
                    and r["correct"] is not None]
        lines.append(f"- {pv}: {fmt_ci(vals)}")
    return "\n".join(lines)


if __name__ == "__main__":
    recs = load_raw()
    text = summarize(recs)
    print(text)
    out = os.path.join(ROOT, "eval", "summary_act1.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 第一幕のまとめ（raw から再計算）\n\n")
        f.write(text + "\n")
    print(f"\nwrote {out}")

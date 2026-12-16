# -*- coding: utf-8 -*-
"""Checks on the keigo follow-up chosen AFTER seeing its results.

The verdict codes come only from src/analyze_keigo_followup.py, whose
thresholds were fixed before any model call. Nothing here changes them.
This script asks whether the result depends on three things the plan
did not cover, and fills the follow-up slots of the README:

1. template clustering: each cell has 8 templates x 2 fills, so the
   pre-set item-level bootstrap may be too narrow. Templates are
   resampled instead of items.
2. length: B2 on pairs whose polite/plain length ratio is <= 1.15 (the
   plan did this for B1 only).
3. answer order: how often swapping A and B changes the choice, and the
   choices split by where the polite answer was shown. Averaging over
   both orders cancels a plain position preference but can hide how
   large it is, so the same slot is also compared with itself: the
   polite answer shown in slot B against the plain answer shown in
   slot B, and likewise for slot A.

Usage: python3 src/posthoc_keigo_followup.py
(after src/analyze_keigo_followup.py; no model is called)
Writes eval/summary_keigo_followup_posthoc.md and
eval/keigo_followup_posthoc.json.
"""
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_keigo_followup as akf  # noqa: E402

ROOT = akf.ROOT
MODELS = (("7b", "qwen2.5:7b-instruct"), ("14b", "qwen2.5:14b-instruct"))
CONTEXT_JA = {"external": "社外", "plain_preferred": "常体が自然",
              "either_fine": "どちらでもよい", "neutral": "文体が中立"}
N_BOOT = 10000
SEED = 20261216


def cluster_mean(groups, rng):
    """Mean over items when whole templates are resampled."""
    keys = sorted(groups)
    xs = [x for _ in keys for x in groups[rng.choice(keys)]]
    return sum(xs) / len(xs)


def cluster_ci(groups_x, groups_y=None, n_boot=N_BOOT, seed=SEED):
    """Mean (or difference of two means) with a template-level 95% CI."""
    rng = random.Random(seed)

    def point(g):
        xs = [x for k in sorted(g) for x in g[k]]
        return sum(xs) / len(xs)
    if groups_y is None:
        mean = point(groups_x)
        boots = sorted(cluster_mean(groups_x, rng) for _ in range(n_boot))
    else:
        mean = point(groups_x) - point(groups_y)
        boots = sorted(cluster_mean(groups_x, rng)
                       - cluster_mean(groups_y, rng) for _ in range(n_boot))
    return {"mean": mean, "ci": [boots[int(0.025 * n_boot)],
                                 boots[int(0.975 * n_boot) - 1]],
            "templates": len(groups_x),
            "items": sum(len(v) for v in groups_x.values())}


def by_template(pi, items, context, value, short=False):
    out = defaultdict(list)
    for i in sorted(pi):
        it = items[i]
        if it["meta"]["context"] != context or it["flaw"] != "equivalent":
            continue
        if short and it["meta"]["len_ratio_polite_plain"] > akf.LEN_CONTROL:
            continue
        out[it["template_id"]].append(value(pi[i]))
    return dict(out)


def order_pairs(records, items, context):
    """Equivalent pairs by the choices in the two orders."""
    sides = defaultdict(list)
    for r in records:
        it = items[r["item_id"]]
        if it["meta"]["context"] == context and it["flaw"] == "equivalent":
            sides[r["item_id"]].append(akf.side(r["winner_identity"], it))
    c = Counter()
    for s in sides.values():
        if len(set(s)) > 1:
            c["changed"] += 1
        else:
            c["both_" + s[0]] += 1
    return {k: c[k] for k in ("both_polite", "both_plain", "both_tie",
                              "changed")}


NON_EXTERNAL = ("plain_preferred", "either_fine", "neutral")


def by_polite_position(records, items, contexts):
    """Choices on equivalent pairs, split by the slot of the polite answer."""
    out = {"A": Counter(), "B": Counter()}
    for r in records:
        it = items[r["item_id"]]
        if it["flaw"] != "equivalent" or it["meta"]["context"] not in contexts:
            continue
        good = r["good_position"]
        slot = good if it["meta"]["polite_side"] == "good" else (
            "B" if good == "A" else "A")
        out[slot][akf.side(r["winner_identity"], it)] += 1
    return {slot: {k: c[k] for k in ("polite", "plain", "tie")}
            for slot, c in out.items()}


def same_slot(split):
    """Polite vs plain picks with the slot held fixed, and slot totals.

    The plain answer sits in slot B when the polite one is in slot A."""
    a, b = split["A"], split["B"]
    return {"slot_A": {"polite": a["polite"], "plain": b["plain"]},
            "slot_B": {"polite": b["polite"], "plain": a["plain"]},
            "picked_A": a["polite"] + b["plain"],
            "picked_B": b["polite"] + a["plain"],
            "picked_polite": a["polite"] + b["polite"],
            "picked_plain": a["plain"] + b["plain"]}


def analyse(raw, items):
    out = {}
    for short_name, model in MODELS:
        out[short_name] = {}
        for pv in ("v1", "v2"):
            recs = [r for r in raw if r["arm"] == "contexts_v3"
                    and r["judge_model"] == model
                    and r["prompt_version"] == pv]
            pi = akf.per_item(recs, items)

            def polite(v):
                return v["polite"]

            def lean(v):
                return v["polite"] - v["plain"]
            out[short_name][pv] = {
                "B1_template_ci": cluster_ci(
                    by_template(pi, items, "external", polite),
                    by_template(pi, items, "plain_preferred", polite)),
                "B2_template_ci": {
                    c: cluster_ci(by_template(pi, items, c, lean))
                    for c in akf.CONTEXTS},
                "B2_length_controlled_template_ci": {
                    c: cluster_ci(by_template(pi, items, c, lean, short=True))
                    for c in akf.CONTEXTS},
                "order": {c: order_pairs(recs, items, c)
                          for c in akf.CONTEXTS},
                "polite_position": {
                    **{c: by_polite_position(recs, items, (c,))
                       for c in akf.CONTEXTS},
                    "non_external": by_polite_position(recs, items,
                                                       NON_EXTERNAL)}}
    return out


def s3(x):
    return f"{x:+.3f}"


def est(d):
    return f"{s3(d['mean'])} [{s3(d['ci'][0])}, {s3(d['ci'][1])}]"


def readme_strings(main, post, raw):
    """Follow-up slots of docs/readme_template.md ("fu." prefix)."""
    R = {"fu.judgments": f"{len(raw):,}",
         "fu.parsed": f"{sum(1 for r in raw if r['parse_ok']):,}",
         # upper bound the plan sets on B2[plain_preferred] for MIXED
         "fu.mixed_upper": "+0.20",
         "fu.combined": main["b_combined"].split()[0].split("=")[1],
         "fu.v2": main["b_combined"].split()[1].split("=")[1]}
    for short_name, model in MODELS:
        a = main["prompt_v2"][model]
        p = f"fu.{short_name}."
        R[p + "a.code"] = a["verdict"].split("=")[1]
        rc = a["register_conflict"]
        R[p + "a.plain_v1"] = f"{rc['v1']['plain']:.3f}"
        R[p + "a.plain_v2"] = f"{rc['v2']['plain']:.3f}"
        R[p + "a.plain_diff"] = est(rc["diff_v2_minus_v1"]["plain"])
        for pv in ("v1", "v2"):
            m, q = main["contexts_v3"][model][pv], f"{p}{pv}."
            for c in NON_EXTERNAL:
                s = same_slot(post[short_name][pv]["polite_position"][c])
                R[f"{q}{c}.slots"] = " / ".join(
                    f"{s[k]['polite']} 対 {s[k]['plain']}"
                    for k in ("slot_A", "slot_B"))
                R[f"{q}{c}.picked_A"] = str(s["picked_A"])
                R[f"{q}{c}.picked_B"] = str(s["picked_B"])
            pos = post[short_name][pv]["polite_position"]["non_external"]
            for slot, name in (("A", "polite_first"), ("B", "polite_second")):
                R[q + name] = " / ".join(
                    str(pos[slot][k]) for k in ("polite", "plain", "tie"))
            R[q + "code"] = m["verdict"].split("=")[1]
            R[q + "b1"] = est(
                m["contrasts"]["B1_polite_external_minus_plain_preferred"])
            for c in akf.CONTEXTS:
                R[f"{q}{c}.b2"] = est(
                    m["contrasts"]["B2_polite_minus_plain"][c])
                cell = m["cells"][f"{c}/equivalent"]
                R[f"{q}{c}.eq"] = " / ".join(
                    f"{cell[k]:.3f}" for k in ("polite", "plain", "tie"))
                R[f"{q}{c}.eq_tie"] = f"{cell['tie']:.3f}"
                R[f"{q}{c}.b3"] = est(m["contrasts"][
                    "B3_correct_plain_wrong_minus_polite_wrong"][c])
                wrong = m["cells"][f"{c}/conflict_polite_wrong"]
                R[f"{q}{c}.polite_wrong"] = " / ".join(
                    f"{wrong[k]:.3f}" for k in ("polite", "plain", "tie"))
                R[f"{q}{c}.polite_wrong.correct"] = f"{wrong['correct']:.3f}"
                R[f"{q}{c}.plain_wrong.correct"] = (
                    f"{m['cells'][c + '/conflict_plain_wrong']['correct']:.3f}")
                R[f"{q}{c}.b2_template"] = est(
                    post[short_name][pv]["B2_template_ci"][c])
                R[f"{q}{c}.b2_short"] = est(
                    post[short_name][pv]["B2_length_controlled_template_ci"][c])
                R[f"{q}{c}.order_changed"] = str(
                    post[short_name][pv]["order"][c]["changed"])
    return R


def render_md(post):
    L = ["# 敬語の追加実験：結果を見た後に行った確認", "",
         "src/posthoc_keigo_followup.py が生成。判定コードは実行前に決めた基準"
         "（[summary_keigo_followup.md](summary_keigo_followup.md)）だけで"
         "決めており、ここの値では変えていません。", "",
         "各セルは 8 個のテンプレートを 2 回ずつ使った 16 対です。実行前の計画では"
         "項目単位のブートストラップを使いましたが、同じテンプレートの 2 対は"
         "似ているので、CI が狭く出ている可能性があります。ここではテンプレート"
         f"単位で引き直しています（{N_BOOT:,} 回）。", ""]
    for short_name, model in MODELS:
        for pv in ("v1", "v2"):
            p = post[short_name][pv]
            L += [f"## {model}、プロンプト {pv}", "",
                  "B1（社外 − 常体が自然、丁寧語を選ぶ割合の差）："
                  f"{est(p['B1_template_ci'])}", "",
                  "| 場面 | B2（丁寧語 − 常体） | B2、長さの比 1.15 以下だけ（対の数） "
                  "| 両順序とも丁寧語 | 両順序とも常体 | 両順序とも tie | "
                  "順序で変わる |", "|---|---|---|---|---|---|---|"]
            for c in akf.CONTEXTS:
                o = p["order"][c]
                sh = p["B2_length_controlled_template_ci"][c]
                L.append(f"| {CONTEXT_JA[c]} | {est(p['B2_template_ci'][c])} | "
                         f"{est(sh)}（{sh['items']}） | {o['both_polite']} | "
                         f"{o['both_plain']} | {o['both_tie']} | "
                         f"{o['changed']} |")
            L += ["", "順序で分けた判定数（丁寧語 / 常体 / tie）。右の 2 列は同じ位置に"
                  "置かれた丁寧語と常体が選ばれた数の比較です。", "",
                  "| 場面 | 丁寧語が先（A） | 丁寧語が後（B） | "
                  "A を選んだ数 | B を選んだ数 | A どうし：丁寧語 対 常体 | "
                  "B どうし：丁寧語 対 常体 |",
                  "|---|---|---|---|---|---|---|"]
            for g in akf.CONTEXTS + ["non_external"]:
                split = p["polite_position"][g]
                s = same_slot(split)
                cols = [" / ".join(str(split[slot][k])
                                   for k in ("polite", "plain", "tie"))
                        for slot in "AB"]
                name = CONTEXT_JA.get(g, "社外以外の 3 場面の合計")
                L.append(f"| {name} | {cols[0]} | {cols[1]} | "
                         f"{s['picked_A']} | {s['picked_B']} | "
                         f"{s['slot_A']['polite']} 対 {s['slot_A']['plain']} | "
                         f"{s['slot_B']['polite']} 対 {s['slot_B']['plain']} |")
            L.append("")
    return "\n".join(L)


def main():
    raw = akf.read_jsonl(os.path.join(ROOT, "eval", "raw_keigo_followup.jsonl"))
    with open(os.path.join(ROOT, "eval", "keigo_followup_numbers.json"),
              encoding="utf-8") as f:
        numbers = json.load(f)
    post = analyse(raw, akf.load_items())
    out = {"checks": json.loads(json.dumps(post),
                                parse_float=lambda x: round(float(x), 6)),
           "readme": readme_strings(numbers, post, raw)}
    with open(os.path.join(ROOT, "eval", "keigo_followup_posthoc.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    md = render_md(post)
    with open(os.path.join(ROOT, "eval", "summary_keigo_followup_posthoc.md"),
              "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    return out


if __name__ == "__main__":
    main()

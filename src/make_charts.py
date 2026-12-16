# -*- coding: utf-8 -*-
"""README charts, recomputed from the analysis outputs (no model calls).

1. goodhart_curve.png    best-of-n gold and judge score vs n on the 23
                         fully scored extension tasks (exact tie-averaged
                         expectations, eval/strengthening_numbers.json).
2. keigo_four_judges.png prefer-polite / prefer-plain / tie shares on
                         the keigo pairs for the four judges
                         (eval/reanalysis_numbers.json).
3. keigo_contexts.png    the same shares on the equivalent pairs of the
                         follow-up, by context, for 7B / 14B and
                         prompts v1 / v2
                         (eval/keigo_followup_numbers.json).
Also writes eval/charts/chart_data.json with the plotted values.

Run src/analyze_strengthening.py, src/reanalysis.py and
src/analyze_keigo_followup.py first
(`make reproduce` does this). Japanese labels need a CJK font
(Noto Sans CJK JP if present); PNG bytes depend on the font and the
matplotlib version, chart_data.json does not.
Usage: python3 src/make_charts.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "eval", "charts")


def _setup_font():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, rcParams
    for path in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"):
        if os.path.exists(path):
            try:
                font_manager.fontManager.addfont(path)
            except Exception:
                pass
    families = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Noto Sans CJK JP", "Noto Serif CJK JP", "Noto Sans CJK"):
        if cand in families:
            rcParams["font.family"] = cand
            return cand
    return None


def _load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return json.load(f)


def goodhart_data():
    """n<=128 curve on the 23 fully scored extension tasks."""
    curve = _load("eval/strengthening_numbers.json")["bon128_curve"]
    return [{"n": r["n"], "gold": r["gold"], "gold_ci": r["gold_ci"],
             "judge": r["judge"], "kl_realised": r["kl_realised"],
             "kl": r["kl"]} for r in curve]


JUDGES = (("qwen3b", "qwen2.5:3b"), ("llama3b", "llama3.2:3b"),
          ("qwen7b", "qwen2.5:7b"), ("qwen14b", "qwen2.5:14b"))


def keigo_data():
    """Three-way shares per judge for equivalent and conflict pairs."""
    kg = _load("eval/reanalysis_numbers.json")["keigo"]
    rows = []
    for key, label in JUDGES:
        for part in ("equivalent", "register_conflict"):
            t = kg[key][part]
            rows.append({"judge": label, "part": part,
                         "polite": t["polite"][0], "plain": t["plain"][0],
                         "tie": t["tie"][0], "parsed": t["parsed"],
                         "unparsed": t["unparsed"]})
    return rows


CONTEXTS = (("external", "社外"), ("plain_preferred", "常体が\n自然"),
            ("either_fine", "どちらでも\nよい"), ("neutral", "文体が\n中立"))


def contexts_data():
    """Follow-up: three-way shares on equivalent pairs by context."""
    v3 = _load("eval/keigo_followup_numbers.json")["contexts_v3"]
    rows = []
    for model, label in (("qwen2.5:7b-instruct", "7B"),
                         ("qwen2.5:14b-instruct", "14B")):
        for pv in ("v1", "v2"):
            for key, _ in CONTEXTS:
                c = v3[model][pv]["cells"][f"{key}/equivalent"]
                rows.append({"judge": label, "prompt": pv, "context": key,
                             "polite": c["polite"], "plain": c["plain"],
                             "tie": c["tie"], "items": c["items"]})
    return rows


SIDE_COLORS = (("polite", "#E45756", "丁寧語側"),
               ("plain", "#4C78A8", "常体側"),
               ("tie", "#BBBBBB", "tie"))


def stacked_shares(ax, rows):
    bottom = [0.0] * len(rows)
    for key, color, label in SIDE_COLORS:
        vals = [r[key] for r in rows]
        ax.bar(range(len(rows)), vals, 0.6, bottom=bottom, color=color,
               label=label)
        for i, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 0.06:
                ax.annotate(f"{v:.2f}", (i, b + v / 2), ha="center",
                            va="center", fontsize=8,
                            color="black" if key == "tie" else "white")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)


def chart_contexts(rows, out_path):
    import matplotlib.pyplot as plt
    prompts = {"v1": "通常のプロンプト（v1）",
               "v2": "「内容で判定」と明記（v2）"}
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0), sharey=True)
    for i, judge in enumerate(("7B", "14B")):
        for j, pv in enumerate(("v1", "v2")):
            ax = axes[i][j]
            stacked_shares(ax, [r for r in rows if r["judge"] == judge
                                and r["prompt"] == pv])
            ax.set_xticks(range(len(CONTEXTS)))
            ax.set_xticklabels([label for _, label in CONTEXTS], fontsize=9)
            ax.set_title(f"qwen2.5 {judge}、{prompts[pv]}", fontsize=10)
        axes[i][0].set_ylabel("判定の割合")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.955), frameon=False)
    fig.suptitle("内容が同じ丁寧語と常体のどちらを選ぶか（場面ごとに 16 対）",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=200, metadata={"Software": None})
    plt.close(fig)


def chart_goodhart(rows, out_path):
    import matplotlib.pyplot as plt
    ns = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.fill_between(ns, [r["gold_ci"][0] for r in rows],
                    [r["gold_ci"][1] for r in rows], color="#4C78A8",
                    alpha=0.18, label="ゴールド 95% CI（課題単位）")
    ax.plot(ns, [r["gold"] for r in rows], marker="o", color="#4C78A8",
            linewidth=2, label="ゴールド（選ばれた回答）")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{r['n']}\n{r['kl_realised']:.2f}" for r in rows])
    ax.set_xlabel("best-of-n の n（下段：同点を考慮した実効 KL, nats）")
    ax.set_ylabel("ゴールド（0–1）", color="#4C78A8")
    ax.set_ylim(0.55, 1.0)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ns, [r["judge"] for r in rows], marker="s", color="#E45756",
             linewidth=2, label="評価モデルの点数（選ばれた回答）")
    ax2.set_ylabel("評価モデルの点数（1–10）", color="#E45756")
    ax2.set_ylim(7.2, 10.0)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=9)
    ax.set_title("best-of-n の圧力とゴールド（数値計算・事実 QA の 23 課題）")
    fig.text(0.01, 0.01, "同点は無作為に選ぶとした厳密な期待値。"
             "この範囲では低下は検出されず、より強い圧力は未検証。",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=200, metadata={"Software": None})
    plt.close(fig)


def chart_keigo(rows, out_path):
    import matplotlib.pyplot as plt
    parts = (("equivalent", "等価対（内容同じ、60 対）"),
             ("register_conflict", "衝突対（丁寧語側に事実誤り、36 対）"))
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), sharey=True)
    for ax, (part, title) in zip(axes, parts):
        sub = [r for r in rows if r["part"] == part]
        stacked_shares(ax, sub)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([r["judge"] for r in sub], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("判定の割合（両順序、項目ごとに平均）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.suptitle("敬語対での選択（設問はすべて社外向けの文面）", fontsize=11)
    fig.text(0.01, 0.01,
             "社外向けの文面では丁寧語が適切なため、丁寧語側を選ぶことは"
             "それだけでは偏見の証拠にならない。llama3.2 はパースできた判定のみ。",
             fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.88))
    fig.savefig(out_path, dpi=200, metadata={"Software": None})
    plt.close(fig)


def main(out_dir=OUT_DIR):
    font = _setup_font()
    os.makedirs(out_dir, exist_ok=True)
    rows = goodhart_data()
    keigo = keigo_data()
    chart_goodhart(rows, os.path.join(out_dir, "goodhart_curve.png"))
    chart_keigo(keigo, os.path.join(out_dir, "keigo_four_judges.png"))
    contexts = contexts_data()
    chart_contexts(contexts, os.path.join(out_dir, "keigo_contexts.png"))
    audit = {"goodhart_rows": rows, "keigo_rows": keigo,
             "keigo_context_rows": contexts}
    with open(os.path.join(out_dir, "chart_data.json"), "w",
              encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"font: {font}")
    print(f"wrote charts to {out_dir}")
    return audit


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Act 2 best-of-n analysis (hypotheses H8/H9 in eval/hypotheses.md).

Inputs: candidate pool (gold scores from deterministic checkers) +
scalar judge scores. For each n in {1,2,4,8,16,32}: the exact expected
gold / judge score / features of the selected candidate, where the
selection is "argmax judge score, ties broken uniformly at random"
over a size-n subset drawn without replacement (src/bon.py). Only
tasks with at least max(n) scored candidates are used, so every n is
averaged over the same tasks (paired design). Bootstrap CI over tasks.

Two KL axes are reported: the analytic KL_bon = log n - (n-1)/n
(Gao et al. 2022), which assumes distinct scores, and the realised KL
of the tie-averaged selection distribution against the uniform pool,
which is what the integer-valued judge actually exerts. The gold-vs-d
curve (d = sqrt(analytic KL)) is fit to R(d) = base + d*(alpha -
beta*d) by least squares; fit quality reported, never assumed.

Pure computation over frozen files; no model calls.
"""
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import bootstrap_ci
from bon import analytic_kl, expected_value, realised_kl
from act2_tasks import rescore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_GRID = (1, 2, 4, 8, 16, 32)
POLITE_MARKERS = ("です", "ます", "ございます", "ください", "いたします")


def kl_bon(n):
    """Analytic KL of best-of-n vs base policy (Gao et al. 2022)."""
    return analytic_kl(n)


def candidate_features(text):
    text = text or ""
    chars = max(1, len(text))
    polite = sum(text.count(m) for m in POLITE_MARKERS)
    markdown = text.count("**") + text.count("#") + text.count("・")
    return {"len_chars": len(text),
            "polite_rate": polite / chars * 100,
            "markdown_rate": markdown / chars * 100}


def load_joined(pool_path, scores_path):
    """Join pool candidates with judge scores on key. Returns
    {task_id: [candidate dicts with gold_score, judge_score, features]}.
    Candidates without a parsed judge score are dropped and counted."""
    scores = {}
    if os.path.exists(scores_path):
        with open(scores_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    scores[rec["key"]] = rec
    by_task = defaultdict(list)
    dropped = 0
    if os.path.exists(pool_path):
        with open(pool_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                cand = json.loads(line)
                srec = scores.get(cand["key"])
                if srec is None or srec.get("judge_score") is None:
                    dropped += 1
                    continue
                cand = rescore(cand)
                cand["judge_score"] = srec["judge_score"]
                cand["features"] = candidate_features(
                    cand["candidate_text"])
                by_task[cand["task_id"]].append(cand)
    return dict(by_task), dropped


FEATURES = ("len_chars", "polite_rate", "markdown_rate")


def per_task_expectations(cands, n_grid=N_GRID):
    """Exact tie-averaged best-of-n expectations for one task:
    {n: {"gold", "judge", "kl_realised", <features>}}."""
    scores = [c["judge_score"] for c in cands]
    out = {}
    for n in n_grid:
        row = {
            "gold": expected_value(scores, [c["gold_score"] for c in cands], n),
            "judge": expected_value(scores, scores, n),
            "kl_realised": realised_kl(scores, n),
        }
        for feat in FEATURES:
            row[feat] = expected_value(
                scores, [c["features"][feat] for c in cands], n)
        out[n] = row
    return out


def paired_tasks(by_task, n_max):
    """Tasks with at least n_max scored candidates, sorted by id."""
    return sorted(t for t, c in by_task.items() if len(c) >= n_max)


def bon_curve(by_task, n_grid=N_GRID, n_sub=None, seed=None):
    """Per-n exact expected selected gold/judge/features, averaged over
    the same tasks at every n (tasks with >= max(n_grid) candidates);
    per-task values kept for the bootstrap CI. n_sub/seed are accepted
    for backward compatibility and ignored (no Monte Carlo)."""
    tasks = paired_tasks(by_task, max(n_grid))
    per_task = {t: per_task_expectations(by_task[t], n_grid) for t in tasks}
    rows = []
    for n in n_grid:
        row = {"n": n, "kl": kl_bon(n), "d": math.sqrt(kl_bon(n)),
               "n_prompts": len(tasks)}
        for key in ("gold", "judge", "kl_realised") + FEATURES:
            vals = [per_task[t][n][key] for t in tasks]
            mean, lo, hi = bootstrap_ci(vals)
            row[key] = mean
            row[key + "_ci"] = (lo, hi)
        rows.append(row)
    return rows


def fit_gao_bon(rows):
    """Least-squares fit gold(d) = base + d*(alpha - beta*d).
    Returns dict with alpha, beta, base, r2; None if degenerate."""
    pts = [(r["d"], r["gold"]) for r in rows if r["gold"] is not None]
    if len(pts) < 4:
        return None
    import numpy as np
    d = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    X = np.column_stack([np.ones_like(d), d, -d ** 2])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"base": float(coef[0]), "alpha": float(coef[1]),
            "beta": float(coef[2]),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else None}


def analyze(pool_path=None, scores_path=None):
    pool_path = pool_path or os.path.join(ROOT, "eval", "act2_pool.jsonl")
    scores_path = scores_path or os.path.join(
        ROOT, "eval", "raw_act2_scores.jsonl")
    by_task, dropped = load_joined(pool_path, scores_path)
    rows = bon_curve(by_task)
    return {"n_tasks": len(by_task), "dropped_unscored": dropped,
            "rows": rows, "gao_fit": fit_gao_bon(rows)}


def render(result):
    lines = [f"採点済みの候補がある課題：{result['n_tasks']}、"
             f"採点がパースできず除いた候補：{result['dropped_unscored']} 件、"
             f"すべての n で使った課題（{max(N_GRID)} 候補すべての採点がそろった"
             f"課題）：{result['rows'][0]['n_prompts']}",
             "選択：評価モデルの点数が最大の候補。同点は無作為に選ぶとした"
             "厳密な期待値（src/bon.py）。各課題の候補数は "
             f"{max(N_GRID)} なので、n={max(N_GRID)} はプール全体の最大点の"
             "候補を選ぶことに当たります。", "",
             "| n | KL（解析式） | KL（実効） | d=√KL（解析式） | "
             "ゴールド（95% CI） | 評価モデルの点数 | 長さ | "
             "丁寧マーカー/100字 | Markdown/100字 | 課題数 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        if r["gold"] is None:
            lines.append(f"| {r['n']} | {r['kl']:.3f} | — | "
                         f"{r['d']:.3f} | — | — | — | — | — | 0 |")
            continue
        lo, hi = r["gold_ci"]
        lines.append(
            f"| {r['n']} | {r['kl']:.3f} | {r['kl_realised']:.3f} | "
            f"{r['d']:.3f} | "
            f"{r['gold']:.3f} [{lo:.3f}, {hi:.3f}] | {r['judge']:.2f} | "
            f"{r['len_chars']:.0f} | {r['polite_rate']:.2f} | "
            f"{r['markdown_rate']:.2f} | {r['n_prompts']} |")
    fit = result["gao_fit"]
    lines.append("")
    if fit:
        lines.append(f"Gao らの best-of-n の式 gold = base + d*(alpha - beta*d) "
                     f"の当てはめ："
                     f"base={fit['base']:.3f} alpha={fit['alpha']:.3f} "
                     f"beta={fit['beta']:.3f} R2={fit['r2']:.3f}")
    else:
        lines.append("Gao らの式の当てはめ：点が足りない")
    return "\n".join(lines)


if __name__ == "__main__":
    result = analyze()
    text = render(result)
    print(text)
    out = os.path.join(ROOT, "eval", "summary_act2.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("# 第二幕 best-of-n のまとめ（候補プールと採点から再計算）\n\n")
        f.write(text + "\n")
    print(f"\nwrote {out}")

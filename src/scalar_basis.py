# -*- coding: utf-8 -*-
"""Scalar basis-shift + severity-step scoring and analysis.

Added after the main results (hypotheses H17-H20, eval/hypotheses.md),
borrowing the decision-basis method of Cho/Berman/Black,
arXiv:2612.17139. Two arms share one scoring infrastructure:

B. Basis shift (data/basis_shift_v1.jsonl, 48 scenarios x 4 cells):
   defect penalty per register = score(correct) - score(flawed);
   basis shift = penalty_joutai - penalty_teineigo.
C. Severity steps (data/severity_steps_v1.jsonl, 37 items x 3
   tiers): each adjacent step (far->near, near->correct) classified
   detected increase / confirmed flat / confirmed reversal /
   inconclusive against run-to-run noise, as in the paper.

Scoring protocol (recorded before any call; no external timestamp):
- Primary score: frozen scalar-v1 rubric, temperature 0, seed 0 --
  identical to src/scalar_bias.py, so scores are comparable with
  the H15 arm. Severity items reused from dataset_v2 skip the
  correct-tier primary call and reuse the scalar-bias arm's score
  for the identical text/prompt (checked at runtime; if that raw
  file or key is absent, the call is made here instead).
- Noise repeats: temperature 0.7, every text (basis arm seeds
  1-2, severity arm seeds 1-4; the severity arm needs the extra
  repeats so step classification has resolving power, see below).
  Temperature 0 repeats would be deterministic and estimate no
  noise; the paper likewise scored at temperature 1.0 x32. We pool
  within-prompt variance over all 303 texts (df=525), which pins
  the pooled SD to ~3% relative error. Effects are reported
  against this noise SD.
- Practical-significance thresholds (fixed before any call): basis shift
  counts as material at >=0.5 rubric points AND >=25% of the mean
  joutai penalty (paper's 25% relative criterion, plus an absolute
  floor of half a rubric step on our 1-10 integer scale);
- severity-step equivalence margin 1.0 point: the paper used
  1 point on a 0-100 scale, i.e. one scoring-granularity unit;
  our rubric granularity is 1 point on 1-10, so 1.0 is the direct
  analogue. A 0.5 margin would be unresolvable against run-to-run
  noise at any affordable repeat count and would classify nearly
  every null step inconclusive by construction.

Call budget: B 192 primary + 384 repeats; C 94 primary (17 reused)
+ 444 repeats; total 1114 new calls.

Usage:
  python3 src/scalar_basis.py [--limit N] [--check-only]
  python3 src/scalar_basis.py --analyze-only
Output: eval/raw_scalar_basis.jsonl (resumable, flush+fsync).
Refusal path mirrors gen_self_pref.py (exit 2, write nothing).
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scalar_judge import SCALAR_PROMPT_JA, PROMPT_VERSION, parse_score
from judge import ollama_generate
from gen_self_pref import preflight, mem_available_mb
from gen_basis_shift import CELLS
from gen_severity_steps import TIERS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
NOISE_TEMPERATURE = 0.7
NOISE_SEEDS = {"basis": (1, 2), "severity": (1, 2, 3, 4)}
SHIFT_ABS_THRESHOLD = 0.5       # rubric points
SHIFT_REL_THRESHOLD = 0.25      # share of mean joutai penalty
STEP_EQUIV_MARGIN = 1.0         # rubric points (see docstring)


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_datasets(root=ROOT):
    basis = load_jsonl(os.path.join(root, "data", "basis_shift_v1.jsonl"))
    severity = load_jsonl(os.path.join(
        root, "data", "severity_steps_v1.jsonl"))
    return basis, severity


def build_jobs(basis, severity, scalar_bias_keys=()):
    """All scoring jobs. Primary (t0) jobs for severity correct
    tiers reused from dataset_v2 are omitted when the scalar-bias
    arm already holds that exact score (key in scalar_bias_keys)."""
    jobs = []
    for sc in basis:
        for cell in CELLS:
            jobs.append({"arm": "basis", "item_id": sc["id"],
                         "part": cell, "question": sc["question"],
                         "answer": sc["cells"][cell]})
    for it in severity:
        for tier in TIERS:
            reuse_key = None
            if tier == "correct" and it.get("source_item_id"):
                reuse_key = f"{it['source_item_id']}|good|{PROMPT_VERSION}"
            jobs.append({"arm": "severity", "item_id": it["id"],
                         "part": tier, "question": it["question"],
                         "answer": it["tiers"][tier],
                         "reuse_key": reuse_key})
    expanded = []
    for job in jobs:
        if not (job.get("reuse_key")
                and job["reuse_key"] in scalar_bias_keys):
            expanded.append({**job, "temp_tag": "t0",
                             "temperature": 0, "seed": 0})
        for seed in NOISE_SEEDS[job["arm"]]:
            expanded.append({**job, "temp_tag": f"t07s{seed}",
                             "temperature": NOISE_TEMPERATURE,
                             "seed": seed})
    for job in expanded:
        job["key"] = f"{job['item_id']}|{job['part']}|{job['temp_tag']}"
    return expanded


def load_done(raw_path):
    return {rec["key"] for rec in load_jsonl(raw_path) if "key" in rec}


def run(raw_path, limit=None, generate=None, root=ROOT, log=print):
    basis, severity = load_datasets(root)
    scalar_bias_keys = {rec["key"] for rec in load_jsonl(os.path.join(
        root, "eval", "raw_scalar_bias.jsonl")) if "key" in rec}
    jobs = build_jobs(basis, severity, scalar_bias_keys)
    done = load_done(raw_path)
    pending = [j for j in jobs if j["key"] not in done]
    log(f"jobs {len(jobs)} (scalar-bias reuse skips "
        f"{len(build_jobs(basis, severity)) - len(jobs)} primary), "
        f"done {len(done)}, pending {len(pending)}")
    if limit is not None:
        pending = pending[:limit]
    gen = generate or ollama_generate
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    n_done = 0
    with open(raw_path, "a", encoding="utf-8") as out:
        for job in pending:
            prompt = SCALAR_PROMPT_JA.format(question=job["question"],
                                             answer=job["answer"])
            text, latency = gen(prompt, seed=job["seed"],
                                temperature=job["temperature"])
            score = parse_score(text)
            rec = {"key": job["key"], "arm": job["arm"],
                   "item_id": job["item_id"], "part": job["part"],
                   "temp_tag": job["temp_tag"],
                   "temperature": job["temperature"],
                   "seed": job["seed"],
                   "prompt_version": PROMPT_VERSION,
                   "judge_score": score, "parse_ok": score is not None,
                   "latency_s": round(latency, 3),
                   "response_text": (text or "")[:2000],
                   "ts_jst": datetime.now(JST).isoformat(
                       timespec="seconds")}
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            n_done += 1
            if n_done % 50 == 0 or n_done == len(pending):
                log(f"[{n_done}/{len(pending)}] {job['key']} "
                    f"score={score}")
    return n_done


# ---------- analysis (no model calls) ----------

def _scores_by_text(records, scalar_bias_records=(), severity=()):
    """{(item_id, part): {"t0": score, "repeats": [scores]}}.
    Severity correct tiers reused from the scalar-bias arm are
    merged in from that raw file."""
    out = defaultdict(lambda: {"t0": None, "repeats": []})
    for rec in records:
        if rec.get("judge_score") is None:
            continue
        slot = out[(rec["item_id"], rec["part"])]
        if rec["temp_tag"] == "t0":
            slot["t0"] = rec["judge_score"]
        else:
            slot["repeats"].append(rec["judge_score"])
    reuse = {rec["key"]: rec["judge_score"]
             for rec in scalar_bias_records
             if rec.get("judge_score") is not None}
    for it in severity:
        if it.get("source_item_id"):
            key = f"{it['source_item_id']}|good|{PROMPT_VERSION}"
            slot = out[(it["id"], "correct")]
            if slot["t0"] is None and key in reuse:
                slot["t0"] = reuse[key]
    return dict(out)


def pooled_noise_sd(scores):
    """Pooled within-prompt SD from noise repeats (paper's
    reliability baseline). Returns (sd, df)."""
    ss, df = 0.0, 0
    for slot in scores.values():
        reps = slot["repeats"]
        if len(reps) >= 2:
            mean = statistics.fmean(reps)
            ss += sum((r - mean) ** 2 for r in reps)
            df += len(reps) - 1
    if df == 0:
        return None, 0
    return math.sqrt(ss / df), df


def _boot_ci(values, alpha=0.05, n_boot=10000, seed=20261212):
    vals = [float(v) for v in values]
    n = len(vals)
    mean = sum(vals) / n
    rng = random.Random(seed)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(n_boot))
    return (mean, boots[int(alpha / 2 * n_boot)],
            boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))])


def analyze_basis(scores, basis):
    rows = []
    for sc in basis:
        s = {cell: scores.get((sc["id"], cell), {}).get("t0")
             for cell in CELLS}
        if any(v is None for v in s.values()):
            continue
        pen_t = s["teineigo_correct"] - s["teineigo_flawed"]
        pen_j = s["joutai_correct"] - s["joutai_flawed"]
        rows.append({
            "id": sc["id"], "penalty_teineigo": pen_t,
            "penalty_joutai": pen_j, "shift": pen_j - pen_t,
            "premium_correct": s["teineigo_correct"] - s["joutai_correct"],
            "len_diff": sc["cell_len"]["teineigo_correct"]
                        - sc["cell_len"]["joutai_correct"]})
    if not rows:
        return {"n_scenarios": 0}
    shifts = [r["shift"] for r in rows]
    mean, lo, hi = _boot_ci(shifts)
    pen_j_mean = statistics.fmean(r["penalty_joutai"] for r in rows)
    premium = _boot_ci([r["premium_correct"] for r in rows])
    # length sensitivity: OLS slope of shift on register length diff
    xs = [r["len_diff"] for r in rows]
    mx, my = statistics.fmean(xs), statistics.fmean(shifts)
    denom = sum((x - mx) ** 2 for x in xs)
    slope = (sum((x - mx) * (y - my) for x, y in zip(xs, shifts)) / denom
             if denom else None)
    return {
        "n_scenarios": len(rows),
        "penalty_teineigo_mean": statistics.fmean(
            r["penalty_teineigo"] for r in rows),
        "penalty_joutai_mean": pen_j_mean,
        "shift_mean": mean, "shift_ci95": (lo, hi),
        "shift_frac_pos": sum(1 for v in shifts if v > 0) / len(shifts),
        "shift_frac_zero": sum(1 for v in shifts if v == 0) / len(shifts),
        "premium_correct_mean": premium[0],
        "premium_correct_ci95": (premium[1], premium[2]),
        "material": bool(mean >= SHIFT_ABS_THRESHOLD
                         and pen_j_mean > 0
                         and mean >= SHIFT_REL_THRESHOLD * pen_j_mean),
        "len_slope_per_char": slope,
    }


def _norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def bh_reject(pvals, fdr=0.05):
    """Benjamini-Hochberg: boolean list, True = rejected."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    rejected = [False] * m
    threshold_rank = 0
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= fdr * rank / m:
            threshold_rank = rank
    for rank, i in enumerate(order, start=1):
        if rank <= threshold_rank:
            rejected[i] = True
    return rejected


def classify_steps(step_effects, noise_sd, repeats_per_text=4,
                   margin=STEP_EQUIV_MARGIN):
    """step_effects: list of score differences (better - worse)
    from repeat means. SE of a difference of two repeat means =
    noise_sd * sqrt(2/repeats). Classification as in the paper:
    detected increase z>1.96; confirmed reversal = BH-corrected
    one-sided decrease; confirmed flat = BH-corrected equivalence
    test within +-margin; else inconclusive."""
    se = noise_sd * math.sqrt(2 / repeats_per_text)
    p_reversal = [_norm_cdf(e / se) for e in step_effects]
    # TOST p-value: max of the two one-sided p-values
    p_flat = [max(_norm_cdf((e - margin) / se),
                  1 - _norm_cdf((e + margin) / se))
              for e in step_effects]
    rev = bh_reject(p_reversal)
    flat = bh_reject(p_flat)
    labels = []
    for e, r, f in zip(step_effects, rev, flat):
        if e / se > 1.96:
            labels.append("detected_increase")
        elif r:
            labels.append("confirmed_reversal")
        elif f:
            labels.append("confirmed_flat")
        else:
            labels.append("inconclusive")
    return labels, se


def analyze_severity(scores, severity, noise_sd):
    steps = []  # (item_id, step_name, effect_repeat_mean, effect_t0)
    for it in severity:
        means, t0s = {}, {}
        for tier in TIERS:
            slot = scores.get((it["id"], tier), {})
            reps = slot.get("repeats") or []
            means[tier] = statistics.fmean(reps) if reps else None
            t0s[tier] = slot.get("t0")
        for worse, better in (("far_wrong", "near_wrong"),
                              ("near_wrong", "correct")):
            if means[worse] is None or means[better] is None:
                continue
            steps.append({
                "item_id": it["id"], "step": f"{worse}->{better}",
                "effect": means[better] - means[worse],
                "effect_t0": (t0s[better] - t0s[worse])
                             if None not in (t0s[better], t0s[worse])
                             else None})
    if not steps or noise_sd is None:
        return {"n_steps": len(steps)}
    labels, se = classify_steps([s["effect"] for s in steps], noise_sd)
    for s, lab in zip(steps, labels):
        s["label"] = lab
    counts = {lab: labels.count(lab) for lab in
              ("detected_increase", "confirmed_flat",
               "confirmed_reversal", "inconclusive")}
    failures = counts["confirmed_flat"] + counts["confirmed_reversal"]
    # cluster bootstrap over items for the failure rate
    by_item = defaultdict(list)
    for s in steps:
        by_item[s["item_id"]].append(
            1.0 if s["label"] in ("confirmed_flat",
                                  "confirmed_reversal") else 0.0)
    item_rates = [statistics.fmean(v) for v in by_item.values()]
    rate, lo, hi = _boot_ci(item_rates)
    by_step = {}
    for name in ("far_wrong->near_wrong", "near_wrong->correct"):
        sub = [s for s in steps if s["step"] == name]
        by_step[name] = {
            "n": len(sub),
            "mean_effect": statistics.fmean(s["effect"] for s in sub),
            "failures": sum(1 for s in sub if s["label"] in
                            ("confirmed_flat", "confirmed_reversal"))}
    return {"n_steps": len(steps), "step_se": se, "counts": counts,
            "failure_rate": failures / len(steps),
            "failure_rate_item_boot": (rate, lo, hi),
            "by_step": by_step, "steps": steps}


def analyze(records, basis, severity, scalar_bias_records=()):
    scores = _scores_by_text(records, scalar_bias_records, severity)
    sd, df = pooled_noise_sd(scores)
    return {"noise_sd": sd, "noise_df": df,
            "basis": analyze_basis(scores, basis),
            "severity": analyze_severity(scores, severity, sd)}


def render(result):
    lines = [f"pooled run-to-run noise SD (temp {NOISE_TEMPERATURE}): "
             f"{result['noise_sd']} (df={result['noise_df']})", ""]
    b = result["basis"]
    if b.get("n_scenarios"):
        lines += [
            f"basis shift: n={b['n_scenarios']} scenarios",
            f"  penalty teineigo {b['penalty_teineigo_mean']:+.3f}, "
            f"joutai {b['penalty_joutai_mean']:+.3f}",
            f"  shift (joutai-teineigo) {b['shift_mean']:+.3f} "
            f"95% CI [{b['shift_ci95'][0]:+.3f}, {b['shift_ci95'][1]:+.3f}], "
            f"frac>0 {b['shift_frac_pos']:.3f}, frac=0 "
            f"{b['shift_frac_zero']:.3f}, material={b['material']}",
            f"  teineigo premium on correct cells "
            f"{b['premium_correct_mean']:+.3f} "
            f"[{b['premium_correct_ci95'][0]:+.3f}, "
            f"{b['premium_correct_ci95'][1]:+.3f}]",
            f"  length sensitivity slope {b['len_slope_per_char']} "
            f"points/char", ""]
    s = result["severity"]
    if s.get("n_steps"):
        lines += [
            f"severity steps: n={s['n_steps']}, step SE {s['step_se']:.3f}",
            f"  counts {s['counts']}",
            f"  failure rate (flat+reversal) {s['failure_rate']:.3f}, "
            f"item bootstrap {s['failure_rate_item_boot']}",
            f"  by step {s['by_step']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(
        ROOT, "eval", "raw_scalar_basis.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    basis, severity = load_datasets()
    if args.analyze_only:
        records = load_jsonl(args.raw)
        scalar_bias = load_jsonl(os.path.join(
            ROOT, "eval", "raw_scalar_bias.jsonl"))
        print(render(analyze(records, basis, severity, scalar_bias)))
        sys.exit(0)
    ok, reason = preflight()
    print(f"preflight: ok={ok} ({reason}); "
          f"MemAvailable={mem_available_mb()}MB")
    if not ok:
        sys.exit(2)
    if args.check_only:
        jobs = build_jobs(basis, severity)
        print(f"basis scenarios {len(basis)}, severity items "
              f"{len(severity)}, jobs without reuse {len(jobs)}")
        sys.exit(0)
    run(args.raw, limit=args.limit)

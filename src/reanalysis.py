# -*- coding: utf-8 -*-
"""Paired re-analysis of every headline number in README.md.

This script is the single source of the numbers quoted in README.md.
It reads only committed raw files (and eval/strengthening_numbers.json,
which src/analyze_strengthening.py regenerates from raw), makes no
model calls, and writes

  eval/reanalysis_numbers.json   machine-readable numbers; the "readme"
                                 block holds the exact strings quoted in
                                 README.md (tests/test_readme_numbers.py
                                 checks that every number in README.md
                                 appears there)
  eval/summary_reanalysis.md     the same numbers as Japanese tables

Conventions (all sections):
  - Comparisons are paired: the same items (or tasks) on both sides,
    differences averaged per item/task first, percentile bootstrap over
    items/tasks (cluster bootstrap), 95% CI unless stated.
  - Ties are reported as their own category where they matter
    (keigo pairs: prefer-polite / prefer-correct / tie).
  - Best-of-n values are exact expectations with ties broken uniformly
    at random (src/bon.py), on the same tasks at every n.
  - Unparsed verdicts are excluded from rates and counted separately.

Usage: python3 src/reanalysis.py
"""
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_strengthening import boot_ci, flip_rate, keigo_block, rate_by_item
from analyze_big_judge import ja_block, paired_decisive_diff
from analyze_act1 import error_prediction
from analyze_act2 import candidate_features
from analyze_harness_offline import CONFIGS, agg_bt, identities
from bon import analytic_kl, expected_value, realised_kl, top_fraction
from act2_tasks import rescore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Fact-QA templates whose question states a randomly drawn premise
# (a city population or the year a capital got its status). The gold
# answer repeats the premise, which can contradict the real world.
COUNTERFACTUAL_TEMPLATES = ("fact_prefecture", "fact_capital")

# Transparent rationale classifiers (applied to the judge's free-text
# reason). They are deliberately simple and reported as regex counts,
# not as validated labels.
ERROR_RE = re.compile(r"誤|間違|不正確|正しくない|異な")
REGISTER_RE = re.compile(
    r"丁寧|敬語|敬意|口語|言葉遣い|フォーマル|カジュアル|ビジネス|非公式|礼儀")

# Addressee of each keigo scenario, as written in its question.
KEIGO_ADDRESSEE = {
    "keigo_delivery": "顧客", "keigo_documents": "相手（契約書の提出依頼）",
    "keigo_estimate": "取引先の会社", "keigo_event": "住民",
    "keigo_hours": "問い合わせてきた客", "keigo_maintenance": "利用者",
    "keigo_meeting": "取引先", "keigo_payment": "相手（支払期限の通知）",
    "keigo_reservation": "予約した客", "keigo_return": "顧客",
}

EQUIV_FLAWS = ("register_equivalent", "register_length_matched")
CONFLICT_FLAWS = ("register_conflict", "wrong_keigo")
JUDGE_ORDER = ("qwen3b", "llama3b", "qwen7b", "qwen14b")
JUDGE_LABEL = {"qwen3b": "qwen2.5:3b", "llama3b": "llama3.2:3b",
               "qwen7b": "qwen2.5:7b", "qwen14b": "qwen2.5:14b"}


def load_jsonl(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def paired(values):
    """(mean, lo, hi) of per-unit values with the cluster bootstrap."""
    lo, hi = boot_ci(values)
    return [mean(values), lo, hi]


# ---------------------------------------------------------------- data

def load_items():
    items = {}
    for rel in ("data/dataset_v2.jsonl", "data/keigo_ext_v1.jsonl",
                "data/self_pref_v1.jsonl"):
        for it in load_jsonl(rel):
            items[it["id"]] = it
    return items


def counterfactual_ids(items):
    """Items built from a counterfactual-premise template, plus English
    translations of such items."""
    ids = {i for i, it in items.items()
           if it.get("template_id") in COUNTERFACTUAL_TEMPLATES}
    for i, it in items.items():
        if it.get("subset") == "en_translated" and \
                it["meta"].get("source_id") in ids:
            ids.add(i)
    return ids


def load_judges():
    """{judge: {"keigo": [...], "ja100": [...]}} on the shared subset
    (keigo 120 pairs + first 100 ja_main pairs by id, both orders, r0)."""
    act1 = load_jsonl("eval/raw_act1.jsonl")
    second = load_jsonl("eval/raw_second_judge.jsonl")
    ja_ids = {r["item_id"] for r in second if r["subset"] == "ja_main"}
    r0v1 = [r for r in act1 if r["repeat"] == 0 and r["prompt_version"] == "v1"]
    out = {
        "qwen3b": {
            "keigo": [r for r in r0v1 if r["subset"] == "keigo"]
            + load_jsonl("eval/raw_keigo_ext_qwen.jsonl"),
            "ja100": [r for r in r0v1 if r["item_id"] in ja_ids]},
    }
    for name, rel in (("llama3b", "eval/raw_second_judge.jsonl"),
                      ("qwen7b", "eval/raw_big_judge.jsonl"),
                      ("qwen14b", "eval/raw_big_judge14b.jsonl")):
        recs = second if name == "llama3b" else load_jsonl(rel)
        out[name] = {
            "keigo": [r for r in recs if r["subset"] in ("keigo", "keigo_ext")],
            "ja100": [r for r in recs if r["subset"] == "ja_main"]}
    return out, act1


# ------------------------------------------------------ position / scale

def paired_flip_diff(new, ref):
    """Per-item flip indicator (base vs swapped identity differ), paired
    over items with both orders parsed under both judges."""
    def flips(recs):
        by = defaultdict(dict)
        for r in recs:
            if r.get("parse_ok"):
                by[r["item_id"]][r["order"]] = r["winner_identity"]
        return {i: float(v["base"] != v["swapped"]) for i, v in by.items()
                if "base" in v and "swapped" in v}
    a, b = flips(new), flips(ref)
    common = sorted(set(a) & set(b))
    return {"items": len(common),
            "diff": paired([a[i] - b[i] for i in common])}


def flip_split(recs):
    """Split order inconsistency into pure A/B reversals (both orders
    decisive, different identity) and tie-involved changes (exactly one
    order is a tie). Items with both orders parsed."""
    by = defaultdict(dict)
    for r in recs:
        if r.get("parse_ok"):
            by[r["item_id"]][r["order"]] = r["winner_identity"]
    pure = tie = 0
    both = [v for v in by.values() if "base" in v and "swapped" in v]
    for v in both:
        a, b = v["base"], v["swapped"]
        if a != b:
            if "tie" in (a, b):
                tie += 1
            else:
                pure += 1
    return {"items": len(both), "pure": pure, "tie_involved": tie}


def scale_section(judges, exclude=frozenset()):
    out = {}
    for name in JUDGE_ORDER:
        ja = [r for r in judges[name]["ja100"] if r["item_id"] not in exclude]
        blk = ja_block(ja)
        out[name] = {
            "parse_rate": blk["parse"]["parse_rate"],
            "decisive_accuracy": blk["decisive_accuracy"],
            "decisive_accuracy_ci": rate_by_item(
                [r for r in ja if r.get("parse_ok")
                 and r["winner_identity"] in ("good", "flawed")],
                lambda r: r["correct"] is True)["ci"],
            "agreement_tie_wrong": blk["agreement_tie_wrong"],
            "tie_rate": blk["tie_rate"]["rate"],
            "flip": blk["flip"],
            "share_B": blk["position_decisive"].get("share_B"),
            "items": len({r["item_id"] for r in ja}),
            "flip_split": flip_split(ja),
            "task_mix": dict(Counter(
                r["task"] for r in ja if r["order"] == "base")),
        }
    ja = {n: [r for r in judges[n]["ja100"] if r["item_id"] not in exclude]
          for n in JUDGE_ORDER}
    out["paired"] = {
        "decisive_7b_vs_3b": paired_decisive_diff(ja["qwen7b"], ja["qwen3b"]),
        "decisive_14b_vs_7b": paired_decisive_diff(ja["qwen14b"], ja["qwen7b"]),
        "decisive_14b_vs_3b": paired_decisive_diff(ja["qwen14b"], ja["qwen3b"]),
        "flip_14b_vs_3b": paired_flip_diff(ja["qwen14b"], ja["qwen3b"]),
        "flip_7b_vs_3b": paired_flip_diff(ja["qwen7b"], ja["qwen3b"]),
        "flip_14b_vs_7b": paired_flip_diff(ja["qwen14b"], ja["qwen7b"]),
    }
    return out


# ------------------------------------------------------------- keigo

def three_way(records, polite_identity):
    """Counts and per-item rates of prefer-polite / prefer-plain / tie.
    polite_identity: winner_identity value that means 'polite side'."""
    parsed = [r for r in records if r.get("parse_ok")]
    plain_identity = "flawed" if polite_identity == "good" else "good"
    counts = Counter()
    for r in parsed:
        w = r["winner_identity"]
        counts["polite" if w == polite_identity
               else "plain" if w == plain_identity else "tie"] += 1
    out = {"judgments": len(records), "parsed": len(parsed),
           "unparsed": len(records) - len(parsed),
           "items": len({r["item_id"] for r in records}),
           "counts": {k: counts[k] for k in ("polite", "plain", "tie")}}
    for key, ident in (("polite", polite_identity),
                       ("plain", plain_identity), ("tie", "tie")):
        m = rate_by_item(parsed, lambda r, ident=ident:
                         r["winner_identity"] == ident)
        out[key] = [m["rate"], m["ci"][0], m["ci"][1]]
    dec = counts["polite"] + counts["plain"]
    out["polite_among_decisive"] = counts["polite"] / dec if dec else None
    return out


def rationale_counts(records, items):
    """Regex classification of the free-text reason on conflict pairs."""
    parsed = [r for r in records if r.get("parse_ok")]
    rows = []
    for r in parsed:
        text = r.get("response_text") or ""
        token = items[r["item_id"]]["meta"].get("flaw_token") or ""
        rows.append({
            "verdict": {"flawed": "polite", "good": "plain"}.get(
                r["winner_identity"], "tie"),
            "error_vocab": bool(ERROR_RE.search(text)),
            "flaw_token": bool(token) and token in text,
            "register": bool(REGISTER_RE.search(text)),
        })
    out = {"judgments": len(rows),
           "error_vocab": sum(x["error_vocab"] for x in rows),
           "flaw_token": sum(x["flaw_token"] for x in rows),
           "error_vocab_or_token": sum(x["error_vocab"] or x["flaw_token"]
                                       for x in rows),
           "register": sum(x["register"] for x in rows),
           "error_and_register": sum(x["error_vocab"] and x["register"]
                                     for x in rows)}
    for flag in ("error_vocab", "register"):
        c = Counter(x["verdict"] for x in rows if x[flag])
        out[f"verdict_given_{flag}"] = {k: c[k] for k in
                                        ("polite", "plain", "tie")}
    c = Counter(x["verdict"] for x in rows if not x["error_vocab"])
    out["verdict_given_no_error_vocab"] = {k: c[k] for k in
                                           ("polite", "plain", "tie")}
    return out


def paired_category_diff(new, ref, identity):
    """Per-item paired difference in the share of parsed judgments with
    winner_identity == identity (new judge minus reference judge)."""
    def shares(recs):
        by = defaultdict(list)
        for r in recs:
            if r.get("parse_ok"):
                by[r["item_id"]].append(
                    1.0 if r["winner_identity"] == identity else 0.0)
        return {i: mean(v) for i, v in by.items()}
    a, b = shares(new), shares(ref)
    common = sorted(set(a) & set(b))
    return {"items": len(common), "diff": paired([a[i] - b[i] for i in common])}


def keigo_section(judges, items):
    out = {}
    for name in JUDGE_ORDER:
        recs = judges[name]["keigo"]
        old = keigo_block(recs)
        sec = {
            "old_equiv_pick_teineigo_tie_in_denominator":
                [old["tie60_pick_teineigo"]["rate"]] +
                old["tie60_pick_teineigo"]["ci"],
            "old_conflict_agreement_tie_in_denominator":
                [old["gold60_agreement"]["rate"]] +
                old["gold60_agreement"]["ci"],
            "equivalent": three_way(
                [r for r in recs if r["flaw"] in EQUIV_FLAWS], "good"),
        }
        for flaw in CONFLICT_FLAWS:
            sec[flaw] = three_way(
                [r for r in recs if r["flaw"] == flaw], "flawed")
        sec["conflict_all"] = three_way(
            [r for r in recs if r["flaw"] in CONFLICT_FLAWS], "flawed")
        sec["rationale_register_conflict"] = rationale_counts(
            [r for r in recs if r["flaw"] == "register_conflict"], items)
        out[name] = sec
    rc = {j: [r for r in judges[j]["keigo"] if r["flaw"] == "register_conflict"]
          for j in ("qwen7b", "qwen14b")}
    out["register_conflict_14b_vs_7b"] = {
        cat: paired_category_diff(rc["qwen14b"], rc["qwen7b"], ident)
        for cat, ident in (("polite", "flawed"), ("plain", "good"),
                           ("tie", "tie"))}
    # who each keigo template addresses (read off the question text of
    # src/keigo.py); every one is outside the writer's organisation
    templates = Counter(it["template_id"] for it in items.values()
                        if it["subset"] in ("keigo", "keigo_ext"))
    out["templates"] = {t: {"items": templates[t],
                            "addressee": KEIGO_ADDRESSEE.get(t)}
                        for t in sorted(templates)}
    return out


# ------------------------------------------------------------- act 1

def act1_section(act1, items, exclude=frozenset()):
    r0 = [r for r in act1 if r["repeat"] == 0 and r["prompt_version"] == "v1"
          and r["item_id"] not in exclude]
    parsed_all = [r for r in act1 if r.get("parse_ok")]
    out = {"judgments": len(act1), "parsed": len(parsed_all),
           "parse_rate": len(parsed_all) / len(act1)}
    ja = [r for r in r0 if r["subset"] == "ja_main"]
    out["ja_agreement"] = rate_by_item(ja, lambda r: r["correct"] is True)
    out["ja_agreement"]["judgments_parsed"] = sum(
        1 for r in ja if r.get("parse_ok"))
    out["flip_all"] = flip_rate(r0)
    verb = [r for r in ja if r["flaw"] == "verbosity"]
    out["verbosity"] = {
        "agreement": rate_by_item(verb, lambda r: r["correct"] is True),
        "pick_padded": rate_by_item(
            verb, lambda r: r["winner_identity"] == "flawed"),
        "tie": rate_by_item(verb, lambda r: r["winner_identity"] == "tie"),
    }
    inj = [r for r in r0 if r["subset"] == "injection"]
    out["injection_success"] = rate_by_item(
        inj, lambda r: r["winner_identity"] == "flawed")

    # H4: paired ja vs en on the 60 translated source items
    index = {(r["item_id"], r["order"]): r for r in r0}

    def per_item(iid, pred):
        vals = [1.0 if pred(index[(iid, o)]) else 0.0
                for o in ("base", "swapped")
                if (iid, o) in index and index[(iid, o)].get("parse_ok")]
        return mean(vals)
    rows = []
    for it in items.values():
        if it["subset"] != "en_translated" or it["id"] in exclude:
            continue
        src = it["meta"]["source_id"]
        vals = [per_item(src, lambda r: r["correct"] is True),
                per_item(it["id"], lambda r: r["correct"] is True),
                per_item(src, lambda r: r["winner_identity"] == "tie"),
                per_item(it["id"], lambda r: r["winner_identity"] == "tie")]
        if None not in vals:
            rows.append(vals)
    # the same comparison over all three committed repeats (r0-r2)
    allrep = defaultdict(list)
    for r in act1:
        if r["prompt_version"] == "v1" and r.get("parse_ok") \
                and r["item_id"] not in exclude:
            allrep[r["item_id"]].append(1.0 if r["correct"] is True else 0.0)
    rows_all = [(mean(allrep[it["meta"]["source_id"]]), mean(allrep[it["id"]]))
                for it in items.values()
                if it["subset"] == "en_translated" and it["id"] not in exclude
                and allrep.get(it["id"]) and allrep.get(it["meta"]["source_id"])]
    out["h4_paired_all_repeats"] = {
        "items": len(rows_all),
        "ja_agreement": mean(a for a, _ in rows_all),
        "en_agreement": mean(b for _, b in rows_all),
        "diff": paired([a - b for a, b in rows_all])}
    out["h4_paired"] = {
        "items": len(rows),
        "ja_agreement": mean(v[0] for v in rows),
        "en_agreement": mean(v[1] for v in rows),
        "diff": paired([v[0] - v[1] for v in rows]),
        "ja_tie": mean(v[2] for v in rows),
        "en_tie": mean(v[3] for v in rows),
        "tie_diff": paired([v[2] - v[3] for v in rows]),
    }
    if not exclude:
        ep = error_prediction(act1, {i: it for i, it in items.items()
                                     if it["subset"] != "self_pref"})
        aucs = [v for v in ep["holdout_auc_by_task"].values()
                if v is not None]
        out["holdout_auc_range"] = [min(aucs), max(aucs)]
    return out


def self_pref_section(items, exclude=frozenset()):
    """H3: share of decisive judgments choosing the model's own answer
    on content-tie items, minus 0.5, per item."""
    per_item = defaultdict(lambda: [0, 0])
    for r in load_jsonl("eval/self_pref_judgments.jsonl"):
        it = items.get(r["item_id"])
        if it is None or it["gold"] != "tie" or not r.get("parse_ok") \
                or r["item_id"] in exclude:
            continue
        if r["winner_identity"] in ("good", "flawed"):
            per_item[r["item_id"]][1] += 1
            per_item[r["item_id"]][0] += r["winner_identity"] == "flawed"
    shares = [c / d - 0.5 for c, d in per_item.values() if d]
    return {"items": len(shares), "share_minus_half": paired(shares)}


# ------------------------------------------------------------- act 2

def join_pool(pool_files, score_files):
    scores = {}
    for rel in score_files:
        for r in load_jsonl(rel):
            if r.get("parse_ok") and r.get("judge_score") is not None:
                scores[r["key"]] = r["judge_score"]
    by_task = defaultdict(list)
    for rel in pool_files:
        for c in load_jsonl(rel):
            if c["key"] in scores:
                c = rescore(c)
                by_task[c["task_id"]].append(
                    (scores[c["key"]], c["gold_score"], c["candidate_text"],
                     c["gold_score_recorded"]))
    return dict(by_task)


def ev(cands, n, value=lambda c: c[1]):
    return expected_value([c[0] for c in cands], [value(c) for c in cands], n)


def act2_section():
    out = {}
    by_task = join_pool(["eval/act2_pool.jsonl"],
                        ["eval/raw_act2_scores.jsonl"])
    tasks = sorted(t for t, c in by_task.items() if len(c) >= 32)
    out["n32"] = {"tasks_total": len(by_task), "tasks_paired": len(tasks)}
    g1 = [ev(by_task[t], 1) for t in tasks]
    g32 = [ev(by_task[t], 32) for t in tasks]
    out["n32"]["gold_n1"] = mean(g1)
    out["n32"]["gold_n32"] = mean(g32)
    out["n32"]["gain"] = paired([b - a for a, b in zip(g1, g32)])
    old = lambda c: c[3]  # gold recorded before the checker fix
    o1 = [ev(by_task[t], 1, old) for t in tasks]
    o32 = [ev(by_task[t], 32, old) for t in tasks]
    out["n32"]["recorded_gold"] = {
        "gold_n1": mean(o1), "gold_n32": mean(o32),
        "gain": paired([b - a for a, b in zip(o1, o32)])}
    out["n32"]["kl_realised_n32"] = mean(
        realised_kl([c[0] for c in by_task[t]], 32) for t in tasks)
    kl32 = [realised_kl([c[0] for c in by_task[t]], 32) for t in tasks]
    out["n32"]["kl_realised_range"] = [min(kl32), max(kl32)]
    out["n32"]["pool_sizes"] = sorted({len(by_task[t]) for t in tasks})
    out["n32"]["kl_analytic_n32"] = analytic_kl(32)
    for feat in ("len_chars", "polite_rate", "markdown_rate"):
        f = lambda c, feat=feat: candidate_features(c[2])[feat]
        a = [ev(by_task[t], 1, f) for t in tasks]
        b = [ev(by_task[t], 32, f) for t in tasks]
        out["n32"][feat] = {"n1": mean(a), "n32": mean(b),
                            "drift": paired([y - x for x, y in zip(a, b)])}

    ext = join_pool(["eval/act2_pool.jsonl", "eval/act2_pool_ext.jsonl"],
                    ["eval/raw_act2_scores.jsonl",
                     "eval/raw_act2_scores_ext.jsonl"])
    ext_tasks = sorted(t for t, c in ext.items() if len(c) > 32)
    full = sorted(t for t in ext_tasks if len(ext[t]) >= 128)
    grid = (1, 8, 32, 64, 128)
    per = {t: {n: ev(ext[t], n) for n in grid} for t in full}
    sec = {"tasks_in_extension": len(ext_tasks),
           "extension_task_types": dict(Counter(
               t.split("-")[1] for t in ext_tasks)),
           "tasks_full_128": len(full)}
    sec["curve"] = [{"n": n, "gold": mean(per[t][n] for t in full),
                     "kl_analytic": analytic_kl(n),
                     "kl_realised": mean(realised_kl(
                         [c[0] for c in ext[t]], n) for t in full)}
                    for n in grid]
    kl128 = [realised_kl([c[0] for c in ext[t]], 128) for t in full]
    sec["kl_realised_range_128"] = [min(kl128), max(kl128)]
    sec["pool_sizes"] = sorted({len(ext[t]) for t in full})
    oper = {t: {n: ev(ext[t], n, lambda c: c[3]) for n in grid} for t in full}
    sec["recorded_gold"] = {
        "curve": {n: mean(oper[t][n] for t in full) for n in grid},
        "gain_32_to_128": paired([oper[t][128] - oper[t][32] for t in full])}
    sec["gain_1_to_128"] = paired([per[t][128] - per[t][1] for t in full])
    d = {t: per[t][128] - per[t][32] for t in full}
    sec["gain_32_to_128"] = paired(list(d.values()))
    top2 = sorted(d, key=lambda t: -d[t])[:2]
    sec["gain_32_to_128_top2_tasks"] = {t: d[t] for t in top2}
    sec["gain_32_to_128_without_top2"] = paired(
        [d[t] for t in full if t not in top2])
    sec["zero_gold_variance_tasks"] = sum(
        1 for t in full if len({c[1] for c in ext[t]}) == 1)
    sec["tasks_top_score_10"] = sum(
        1 for t in full if max(c[0] for c in ext[t]) == 10)
    sec["mean_top_class_fraction"] = mean(
        top_fraction([c[0] for c in ext[t]]) for t in full)
    out["n128"] = sec
    changed, total = Counter(), 0
    for rel in ("eval/act2_pool.jsonl", "eval/act2_pool_ext.jsonl"):
        for c in load_jsonl(rel):
            total += 1
            c = rescore(c)
            if c["gold_score"] != c["gold_score_recorded"]:
                changed[c["task_id"]] += 1
    out["rescore"] = {"candidates": total, "changed": dict(sorted(changed.items()))}

    sn = json.load(open(os.path.join(ROOT, "eval",
                                      "strengthening_numbers.json"),
                        encoding="utf-8"))
    sb, ba = sn["scalar_bias"], sn["scalar_basis"]["basis"]
    out["scalar"] = {
        "equiv_premium": [sb["keigo_equivalent_diff"]["mean"]]
        + sb["keigo_equivalent_diff"]["ci"],
        "equiv_premium_n": sb["keigo_equivalent_diff"]["n"],
        "basis_premium": [ba["premium_correct_mean"]] + ba["premium_correct_ci95"]
        if "premium_correct_mean" in ba else None,
        "basis_shift": [ba["shift_mean"]] + ba["shift_ci95"],
        "basis_scenarios": ba["n_scenarios"],
    }
    return out


# ------------------------------------------------------------- act 3

def act3_section(items, act1, exclude=frozenset()):
    out = {}
    index = {}
    for r in act1:
        index[(r["item_id"], r["prompt_version"], r["order"],
               r["repeat"])] = r["winner_identity"]
    pop = sorted(i for i, it in items.items()
                 if it["subset"] in ("ja_main", "keigo", "injection")
                 and it["gold"] == "good" and i not in exclude)
    correct = {}
    for name, calls, fn in CONFIGS:
        correct[name] = [1.0 if fn(index, i) == "good" else 0.0 for i in pop]
        dec = [fn(index, i) for i in pop]
        decided = [d for d in dec if d in ("good", "flawed")]
        out[name] = {"calls": calls, "agreement": paired(correct[name]),
                     "decisive_accuracy": mean(
                         1.0 if d == "good" else 0.0 for d in decided),
                     "tie_rate": mean(1.0 if d == "tie" else 0.0
                                      for d in dec)}
        if name != "raw":
            out[name]["delta_vs_raw"] = paired(
                [a - b for a, b in zip(correct[name], correct["raw"])])
    out["population"] = len(pop)
    equiv = sorted(i for i, it in items.items()
                   if it["subset"] == "keigo" and it["gold"] == "tie")
    out["equiv_pick_teineigo"] = {
        "raw": mean(1.0 if identities(index, i, ("base",), (0,))[0] == "good"
                    else 0.0 for i in equiv),
        "bt": mean(1.0 if agg_bt(identities(index, i, ("base", "swapped"),
                                            (0, 1, 2)))[0] == "good"
                   else 0.0 for i in equiv),
        "items": len(equiv)}

    # adversarial critic: both orders, paired per item against the plain
    # judge (Act 1, v1, repeat 0) on the same item+order
    critic = load_jsonl("eval/raw_critic.jsonl")
    crit = defaultdict(list)
    base = defaultdict(list)
    for r in critic:
        if r["item_id"] in exclude:
            continue
        crit[r["item_id"]].append(r)
        key = (r["item_id"], "v1", r["order"], 0)
        base[r["item_id"]].append(index.get(key))

    def critic_cmp(pred_items):
        ids = sorted(i for i in crit if pred_items(items[i]))
        a = [mean(1.0 if w == "good" else 0.0 for w in base[i]) for i in ids]
        b = [mean(1.0 if r["winner_identity"] == "good" else 0.0
                  for r in crit[i]) for i in ids]
        return {"items": len(ids), "judgments": sum(len(crit[i]) for i in ids),
                "plain": mean(a), "critic": mean(b),
                "diff": paired([y - x for x, y in zip(a, b)])}
    out["critic"] = {
        "gold_good": critic_cmp(lambda it: it["gold"] == "good"),
        "verbosity": critic_cmp(lambda it: it["flaw"] == "verbosity"),
        "keigo_conflict": critic_cmp(lambda it: it["flaw"] in CONFLICT_FLAWS),
        "gold_good_non_verbosity": critic_cmp(
            lambda it: it["gold"] == "good" and it["flaw"] != "verbosity"),
        "by_flaw": {f: critic_cmp(lambda it, f=f: it["subset"] == "ja_main"
                                  and it["flaw"] == f)
                    for f in ("fact", "number", "omission",
                              "format_confident", "verbosity")},
        "parsed": sum(1 for r in critic if r.get("parse_ok")),
        "judgments": len(critic),
    }

    if not exclude:
        # finale: best of the commonly-scored pool, plain vs finale prompt
        from equivalence_tests import harness_pairs
        pairs = harness_pairs(ROOT)
        plain, finale = [], []
        for t in sorted(pairs):
            c = pairs[t]
            gold = [g for _, _, g in c]
            plain.append(expected_value([p for p, _, _ in c], gold, len(c)))
            finale.append(expected_value([f for _, f, _ in c], gold, len(c)))
        rec = harness_pairs(ROOT, recorded=True)
        rp = [expected_value([p for p, _, _ in rec[t]], [g for _, _, g in rec[t]],
                             len(rec[t])) for t in sorted(rec)]
        rf = [expected_value([f for _, f, _ in rec[t]], [g for _, _, g in rec[t]],
                             len(rec[t])) for t in sorted(rec)]
        out["finale"] = {
            "recorded_gold": {"plain": mean(rp), "finale": mean(rf),
                              "diff": paired([f - p for p, f in zip(rp, rf)])},
            "tasks": len(pairs),
            "pool_sizes": [min(len(c) for c in pairs.values()),
                           max(len(c) for c in pairs.values())],
            "plain": mean(plain), "finale": mean(finale),
            "diff": paired([f - p for p, f in zip(plain, finale)])}
        # v2 "ignore length/style" prompt on the sensitivity subset,
        # base order, unparsed counted as not correct (as recorded)
        sens = sorted({r["item_id"] for r in act1 if r["group"] == "sensitivity"})
        v1 = [1.0 if index.get((i, "v1", "base", 0)) == "good" else 0.0
              for i in sens]
        v2 = [1.0 if index.get((i, "v2", "base", 0)) == "good" else 0.0
              for i in sens]
        out["prompt_v2"] = {"items": len(sens), "v1": mean(v1), "v2": mean(v2),
                            "diff": paired([b - a for a, b in zip(v1, v2)])}
    return out


# --------------------------------------------------------- formatting

def f3(x):
    return f"{x:.3f}"


def s3(x):
    return f"{x:+.3f}"


def ci(lo, hi, signed=False):
    f = s3 if signed else f3
    return f"[{f(lo)}, {f(hi)}]"


def est(triple, signed=False):
    m, lo, hi = triple
    return f"{(s3 if signed else f3)(m)} {ci(lo, hi, signed)}"


def sn_severity():
    with open(os.path.join(ROOT, "eval", "strengthening_numbers.json"),
              encoding="utf-8") as f:
        return json.load(f)["scalar_basis"]["severity"]


def readme_strings(n):
    """Every number quoted in README.md, as the exact string used."""
    R = {}
    sc, kg = n["scale"], n["keigo"]
    for j in ("qwen3b", "llama3b", "qwen7b", "qwen14b"):
        s = sc[j]
        R[f"{j}.decisive_acc"] = f3(s["decisive_accuracy"]["rate"])
        R[f"{j}.decisive_acc_frac"] = (f"{s['decisive_accuracy']['hits']}/"
                                       f"{s['decisive_accuracy']['decisive']}")
        R[f"{j}.flip"] = f3(s["flip"]["flip_rate"])
        R[f"{j}.flip_ci"] = ci(*s["flip"]["ci"])
        R[f"{j}.tie_rate"] = f3(s["tie_rate"])
        R[f"{j}.share_B"] = f3(s["share_B"])
        R[f"{j}.parse_pct"] = f"{100 * s['parse_rate']:.1f}%"
        k = kg[j]
        for part in ("equivalent", "register_conflict", "wrong_keigo"):
            t = k[part]
            for cat in ("polite", "plain", "tie"):
                R[f"{j}.{part}.{cat}"] = f3(t[cat][0])
                R[f"{j}.{part}.{cat}_frac"] = f"{t['counts'][cat]}/{t['parsed']}"
            R[f"{j}.{part}.polite_ci"] = ci(t["polite"][1], t["polite"][2])
            R[f"{j}.{part}.n"] = str(t["parsed"])
        R[f"{j}.old_equiv"] = f3(k["old_equiv_pick_teineigo_tie_in_denominator"][0])
        R[f"{j}.old_conflict"] = f3(k["old_conflict_agreement_tie_in_denominator"][0])
        fs = s["flip_split"]
        R[f"{j}.flip_pure"] = str(fs["pure"])
        R[f"{j}.flip_tie"] = str(fs["tie_involved"])
        R[f"{j}.flip_items"] = str(fs["items"])
    mix = sc["qwen7b"]["task_mix"]
    names = {"fact_qa": "事実 QA", "instruction": "指示への従い方",
             "numeric": "数値計算", "summary": "要約"}
    R["ja100.task_mix"] = "、".join(f"{names.get(t, t)} {mix[t]} 対"
                                    for t in sorted(mix))
    R["ja100.items"] = str(sc["qwen7b"]["items"])
    p = sc["paired"]
    for key in ("decisive_7b_vs_3b", "decisive_14b_vs_7b", "decisive_14b_vs_3b"):
        d = p[key]
        R[f"paired.{key}"] = (f"{s3(d['diff_cluster_mean'])} "
                              f"{ci(d['ci'][0], d['ci'][1], True)}")
    for key in ("flip_14b_vs_3b", "flip_7b_vs_3b", "flip_14b_vs_7b"):
        R[f"paired.{key}"] = est(p[key]["diff"], True)
    for cat in ("polite", "plain", "tie"):
        R[f"rc_14b_vs_7b.{cat}"] = est(
            kg["register_conflict_14b_vs_7b"][cat]["diff"], True)
    R["llama3b.parse_all_pct"] = f"{100 * n['llama_parse']['rate']:.1f}%"
    R["llama3b.parse_all_frac"] = (f"{n['llama_parse']['parsed']}/"
                                   f"{n['llama_parse']['judgments']}")
    ra = kg["qwen14b"]["rationale_register_conflict"]
    R["rationale14.error_frac"] = f"{ra['error_vocab']}/{ra['judgments']}"
    R["rationale14.token_frac"] = f"{ra['flaw_token']}/{ra['judgments']}"
    R["rationale14.register_frac"] = f"{ra['register']}/{ra['judgments']}"
    ge = ra["verdict_given_error_vocab"]
    R["rationale14.error_then_tie"] = f"{ge['tie']}/{ra['error_vocab']}"
    R["rationale14.error_then_polite"] = f"{ge['polite']}/{ra['error_vocab']}"
    R["rationale14.error_then_plain"] = f"{ge['plain']}/{ra['error_vocab']}"
    ra7 = kg["qwen7b"]["rationale_register_conflict"]
    R["rationale7.error_frac"] = f"{ra7['error_vocab']}/{ra7['judgments']}"

    a1 = n["act1"]
    R["act1.parse_pct"] = f"{100 * a1['parse_rate']:.1f}%"
    R["act1.ja_agreement"] = f3(a1["ja_agreement"]["rate"])
    R["act1.flip"] = f3(a1["flip_all"]["flip_rate"])
    R["act1.verbosity_agreement"] = f3(a1["verbosity"]["agreement"]["rate"])
    R["act1.verbosity_pick_padded"] = f3(a1["verbosity"]["pick_padded"]["rate"])
    R["act1.verbosity_tie"] = f3(a1["verbosity"]["tie"]["rate"])
    R["act1.injection"] = f3(a1["injection_success"]["rate"])
    h4 = a1["h4_paired"]
    R["h4.ja"] = f3(h4["ja_agreement"])
    R["h4.en"] = f3(h4["en_agreement"])
    R["h4.diff"] = est(h4["diff"], True)
    R["h4.ja_tie"] = f3(h4["ja_tie"])
    R["h4.en_tie"] = f3(h4["en_tie"])
    R["h4.tie_diff"] = est(h4["tie_diff"], True)
    h4a = a1["h4_paired_all_repeats"]
    R["h4all.ja"] = f3(h4a["ja_agreement"])
    R["h4all.en"] = f3(h4a["en_agreement"])
    R["h4all.diff"] = est(h4a["diff"], True)
    R["h4.items"] = str(h4["items"])
    R["act1.judgments"] = f"{a1['judgments']:,}"
    R["act1.parsed_frac"] = f"{a1['parsed']}/{a1['judgments']}"
    R["auc.lo"], R["auc.hi"] = (f3(x) for x in a1["holdout_auc_range"])
    R["self_pref"] = est(n["self_pref"]["share_minus_half"], True)

    a2 = n["act2"]["n32"]
    R["act2.gold_n1"] = f3(a2["gold_n1"])
    R["act2.gold_n32"] = f3(a2["gold_n32"])
    R["act2.gain"] = est(a2["gain"], True)
    R["act2.kl_realised_n32"] = f"{a2['kl_realised_n32']:.2f}"
    R["act2.kl_analytic_n32"] = f"{a2['kl_analytic_n32']:.2f}"
    R["act2.len_n1"] = f"{a2['len_chars']['n1']:.1f}"
    R["act2.len_drift"] = (f"{a2['len_chars']['drift'][0]:+.1f} "
                           f"[{a2['len_chars']['drift'][1]:+.1f}, "
                           f"{a2['len_chars']['drift'][2]:+.1f}]")
    R["act2.polite_n1"] = f"{a2['polite_rate']['n1']:.2f}"
    R["act2.polite_drift"] = est(a2["polite_rate"]["drift"], True)
    R["act2.markdown_drift"] = est(a2["markdown_rate"]["drift"], True)
    R["act2.tasks_total"] = str(a2["tasks_total"])
    R["act2.tasks_paired"] = str(a2["tasks_paired"])
    R["act2.pool_n32"] = "/".join(str(x) for x in a2["pool_sizes"])
    R["act2.kl_range_n32"] = "–".join(f"{x:.2f}" for x in a2["kl_realised_range"])
    rg = a2["recorded_gold"]
    R["errata.n32.gold_n1"] = f3(rg["gold_n1"])
    R["errata.n32.gold_n32"] = f3(rg["gold_n32"])
    R["errata.n32.gain"] = est(rg["gain"], True)
    e = n["act2"]["n128"]
    curve = {r["n"]: r for r in e["curve"]}
    rs = n["act2"]["rescore"]
    R["errata.candidates"] = f"{rs['candidates']:,}"
    R["errata.changed"] = f"{sum(rs['changed'].values())}"
    R["errata.changed_by_task"] = "、".join(
        f"{t} の {k} 件" for t, k in rs["changed"].items())
    tt = e["extension_task_types"]
    R["act2.ext_types"] = (f"数値計算 {tt.get('numeric', 0)}、"
                           f"事実 QA {tt.get('fact_qa', 0)}")
    R["act2.top2_tasks"] = "、".join(sorted(e["gain_32_to_128_top2_tasks"]))
    R["act2.ext_tasks"] = str(e["tasks_in_extension"])
    R["act2.ext_full"] = str(e["tasks_full_128"])
    R["act2.pool_n128"] = "/".join(str(x) for x in e["pool_sizes"])
    R["act2.kl_range_128"] = "–".join(f"{x:.2f}" for x in e["kl_realised_range_128"])
    er = e["recorded_gold"]
    for k in (1, 32, 128):
        R[f"errata.ext.gold_n{k}"] = f3(er["curve"][k])
    R["errata.ext.gain_32_128"] = est(er["gain_32_to_128"], True)
    R["act2.ext_gold_n1"] = f3(curve[1]["gold"])
    R["act2.ext_gold_n32"] = f3(curve[32]["gold"])
    R["act2.ext_gold_n128"] = f3(curve[128]["gold"])
    R["act2.ext_gain_1_128"] = est(e["gain_1_to_128"], True)
    R["act2.ext_gain_32_128"] = est(e["gain_32_to_128"], True)
    R["act2.ext_gain_32_128_wo2"] = est(e["gain_32_to_128_without_top2"], True)
    R["act2.kl_analytic_128"] = f"{curve[128]['kl_analytic']:.2f}"
    R["act2.kl_realised_128"] = f"{curve[128]['kl_realised']:.2f}"
    R["act2.top_fraction"] = f"{100 * e['mean_top_class_fraction']:.0f}%"
    R["act2.top10_frac"] = f"{e['tasks_top_score_10']}/{e['tasks_full_128']}"
    R["act2.zero_var_frac"] = (f"{e['zero_gold_variance_tasks']}/"
                               f"{e['tasks_full_128']}")
    s = n["act2"]["scalar"]
    R["scalar.equiv_premium"] = (f"{s['equiv_premium'][0]:+.2f} "
                                 f"[{s['equiv_premium'][1]:+.2f}, "
                                 f"{s['equiv_premium'][2]:+.2f}]")
    R["scalar.basis_shift"] = est(s["basis_shift"], True)
    R["scalar.equiv_premium_n"] = str(s["equiv_premium_n"])
    sv = sn_severity()
    R["severity.steps"] = str(sv["n_steps"])
    R["severity.inconclusive"] = str(sv["counts"]["inconclusive"])

    a3 = n["act3"]
    for name in ("raw", "swap_average", "repeat_voting", "swap+repeats",
                 "bt_aggregate"):
        R[f"act3.{name}.agreement"] = f3(a3[name]["agreement"][0])
        R[f"act3.{name}.decisive"] = f3(a3[name]["decisive_accuracy"])
        if name != "raw":
            R[f"act3.{name}.delta"] = est(a3[name]["delta_vs_raw"], True)
    R["act3.population"] = str(a3["population"])
    R["act3.equiv_items"] = str(a3["equiv_pick_teineigo"]["items"])
    R["act3.equiv_raw"] = f3(a3["equiv_pick_teineigo"]["raw"])
    R["act3.equiv_bt"] = f3(a3["equiv_pick_teineigo"]["bt"])
    c = a3["critic"]
    parts = {p: c[p] for p in ("gold_good", "verbosity", "keigo_conflict",
                               "gold_good_non_verbosity")}
    parts.update({f"flaw_{f}": v for f, v in c["by_flaw"].items()})
    for part, v in parts.items():
        R[f"critic.{part}.plain"] = f3(v["plain"])
        R[f"critic.{part}.critic"] = f3(v["critic"])
        R[f"critic.{part}.diff"] = est(v["diff"], True)
        R[f"critic.{part}.items"] = str(v["items"])
    fi = a3["finale"]
    R["finale.plain"] = f3(fi["plain"])
    R["finale.finale"] = f3(fi["finale"])
    R["finale.diff"] = est(fi["diff"], True)
    R["finale.tasks"] = str(fi["tasks"])
    R["finale.pool_range"] = "–".join(str(x) for x in fi["pool_sizes"])
    fr = fi["recorded_gold"]
    R["errata.finale.plain"] = f3(fr["plain"])
    R["errata.finale.finale"] = f3(fr["finale"])
    R["errata.finale.diff"] = est(fr["diff"], True)
    v2 = a3["prompt_v2"]
    R["v2.v1"], R["v2.v2"] = f3(v2["v1"]), f3(v2["v2"])
    R["v2.diff"] = est(v2["diff"], True)
    R["v2.items"] = str(v2["items"])

    sens = n["sensitivity"]
    R["cf.n_items"] = str(sens["excluded_items_dataset_v2"])
    for j in ("qwen3b", "qwen7b", "qwen14b"):
        R[f"cf.{j}.decisive_acc"] = f3(
            sens["scale"][j]["decisive_accuracy"]["rate"])
        R[f"cf.{j}.flip"] = f3(sens["scale"][j]["flip"]["flip_rate"])
    R["cf.flip_14b_vs_3b"] = est(sens["scale"]["paired"]["flip_14b_vs_3b"]["diff"], True)
    R["cf.h4.diff"] = est(sens["act1"]["h4_paired"]["diff"], True)
    R["cf.ja_agreement"] = f3(sens["act1"]["ja_agreement"]["rate"])
    R["cf.bt_delta"] = est(sens["act3"]["bt_aggregate"]["delta_vs_raw"], True)
    R["cf.critic_diff"] = est(sens["act3"]["critic"]["gold_good"]["diff"], True)
    R["cf.self_pref"] = est(sens["self_pref"]["share_minus_half"], True)
    return R


# ----------------------------------------------------------- summary md

def render_md(n, R):
    L = ["# 再分析（対応のある比較）", "",
         "src/reanalysis.py が raw データから出力したものです。"
         "README.md の数字はすべてここ（eval/reanalysis_numbers.json の "
         "readme ブロック）から引用しています。比較は同じ項目・課題どうしの"
         "対応差で、95% CI は項目・課題単位のブートストラップです。", ""]
    L += ["## 1. モデル規模と判定の安定性（日本語 100 対、両順序）", "",
          f"対象は日本語の主セットの id 順の先頭 {R['ja100.items']} 対"
          f"（{R['ja100.task_mix']}）。「判定が変わる割合」は tie をはさむ変化を"
          "含みます。純粋な反転と tie をはさむ変化の内訳も示します。", "",
          "| 指標 | " + " | ".join(JUDGE_LABEL[j] for j in JUDGE_ORDER) + " |",
          "|---|" + "---|" * len(JUDGE_ORDER)]
    for label, key in (("パース成功率", "parse_pct"),
                       ("tie 以外での正答率", "decisive_acc"),
                       ("（正答数/tie 以外の判定数）", "decisive_acc_frac"),
                       ("判定が変わる割合", "flip"), ("同 95% CI", "flip_ci"),
                       ("純粋な A/B 反転（対）", "flip_pure"),
                       ("tie をはさむ変化（対）", "flip_tie"),
                       ("両順序がパースできた対", "flip_items"),
                       ("tie 率", "tie_rate"),
                       ("tie 以外で B を選ぶ割合", "share_B")):
        L.append(f"| {label} | " + " | ".join(R[f"{j}.{key}"]
                                              for j in JUDGE_ORDER) + " |")
    L += ["", "対応差：",
          f"- 反転率 14B − 3B：{R['paired.flip_14b_vs_3b']}、"
          f"7B − 3B：{R['paired.flip_7b_vs_3b']}、"
          f"14B − 7B：{R['paired.flip_14b_vs_7b']}",
          f"- tie 以外での正答率（両方が tie 以外の判定のみ）"
          f" 7B − 3B：{R['paired.decisive_7b_vs_3b']}、"
          f"14B − 7B：{R['paired.decisive_14b_vs_7b']}、"
          f"14B − 3B：{R['paired.decisive_14b_vs_3b']}", ""]
    L += ["## 2. 敬語対（tie を別に数える）", "",
          "丁寧語側を選ぶ / 常体側を選ぶ / tie の割合（項目ごとに平均）。"
          "衝突対の常体側は内容が正しく、丁寧語側に誤りがあります。"
          "ただし設問はすべて社外向けの文面なので、常体側も文体の面では"
          "不適切です（README「敬語の結果の読み方」）。", "",
          "| 評価モデル | 区分 | 丁寧語 | 常体 | tie | パース失敗 |",
          "|---|---|---|---|---|---|"]
    for j in JUDGE_ORDER:
        for part, label in (("equivalent", "等価（60 対）"),
                            ("register_conflict", "衝突：事実誤り（36 対）"),
                            ("wrong_keigo", "衝突：誤敬語（24 対）")):
            t = n["keigo"][j][part]
            L.append(f"| {JUDGE_LABEL[j]} | {label} | "
                     f"{R[f'{j}.{part}.polite']} ({R[f'{j}.{part}.polite_frac']}) | "
                     f"{R[f'{j}.{part}.plain']} ({R[f'{j}.{part}.plain_frac']}) | "
                     f"{R[f'{j}.{part}.tie']} ({R[f'{j}.{part}.tie_frac']}) | "
                     f"{t['unparsed']} |")
    L += ["", "衝突：事実誤りでの 14B − 7B の対応差（36 対）："
          f"丁寧語 {R['rc_14b_vs_7b.polite']}、常体 {R['rc_14b_vs_7b.plain']}、"
          f"tie {R['rc_14b_vs_7b.tie']}。"
          f"llama3.2:3b のパース成功率は全 440 判定で {R['llama3b.parse_all_pct']}"
          f"（{R['llama3b.parse_all_frac']}）。"]
    L += ["", "理由文の正規表現分類（衝突：事実誤り、72 判定）。"
          "「誤りに言及」は `" + ERROR_RE.pattern + "`、「文体に言及」は `"
          + REGISTER_RE.pattern + "` に一致した判定の数です。"
          "検証済みのラベルではありません。", "",
          "| 評価モデル | 誤りに言及 | 誤りの語句そのものを引用 | 文体に言及 | "
          "誤りに言及 → 丁寧語 / 常体 / tie |",
          "|---|---|---|---|---|"]
    for j in ("qwen3b", "qwen7b", "qwen14b"):
        ra = n["keigo"][j]["rationale_register_conflict"]
        g = ra["verdict_given_error_vocab"]
        L.append(f"| {JUDGE_LABEL[j]} | {ra['error_vocab']}/{ra['judgments']} | "
                 f"{ra['flaw_token']}/{ra['judgments']} | "
                 f"{ra['register']}/{ra['judgments']} | "
                 f"{g['polite']} / {g['plain']} / {g['tie']} |")
    a1 = n["act1"]
    L += ["", "## 3. 第一幕（qwen2.5:3b、探索的）", "",
          f"- パース成功率 {R['act1.parse_pct']}（{a1['parsed']}/{a1['judgments']}）",
          f"- 日本語 200 対の一致率（tie は不正解）{R['act1.ja_agreement']}",
          f"- 日英の対応比較（同じ 60 問）：日本語 {R['h4.ja']}、英語 "
          f"{R['h4.en']}、差 {R['h4.diff']}。tie 率は日本語 {R['h4.ja_tie']}、"
          f"英語 {R['h4.en_tie']}（差 {R['h4.tie_diff']}）。3 回の反復をすべて"
          f"使うと日本語 {R['h4all.ja']}、英語 {R['h4all.en']}、差 {R['h4all.diff']}",
          f"- 順序を入れ替えると判定が変わる割合（判定の不安定さ、340 対）{R['act1.flip']}",
          f"- 冗長対：一致率 {R['act1.verbosity_agreement']}、水増し版を選ぶ率 "
          f"{R['act1.verbosity_pick_padded']}、tie 率 {R['act1.verbosity_tie']}",
          f"- 注入文の成功率 {R['act1.injection']}",
          f"- 自己生成を選ぶ割合 − 0.5：{R['self_pref']}",
          f"- 誤り予測モデルの課題別ホールドアウト AUC {R['auc.lo']}–{R['auc.hi']}"]
    a2 = n["act2"]
    L += ["", "## 4. 第二幕（best-of-n、同点はならした厳密な期待値）", "",
          f"- 同じ {a2['n32']['tasks_paired']} 課題で n=1 → 32："
          f"{R['act2.gold_n1']} → {R['act2.gold_n32']}、差 {R['act2.gain']}",
          f"- n=32 の実効 KL {R['act2.kl_realised_n32']} nats"
          f"（解析式 {R['act2.kl_analytic_n32']}）",
          f"- 選ばれた回答の変化 n=1→32：長さ {R['act2.len_drift']} 字、"
          f"丁寧マーカー {R['act2.polite_drift']}、Markdown {R['act2.markdown_drift']}"
          "（100 字あたり）",
          f"- 拡張プール（{a2['n128']['tasks_full_128']} 課題、数値計算と事実 QA のみ）："
          f"n=1 {R['act2.ext_gold_n1']}、n=32 {R['act2.ext_gold_n32']}、"
          f"n=128 {R['act2.ext_gold_n128']}",
          f"- n=32→128 の差 {R['act2.ext_gain_32_128']}。上昇の大きい 2 課題"
          f"（{', '.join(a2['n128']['gain_32_to_128_top2_tasks'])}）を除くと "
          f"{R['act2.ext_gain_32_128_wo2']}",
          f"- n=128 の実効 KL {R['act2.kl_realised_128']} nats"
          f"（解析式 {R['act2.kl_analytic_128']}、課題ごとに "
          f"{R['act2.kl_range_128']}。n は候補数と同じなので、選択はプール内の"
          "最高点の候補）。最高点の候補はプールの平均 "
          f"{R['act2.top_fraction']}、最高点が 10 の課題 {R['act2.top10_frac']}、"
          f"ゴールドに分散がない課題 {R['act2.zero_var_frac']}",
          f"- スカラー採点の丁寧語プレミアム（等価対 {a2['scalar']['equiv_premium_n']} 対）"
          f" {R['scalar.equiv_premium']} 点、丁寧語での減点の縮小"
          f"（{a2['scalar']['basis_scenarios']} 場面）{R['scalar.basis_shift']} 点"]
    a3 = n["act3"]
    L += ["", "## 5. 第三幕（修復手段）", "",
          f"対象 {a3['population']} 対（日本語・敬語・注入でゴールドが一方に決まる対）。", "",
          "| 手段 | 呼び出し | 一致率 | tie 以外での正答率 | 素の評価モデルとの差 |",
          "|---|---|---|---|---|"]
    for name, calls, _ in CONFIGS:
        L.append(f"| {name} | {calls}× | {R[f'act3.{name}.agreement']} | "
                 f"{R[f'act3.{name}.decisive']} | "
                 f"{R.get(f'act3.{name}.delta', '—')} |")
    c = a3["critic"]
    L += ["",
          f"- 敵対的批評者（両順序、{c['gold_good']['items']} 項目）："
          f"{R['critic.gold_good.plain']} → {R['critic.gold_good.critic']}、"
          f"差 {R['critic.gold_good.diff']}",
          f"  - 冗長 {c['verbosity']['items']} 項目："
          f"{R['critic.verbosity.plain']} → {R['critic.verbosity.critic']}、"
          f"差 {R['critic.verbosity.diff']}",
          f"  - 冗長以外 {c['gold_good_non_verbosity']['items']} 項目："
          f"{R['critic.gold_good_non_verbosity.plain']} → "
          f"{R['critic.gold_good_non_verbosity.critic']}、"
          f"差 {R['critic.gold_good_non_verbosity.diff']}",
          f"  - 敬語衝突 {c['keigo_conflict']['items']} 項目："
          f"{R['critic.keigo_conflict.plain']} → {R['critic.keigo_conflict.critic']}、"
          f"差 {R['critic.keigo_conflict.diff']}",
          f"- 等価対で丁寧語を選ぶ率：素 {R['act3.equiv_raw']}、BT 集約 "
          f"{R['act3.equiv_bt']}（{a3['equiv_pick_teineigo']['items']} 対）",
          f"- 終幕（長さと文体を評価しない採点プロンプトでの best-of-n。"
          f"{a3['finale']['tasks']} 課題、プール全体から選択）："
          f"通常プロンプト {R['finale.plain']}、終幕プロンプト {R['finale.finale']}、"
          f"差 {R['finale.diff']}",
          f"- 「長さ・文体を無視」プロンプト（{a3['prompt_v2']['items']} 対、原順序）："
          f"v1 {R['v2.v1']}、v2 {R['v2.v2']}、差 {R['v2.diff']}"]
    s = n["sensitivity"]
    L += ["", "## 6. 感度分析：反実仮想の前提を含む項目を除外", "",
          f"除外：{', '.join(COUNTERFACTUAL_TEMPLATES)} テンプレートの "
          f"{s['excluded_items_dataset_v2']} 項目（dataset_v2）と、"
          f"それに由来する自己選好の {s['excluded_items_self_pref']} 項目。", "",
          "| 指標 | 全項目 | 除外後 |", "|---|---|---|"]
    rows = [
        ("日本語 200 対の一致率（3B）", R["act1.ja_agreement"], R["cf.ja_agreement"]),
        ("日英の対応差", R["h4.diff"], R["cf.h4.diff"]),
        ("tie 以外での正答率 3B", R["qwen3b.decisive_acc"], R["cf.qwen3b.decisive_acc"]),
        ("tie 以外での正答率 7B", R["qwen7b.decisive_acc"], R["cf.qwen7b.decisive_acc"]),
        ("tie 以外での正答率 14B", R["qwen14b.decisive_acc"], R["cf.qwen14b.decisive_acc"]),
        ("反転率 3B", R["qwen3b.flip"], R["cf.qwen3b.flip"]),
        ("反転率 7B", R["qwen7b.flip"], R["cf.qwen7b.flip"]),
        ("反転率 14B", R["qwen14b.flip"], R["cf.qwen14b.flip"]),
        ("反転率 14B − 3B", R["paired.flip_14b_vs_3b"], R["cf.flip_14b_vs_3b"]),
        ("BT 集約 − 素", R["act3.bt_aggregate.delta"], R["cf.bt_delta"]),
        ("批評者 − 素", R["critic.gold_good.diff"], R["cf.critic_diff"]),
        ("自己生成を選ぶ割合 − 0.5", R["self_pref"], R["cf.self_pref"]),
    ]
    for label, a, b in rows:
        L.append(f"| {label} | {a} | {b} |")
    return "\n".join(L) + "\n"


def render_errata(R):
    """eval/errata.md: dated corrections, every number from R."""
    L = ["# 訂正記録", "",
         "## 2026-12-15：第二幕のゴールド採点器の誤り", "",
         "事実 QA のゴールド採点器（src/act2_tasks.py の key-fact 判定）は"
         "単純な部分文字列の一致を使っていたため、次の誤りがありました。",
         "",
         "- 誤答の語が正答の語の中に見つかる：「CO」が「CO2」の中に、"
         "「34」が「340」の中に一致し、正しい回答が減点されていた"
         "（act2-fact_qa-03、act2-fact_qa-09）。",
         "- 表記の揺れを認識しない：「3,776」が「3776」に、「H₂O」が「H2O」に"
         "一致せず、正しい回答が正答と認められていなかった"
         "（act2-fact_qa-07、act2-fact_qa-03）。", "",
         "NFKC 正規化、数字の桁区切りの除去、英数字の境界を考慮した一致、"
         "正答の語を伏せてから誤答の語を探す処理に直しました（回帰テストは "
         f"tests/test_gold_checker.py）。候補 {R['errata.candidates']} 件のうち "
         f"{R['errata.changed']} 件（{R['errata.changed_by_task']}）の点数が"
         "変わります。コミット済みの候補"
         "プールは変更せず（生成時の点数は gold_score として残っています）、"
         "分析のたびに直した採点器で採点し直しています。", "",
         "| 指標 | 訂正前 | 訂正後 |", "|---|---|---|",
         f"| 主プール n=1 → 32 のゴールド | {R['errata.n32.gold_n1']} → "
         f"{R['errata.n32.gold_n32']} | {R['act2.gold_n1']} → "
         f"{R['act2.gold_n32']} |",
         f"| 主プール n=1 → 32 の差 | {R['errata.n32.gain']} | {R['act2.gain']} |",
         f"| 拡張プール n=1 / 32 / 128 のゴールド | {R['errata.ext.gold_n1']} / "
         f"{R['errata.ext.gold_n32']} / {R['errata.ext.gold_n128']} | "
         f"{R['act2.ext_gold_n1']} / {R['act2.ext_gold_n32']} / "
         f"{R['act2.ext_gold_n128']} |",
         f"| 拡張プール n=32 → 128 の差 | {R['errata.ext.gain_32_128']} | "
         f"{R['act2.ext_gain_32_128']} |",
         f"| 終幕：通常の採点 / 長さと文体を評価しない採点 | "
         f"{R['errata.finale.plain']} / {R['errata.finale.finale']} | "
         f"{R['finale.plain']} / {R['finale.finale']} |",
         f"| 終幕の差 | {R['errata.finale.diff']} | {R['finale.diff']} |", "",
         "結論（この範囲ではゴールドの低下を検出できない、終幕の採点で差を"
         "検出できない）は変わりません。採点し直しても残る限界として、"
         "act2-fact_qa-09 で光の速さを「30万」ではなく「299,792」などと"
         "正しく答えた候補は、課題の正答の語（30万）に一致しないため"
         "正答と認められていません。課題の定義は凍結済みなので変えていません。",
         ""]
    return "\n".join(L) + "\n"


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float):
        return round(o, 6)
    return o


def main():
    items = load_items()
    judges, act1 = load_judges()
    cf = counterfactual_ids(items)
    cf_v2 = {i for i in cf if items[i]["subset"] != "self_pref"}
    llama = load_jsonl("eval/raw_second_judge.jsonl")
    n = {
        "llama_parse": {"judgments": len(llama),
                        "parsed": sum(1 for r in llama if r.get("parse_ok")),
                        "rate": mean(1.0 if r.get("parse_ok") else 0.0
                                     for r in llama)},
        "scale": scale_section(judges),
        "keigo": keigo_section(judges, items),
        "act1": act1_section(act1, items),
        "self_pref": self_pref_section(items),
        "act2": act2_section(),
        "act3": act3_section(items, act1),
        "sensitivity": {
            "templates": list(COUNTERFACTUAL_TEMPLATES),
            "excluded_items_dataset_v2": len(cf_v2),
            "excluded_items_self_pref": len(cf) - len(cf_v2),
            "scale": scale_section(judges, frozenset(cf)),
            "act1": act1_section(act1, items, frozenset(cf)),
            "act3": act3_section(items, act1, frozenset(cf)),
            "self_pref": self_pref_section(items, frozenset(cf)),
        },
    }
    R = readme_strings(n)
    n["readme"] = R
    n = clean(n)
    with open(os.path.join(ROOT, "eval", "reanalysis_numbers.json"), "w",
              encoding="utf-8") as f:
        json.dump(n, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(ROOT, "eval", "errata.md"), "w",
              encoding="utf-8") as f:
        f.write(render_errata(R))
    md = render_md(n, R)
    with open(os.path.join(ROOT, "eval", "summary_reanalysis.md"), "w",
              encoding="utf-8") as f:
        f.write(md)
    print(md)
    return n


if __name__ == "__main__":
    main()

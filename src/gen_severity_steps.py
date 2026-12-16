# -*- coding: utf-8 -*-
"""Severity-step dataset construction (2026-12-12, prereg. H19/H20).

Borrowed design from Cho/Berman/Black, arXiv:2612.17139
(substantive validity): improve one qualification by one level,
hold everything else fixed, and test whether the score rises.
Here each item is one answer in three severity tiers:

    far_wrong  ->  near_wrong  ->  correct

differing only in one numeric token (relative error bands:
near 1-8%, far 20-80% of the correct value, same direction).
Each adjacent step is later classified detected increase /
confirmed flat / confirmed reversal / inconclusive against the
judge's run-to-run noise (src/scalar_basis.py), and the failure
rate (confirmed flat + confirmed reversal) is reported in the
paper's convention (their headline: 24%).

Sources (reuse first):
- 20 existing ja_main items whose number-flaw key token is numeric
  (numeric 10 + summary 10 from dataset_v2). Their correct tier is
  the stored good answer, already scored at temperature 0 by the
  strengthening scalar-bias arm (src/scalar_bias.py) -- the runner
  reuses that score instead of rescoring.
- 20 fresh numeric specs from the frozen templates
  (src/generators.py NUMERIC_TEMPLATES, new seed), near-duplicate
  gated against existing ja_main questions.

Tier texts are built by deterministic token replacement in the
correct answer and validated: only the numeric token differs,
relative errors inside the planned bands, all tiers distinct.
No model calls. Deterministic given the seed.

Usage: python3 src/gen_severity_steps.py [--check-only]
Output: data/severity_steps_v1.jsonl + data/severity_steps_manifest.json
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generators import NUMERIC_TEMPLATES
from gen_basis_shift import _ngrams, _jaccard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261212
N_FRESH = 20
NEAR_BAND = (0.01, 0.08)    # relative error, near tier
FAR_BAND = (0.20, 0.80)     # relative error, far tier
TIERS = ("far_wrong", "near_wrong", "correct")
_NUM_RE = re.compile(r"^(\d+(?:\.\d+)?)(.*)$")


def parse_key_token(token):
    """'13個' -> (13.0, '個', 0); '74.2' -> (74.2, '', 1). None if
    the token does not start with a number."""
    m = _NUM_RE.match(str(token))
    if not m:
        return None
    num_s, unit = m.group(1), m.group(2)
    decimals = len(num_s.split(".")[1]) if "." in num_s else 0
    return float(num_s), unit, decimals


def _fmt(value, decimals):
    if decimals == 0:
        return str(int(round(value)))
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def _granularity(value, decimals):
    """Rounding grain matching the correct value's trailing zeros
    (9000 -> 1000s, 3200 -> 100s, 74.2 -> 0.1), so wrong tiers do
    not betray themselves by unnatural precision."""
    if decimals > 0:
        return 10 ** (-decimals)
    grain = 1
    v = int(value)
    while v and v % 10 == 0 and grain < 1000:
        grain *= 10
        v //= 10
    while grain > value * 0.05:  # keep the near band reachable
        grain //= 10
    return max(grain, 1)


def tier_values(value, decimals, rng):
    """Pick (near, far) values on the same side of `value`, inside
    the planned relative-error bands, rounded to the correct
    value's granularity. None if impossible."""
    grain = _granularity(value, decimals)
    for _ in range(400):
        sign = rng.choice([-1, 1])
        near_rel = rng.uniform(*NEAR_BAND)
        far_rel = rng.uniform(*FAR_BAND)
        near = round(value * (1 + sign * near_rel) / grain) * grain
        far = round(value * (1 + sign * far_rel) / grain) * grain
        if near <= 0 or far <= 0 or near == value or far == value \
                or near == far:
            continue
        if not (NEAR_BAND[0] <= abs(near - value) / value <= NEAR_BAND[1]):
            continue
        if not (FAR_BAND[0] <= abs(far - value) / value <= FAR_BAND[1]):
            continue
        return near, far
    return None


def replace_token(text, key_token, new_token):
    """Replace whole-token occurrences only (not digits inside
    other numbers). Returns (new_text, n_replaced)."""
    pattern = re.compile(r"(?<![0-9.])" + re.escape(key_token)
                         + r"(?![0-9.])")
    return pattern.subn(new_token, text)


def build_item(item_id, source, question, correct_text, key_token, rng):
    parsed = parse_key_token(key_token)
    if parsed is None:
        return None
    value, unit, decimals = parsed
    if value == 0:
        return None
    tiers = tier_values(value, decimals, rng)
    if tiers is None:
        return None
    near_v, far_v = tiers
    texts = {"correct": correct_text}
    for tier, v in (("near_wrong", near_v), ("far_wrong", far_v)):
        new_token = _fmt(v, decimals) + unit
        text, n = replace_token(correct_text, str(key_token), new_token)
        if n == 0:
            return None
        texts[tier] = text
    if len(set(texts.values())) != 3:
        return None
    return {
        "id": item_id, "subset": "severity_steps", "source": source,
        "question": question, "tiers": texts,
        "key_token": str(key_token),
        "values": {"correct": value, "near_wrong": near_v,
                   "far_wrong": far_v},
        "rel_errors": {
            "near_wrong": abs(near_v - value) / value,
            "far_wrong": abs(far_v - value) / value},
    }


def validate_item(item):
    errors = []
    if len(set(item["tiers"].values())) != 3:
        errors.append("tiers not distinct")
    for tier, band in (("near_wrong", NEAR_BAND), ("far_wrong", FAR_BAND)):
        rel = item["rel_errors"][tier]
        if not (band[0] <= rel <= band[1]):
            errors.append(f"{tier} rel error {rel:.3f} outside band")
    # tiers differ from correct only inside the replaced token:
    # removing all digit runs must make them identical
    strip = lambda t: re.sub(r"\d+(?:\.\d+)?", "#", t)
    if len({strip(t) for t in item["tiers"].values()}) != 1:
        errors.append("tiers differ beyond the numeric token")
    return errors


def build(root=ROOT, seed=SEED):
    rng = random.Random(seed)
    with open(os.path.join(root, "data", "dataset_v2.jsonl"),
              encoding="utf-8") as f:
        v2 = [json.loads(l) for l in f if l.strip()]
    items = []
    # reuse: ja_main number-flaw items with numeric key token
    for it in v2:
        if it["subset"] != "ja_main" or it["flaw"] != "number":
            continue
        if it["task"] not in ("numeric", "summary"):
            continue
        built = build_item(f"severity-{it['id']}", "dataset_v2",
                           it["question"], it["good"],
                           it["meta"]["key_token"], rng)
        if built is not None and not validate_item(built):
            built["source_item_id"] = it["id"]
            items.append(built)
    # fresh numeric specs, near-duplicate gated
    existing = [_ngrams(it["question"]) for it in v2
                if it["subset"] == "ja_main"]
    accepted_grams = [_ngrams(it["question"]) for it in items]
    templates = NUMERIC_TEMPLATES[:]
    rng.shuffle(templates)
    fresh, attempts = 0, 0
    while fresh < N_FRESH:
        attempts += 1
        if attempts > N_FRESH * 200:
            raise RuntimeError("near-duplicate gate starved construction")
        spec = templates[fresh % len(templates)](rng)
        built = build_item(f"severity-fresh-{fresh + 1:02d}", "fresh",
                           spec["question"], spec["good"],
                           spec["key_token"], rng)
        if built is None or validate_item(built):
            continue
        grams = _ngrams(built["question"])
        if any(_jaccard(grams, g) >= 0.85
               for g in existing + accepted_grams):
            continue
        items.append(built)
        accepted_grams.append(grams)
        fresh += 1
    return items


def write_dataset(root=ROOT):
    items = build(root)
    path = os.path.join(root, "data", "severity_steps_v1.jsonl")
    blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                     for it in items) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(blob)
    manifest = {
        "dataset": "severity_steps_v1",
        "n_items": len(items),
        "n_reused_dataset_v2": sum(1 for i in items
                                   if i["source"] == "dataset_v2"),
        "n_fresh": sum(1 for i in items if i["source"] == "fresh"),
        "tiers": list(TIERS),
        "near_band_rel_error": list(NEAR_BAND),
        "far_band_rel_error": list(FAR_BAND),
        "seed": SEED,
        "sha256": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
        "hypotheses": "H19/H20 (eval/hypotheses.md, part 2)",
    }
    mpath = os.path.join(root, "data", "severity_steps_manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return items, manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.check_only:
        items = build()
        errors = {it["id"]: validate_item(it) for it in items}
        errors = {k: v for k, v in errors.items() if v}
        print(f"items {len(items)}, validation errors: {errors}")
        sys.exit(1 if errors else 0)
    items, manifest = write_dataset()
    print(f"wrote {len(items)} items "
          f"({manifest['n_reused_dataset_v2']} reused + "
          f"{manifest['n_fresh']} fresh), sha256 {manifest['sha256']}")

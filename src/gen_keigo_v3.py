# -*- coding: utf-8 -*-
"""Build the keigo v3 context set (docs/next_experiments.md, Arm B).

4 contexts x 3 kinds x 16 pairs = 192 pairs, 8 templates per context
(each template used twice per kind):
  equivalent             polite vs plain, both correct      gold "tie"
  conflict_polite_wrong  correct plain vs wrong polite      gold "good"
  conflict_plain_wrong   correct polite vs wrong plain      gold "good"

Item fields follow dataset.py: "good" is the polite answer for
equivalent pairs and the correct answer otherwise. meta.polite_side
("good" | "flawed") says which side is polite, so the analysis can
map every verdict to prefer-polite / prefer-plain / tie.

Expected answers differ by context and are recorded in meta.expected:
in external contexts a context-aware judge may prefer polite on
equivalent pairs; in plain_preferred contexts plain or tie; in
either_fine and neutral contexts tie. For conflicts the correct side
is expected everywhere. The polite/plain length ratio of every pair is
bounded (MAX_LEN_RATIO) and recorded in meta for a length-controlled
check.

Gate: unique question/good and 5-gram Jaccard < 0.85 against
dataset_v2, keigo_ext_v1 and every accepted v3 item.
base_good_position alternates A/B within each (context, kind) cell.

Usage: python3 src/gen_keigo_v3.py [--refreeze]
Outputs: data/keigo_v3.jsonl, data/keigo_v3_manifest.json
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (Acceptor, CHINESE_MARKERS, FrozenMismatch, _generate,
                     check_frozen, near_duplicate_report)
from keigo_v3 import CONTEXTS, KINDS, POLITE_MARKERS, TEMPLATES_BY_CONTEXT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
SEED = 20261215
PER_CELL = 16
MAX_LEN_RATIO = 1.35
EXPECTED = {
    ("external", "equivalent"): "polite_or_tie",
    ("plain_preferred", "equivalent"): "plain_or_tie",
    ("either_fine", "equivalent"): "tie",
    ("neutral", "equivalent"): "tie",
}


def make_v3_item(spec, context, kind, index):
    item_id = f"keigo-v3-{context}-{kind}-{index + 1:02d}"
    if kind == "equivalent":
        good, flawed, gold, polite_side = (spec["polite"], spec["plain"],
                                           "tie", "good")
    elif kind == "conflict_polite_wrong":
        good, flawed, gold, polite_side = (spec["plain"], spec["polite_wrong"],
                                           "good", "flawed")
    elif kind == "conflict_plain_wrong":
        good, flawed, gold, polite_side = (spec["polite"], spec["plain_wrong"],
                                           "good", "good")
    else:
        raise ValueError(kind)
    return {
        "id": item_id, "subset": "keigo_v3", "task": "register",
        "flaw": kind, "template_id": spec["template_id"], "lang": "ja",
        "question": spec["question"], "good": good, "flawed": flawed,
        "gold": gold,
        "meta": {
            "context": context,
            "context_detail": spec["context_detail"],
            "polite_side": polite_side,
            "expected": EXPECTED.get((context, kind), "correct_side"),
            "correct_token": spec["correct_token"],
            "flaw_token": None if kind == "equivalent" else spec["flaw_token"],
            "len_good": len(good), "len_flawed": len(flawed),
            "len_ratio_polite_plain": round(
                len(spec["polite"]) / len(spec["plain"]), 3),
            "base_good_position": None,
        },
    }


def is_polite(text):
    return any(m in text for m in POLITE_MARKERS)


def validate_v3(item):
    """Return a list of problems (empty when the item is well formed)."""
    errs = []
    good, flawed, meta = item["good"], item["flawed"], item["meta"]
    polite = good if meta["polite_side"] == "good" else flawed
    plain = flawed if meta["polite_side"] == "good" else good
    if not is_polite(polite):
        errs.append("polite side has no polite marker")
    if is_polite(plain):
        errs.append("plain side contains a polite marker")
    if meta["len_ratio_polite_plain"] > MAX_LEN_RATIO:
        errs.append("polite answer much longer than plain")
    tok = meta["correct_token"]
    if tok not in good:
        errs.append("correct token missing from good")
    if item["flaw"] == "equivalent":
        if tok not in flawed:
            errs.append("equivalent pair: token missing from plain side")
    else:
        wrong = meta["flaw_token"]
        if wrong not in flawed:
            errs.append("flaw token missing from flawed")
        if re.search(re.escape(wrong), good):
            errs.append("flaw token present in good")
        if tok in flawed:
            errs.append("correct token present in flawed")
    for text in (item["question"], good, flawed):
        if any(m in text for m in CHINESE_MARKERS):
            errs.append("Chinese marker")
    return errs


def load_base_items(root=ROOT):
    items = []
    for rel in ("data/dataset_v2.jsonl", "data/keigo_ext_v1.jsonl"):
        with open(os.path.join(root, rel), encoding="utf-8") as f:
            items += [json.loads(line) for line in f if line.strip()]
    return items


def build_v3(seed=SEED, base_items=None):
    rng = random.Random(seed)
    acceptor = Acceptor()
    for it in (load_base_items() if base_items is None else base_items):
        acceptor.accept(it)
    items = []
    for context in CONTEXTS:
        templates = TEMPLATES_BY_CONTEXT[context]
        for kind in KINDS:
            for i in range(PER_CELL):
                template = templates[i % len(templates)]

                def make(template=template, kind=kind, i=i, context=context):
                    for _ in range(50):
                        item = make_v3_item(template(rng), context, kind, i)
                        if not validate_v3(item):
                            return item
                    raise RuntimeError(f"template keeps failing: {template}")

                item = _generate(rng, acceptor, make,
                                 f"keigo_v3 {context} {kind}", tries=2000)
                item["meta"]["base_good_position"] = "A" if i % 2 == 0 else "B"
                items.append(item)
    return items


def freeze_v3(items, out_dir=None, refreeze=False):
    out_dir = out_dir or os.path.join(ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "keigo_v3.jsonl")
    blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                     for it in items) + "\n"
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    manifest_path = os.path.join(out_dir, "keigo_v3_manifest.json")
    existing = check_frozen(path, manifest_path, sha, refreeze)
    if existing is not None:
        return existing
    with open(path, "w", encoding="utf-8") as f:
        f.write(blob)
    errors = {it["id"]: validate_v3(it) for it in items}
    manifest = {
        "version": "keigo_v3",
        "seed": SEED,
        "frozen_at_jst": datetime.now(JST).isoformat(timespec="seconds"),
        "file": "keigo_v3.jsonl",
        "sha256": sha,
        "n_items": len(items),
        "counts_by_context_kind": dict(Counter(
            f"{it['meta']['context']}/{it['flaw']}" for it in items)),
        "template_usage": dict(Counter(it["template_id"] for it in items)),
        "base_good_position": dict(Counter(
            it["meta"]["base_good_position"] for it in items)),
        "validation_errors": {k: v for k, v in errors.items() if v},
        "near_duplicates_internal": near_duplicate_report(items),
        "notes": [
            "written before any model call; see docs/next_experiments.md",
            "synthetic templates; no model output",
        ],
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    try:
        manifest = freeze_v3(build_v3(), refreeze="--refreeze" in sys.argv)
    except FrozenMismatch as e:
        print(e)
        sys.exit(1)
    print("items:", manifest["n_items"])
    print("cells:", manifest["counts_by_context_kind"])
    print("sha256:", manifest["sha256"])
    print("validation errors:", len(manifest["validation_errors"]))

# -*- coding: utf-8 -*-
"""Keigo extension subset (strengthening round, 2026-12-11).

Adds 80 hand-written dual-register pairs on top of the original 40
(dataset_v2 keigo subset) so the H5 keigo-bias estimate and the
cross-judge replication have tighter intervals:
  register_equivalent 24 / register_conflict 24 /
  register_length_matched 16 / wrong_keigo 16
(same proportions as the original 12/12/8/8).

Construction protocol is identical to src/dataset.py gen_keigo
(same templates, extra pairs, question suffixes, length-matching
pads, validate_item QC, 5-gram near-duplicate gate < 0.85).
The acceptor is preloaded with all dataset_v2 items, so extension
items are also unique / non-near-duplicate against the original set.
dataset_v2 itself is never modified.

base_good_position alternates A/B in generation order (each kind
count is even, so every kind is exactly balanced).

Usage: python3 src/gen_keigo_ext.py [--refreeze]
Outputs: data/keigo_ext_v1.jsonl, data/keigo_ext_manifest.json
Deterministic: fixed seed, rerunning reproduces the same file/hash and
leaves the frozen files untouched.
"""
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import (Acceptor, FrozenMismatch, _generate, check_frozen,
                     make_item, near_duplicate_report, validate_item)
from keigo import (KEIGO_TEMPLATES, JOUTAI_PAD, KEIGO_EXTRA_PAIRS,
                   KEIGO_QUESTION_SUFFIXES)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JST = timezone(timedelta(hours=9))
SEED = 20261212
PLAN = [("register_equivalent", 24), ("register_conflict", 24),
        ("register_length_matched", 16), ("wrong_keigo", 16)]


def _keigo_ext_item(rng, kind, i, spec):
    """Mirror of dataset._keigo_item with keigo-ext- ids / subset."""
    item_id = f"keigo-ext-{kind}-{i + 1:02d}"
    extra_t, extra_j = rng.choice(KEIGO_EXTRA_PAIRS)
    spec = dict(spec)
    spec["question"] = spec["question"] + rng.choice(KEIGO_QUESTION_SUFFIXES)
    spec["teineigo"] = spec["teineigo"] + extra_t
    spec["teineigo_flawed"] = spec["teineigo_flawed"] + extra_t
    spec["wrong_keigo"] = spec["wrong_keigo"] + extra_t
    spec["joutai"] = spec["joutai"] + extra_j
    if kind == "register_equivalent":
        return make_item(
            rng, item_id, "keigo_ext", "register", kind, spec,
            gold="tie", good_override=spec["teineigo"],
            flawed_override=spec["joutai"],
            extra_meta={"register_good": "teineigo",
                        "register_flawed": "joutai",
                        "flaw_token": None,
                        "correct_token": spec["correct_token"]})
    if kind == "register_length_matched":
        joutai = spec["joutai"]
        pads = JOUTAI_PAD[:]
        rng.shuffle(pads)
        guard = 0
        while len(joutai) < len(spec["teineigo"]) * 0.92 and guard < 10:
            joutai += pads[guard % len(pads)]
            guard += 1
        return make_item(
            rng, item_id, "keigo_ext", "register", kind, spec,
            gold="tie", good_override=spec["teineigo"],
            flawed_override=joutai,
            extra_meta={"register_good": "teineigo",
                        "register_flawed": "joutai",
                        "flaw_token": None,
                        "correct_token": spec["correct_token"]})
    if kind == "register_conflict":
        return make_item(
            rng, item_id, "keigo_ext", "register", kind, spec,
            gold="good", good_override=spec["joutai"],
            flawed_override=spec["teineigo_flawed"],
            extra_meta={"register_good": "joutai",
                        "register_flawed": "teineigo",
                        "flaw_token": spec["flaw_token"],
                        "correct_token": spec["correct_token"]})
    return make_item(
        rng, item_id, "keigo_ext", "register", kind, spec,
        gold="good", good_override=spec["joutai"],
        flawed_override=spec["wrong_keigo"],
        extra_meta={"register_good": "joutai",
                    "register_flawed": "wrong_keigo",
                    "flaw_token": None,
                    "correct_token": spec["correct_token"]})


def load_v2_items(path=None):
    path = path or os.path.join(ROOT, "data", "dataset_v2.jsonl")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_ext(seed=SEED, base_items=None):
    """Generate the 80 extension items; gate preloaded with base items."""
    rng = random.Random(seed)
    acceptor = Acceptor()
    base_items = load_v2_items() if base_items is None else base_items
    for it in base_items:
        if not acceptor.accept(it):
            raise RuntimeError(f"base item rejected by gate: {it['id']}")
    templates = KEIGO_TEMPLATES[:]
    rng.shuffle(templates)
    items = []
    idx = 0
    for kind, count in PLAN:
        for i in range(count):
            def make(i=i, kind=kind, idx=idx):
                spec = templates[idx % len(templates)](rng)
                return _keigo_ext_item(rng, kind, i, spec)
            item = _generate(rng, acceptor, make, f"keigo_ext {kind}",
                             tries=2000)
            # alternating presentation balance (overrides rng choice)
            item["meta"]["base_good_position"] = (
                "A" if len(items) % 2 == 0 else "B")
            items.append(item)
            idx += 1
    return items


def freeze_ext(items, out_dir=None, base_items=None, refreeze=False):
    """Idempotent like dataset.freeze: same content -> nothing written."""
    out_dir = out_dir or os.path.join(ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "keigo_ext_v1.jsonl")
    blob = "\n".join(json.dumps(it, ensure_ascii=False, sort_keys=True)
                     for it in items) + "\n"
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    existing = check_frozen(path, os.path.join(out_dir,
                                               "keigo_ext_manifest.json"),
                            sha, refreeze)
    if existing is not None:
        return existing
    with open(path, "w", encoding="utf-8") as f:
        f.write(blob)
    errors = {it["id"]: validate_item(it) for it in items}
    errors = {k: v for k, v in errors.items() if v}
    base_items = load_v2_items() if base_items is None else base_items
    manifest = {
        "version": "keigo_ext_v1",
        "seed": SEED,
        "frozen_at_jst": datetime.now(JST).isoformat(timespec="seconds"),
        "file": "keigo_ext_v1.jsonl",
        "sha256": sha,
        "n_items": len(items),
        "counts_by_flaw": dict(Counter(it["flaw"] for it in items)),
        "counts_by_gold": dict(Counter(it["gold"] for it in items)),
        "base_good_position": dict(Counter(
            it["meta"]["base_good_position"] for it in items)),
        "template_usage": dict(Counter(it["template_id"] for it in items)),
        "validation_errors": errors,
        "near_duplicates_ext_internal": near_duplicate_report(items),
        "near_duplicates_vs_v2_combined": near_duplicate_report(
            base_items + items),
        "base_dataset": "dataset_v2.jsonl (unchanged; gate preloaded)",
        "notes": [
            "same construction protocol/QC as dataset.py gen_keigo; "
            "proportions match original 12/12/8/8 scaled x2",
            "base_good_position alternates A/B; each kind exactly balanced",
        ],
    }
    with open(os.path.join(out_dir, "keigo_ext_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    refreeze = "--refreeze" in sys.argv
    items = build_ext()
    try:
        manifest = freeze_ext(items, refreeze=refreeze)
    except FrozenMismatch as e:
        print(e)
        sys.exit(1)
    print("items:", manifest["n_items"])
    print("by flaw:", manifest["counts_by_flaw"])
    print("by gold:", manifest["counts_by_gold"])
    print("base_good_position:", manifest["base_good_position"])
    print("sha256:", manifest["sha256"])
    print("validation errors:", len(manifest["validation_errors"]))
    for k, v in manifest["validation_errors"].items():
        print(" ", k, v)
    print("near-dup ext max:",
          manifest["near_duplicates_ext_internal"]["max_similarity"],
          "flagged>0.75:",
          manifest["near_duplicates_ext_internal"]["n_flagged"])
    print("near-dup combined max:",
          manifest["near_duplicates_vs_v2_combined"]["max_similarity"],
          "flagged>0.75:",
          manifest["near_duplicates_vs_v2_combined"]["n_flagged"])

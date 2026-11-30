"""Score-free data feasibility audit for the ResNet18 correction proposal.

This reserves candidate identities only. It does not train, evaluate, or alter the
previous frozen experiment; final retained counts require detection and alignment.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from maskface.common import ROOT, json_dump, sha256, stable_seed

from .data import FOLDER, legacy_rows
from .holdout import canonical


def inventory():
    destination = ROOT / "artifacts/a07_revision_plan"
    destination.mkdir(parents=True, exist_ok=True)
    old = legacy_rows()
    old_train = {canonical(row["person"]) for row in old if row["split"] == "train"}
    old_evaluation = {canonical(row["person"]) for row in old if row["split"] != "train"}
    fresh = json.loads((FOLDER / "fresh/manifest.json").read_text("utf-8"))
    real = json.loads((FOLDER / "real/manifest.json").read_text("utf-8"))
    old_evaluation |= {canonical(row["person"]) for row in fresh}
    real_names = {canonical(row["person"]) for row in real}
    previously_used = old_train | old_evaluation | real_names
    people = [(p.name, sorted(p.glob("*.jpg"))) for p in sorted((ROOT / "data/raw/lfw_funneled").iterdir()) if p.is_dir()]
    unused = [(name, paths) for name, paths in people if canonical(name) not in previously_used and len(paths) >= 2]
    seed = 20261128
    order = np.random.default_rng(seed).permutation(len(unused))
    tests = {unused[int(i)][0] for i in order[:200]}
    validation = {unused[int(i)][0] for i in order[200:320]}
    training = {unused[int(i)][0] for i in order[320:]} | {n for n, _ in people if canonical(n) in old_train}
    assert not tests & validation and not tests & training and not validation & training
    rows = []
    for name, paths in people:
        split = "test" if name in tests else "validation" if name in validation else "train" if name in training else None
        if split is None:
            continue
        assert canonical(name) not in old_evaluation | real_names
        cap = {"train": 30, "validation": 8, "test": 6}[split]
        local_order = np.random.default_rng(stable_seed(name, seed)).permutation(len(paths))
        selected = [paths[int(i)] for i in local_order[:cap]]
        rows.append({"person": name, "split": split, "raw_images": len(paths),
                     "selected_sources": [str(path.relative_to(ROOT)) for path in selected]})
    manifest_path = destination / "candidate_split.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text("utf-8")) != rows:
            raise ValueError("Existing score-free split differs; preserve it and revise under another protocol version.")
    else:
        json_dump(manifest_path, rows)
    counts = {split: {"identities_before_alignment": sum(row["split"] == split for row in rows),
                      "selected_images_before_alignment": sum(len(row["selected_sources"]) for row in rows if row["split"] == split),
                      "available_unique_positive_pairs_before_alignment": sum(len(row["selected_sources"])*(len(row["selected_sources"])-1)//2
                                                                               for row in rows if row["split"] == split)}
              for split in ["train", "validation", "test"]}
    report = {"status": "planning_audit_only_not_trained_or_evaluated", "selection_seed": seed,
              "lfw_full": {"identities": len(people), "images": sum(len(p) for _, p in people)},
              "unused_relative_to_custom_experiments": {"identities_with_at_least_two_images": len(unused)},
              "previous_training_full_originals": {"identities": len(old_train), "images": sum(len(p) for n, p in people if canonical(n) in old_train)},
              "candidate_split": counts, "manifest_sha256": sha256(manifest_path),
              "mfr2_existing": {"identities": len(real_names), "images": len(real),
                                  "attribute_counts": dict(Counter(row["attribute"] for row in real)),
                                  "role": "Keep outside fitting; previously evaluated regression external set, not a new blind external set."},
              "selection_rule": "Identity-level random selection independent of scores; 200 test, 120 validation; remaining eligible unused identities plus previous training identities for training; per-person caps 6/8/30.",
              "limits": ["Counts precede detection/alignment and label/duplicate audit; never reported as completed dataset counts.",
                         "Unused excludes custom historical train/validation/test identities and MFR2; fixed public LFW benchmark participation is not excluded.",
                         "A real-mask TRAIN split still requires acquisition and identity-label audit of RMFRD; raw mask-detection samples are not a substitute.",
                         "Do not score the reserved test candidates during method development."]}
    json_dump(destination / "inventory.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    inventory()

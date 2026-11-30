"""Data/training inventory, without computing held-out model scores."""
from __future__ import annotations

import importlib.metadata
import json
import platform
from collections import Counter

import numpy as np

from maskface.common import ROOT, json_dump, sha256, stable_seed

from .data import FOLDER, OUTPUT, legacy_rows, settings
from .holdout import canonical


def run():
    cfg = settings()
    legacy = legacy_rows()
    fresh = json.loads((FOLDER / "fresh/manifest.json").read_text("utf-8"))
    real = json.loads((FOLDER / "real/manifest.json").read_text("utf-8"))
    groups = {split: [r for r in legacy if r["split"] == split] for split in ["train", "val", "test"]}
    groups.update(fresh=fresh, real=real)
    people = {k: {canonical(r["person"]) for r in v} for k, v in groups.items()}
    overlaps = {f"{a}/{b}": sorted(people[a] & people[b]) for i, a in enumerate(groups) for b in list(groups)[i+1:]}
    if any(overlaps.values()):
        raise ValueError(f"Identity overlap needs review: {overlaps}")
    real_counts = {p: Counter(r["attribute"] for r in real if r["person"] == p) for p in {r["person"] for r in real}}
    eligible = {p: counts for p, counts in real_counts.items() if counts[0] and counts[1]}
    real_positive = sum(c[0] * c[1] for c in eligible.values())
    real_negative = sum(c[0] for c in eligible.values()) * sum(c[1] for c in eligible.values()) - real_positive
    sampling = []
    for seed in cfg["seeds"] + cfg["primary_extra_seeds"]:
        rates = Counter()
        for epoch in range(cfg["epochs"]):
            for row in groups["train"]:
                rng = np.random.default_rng(stable_seed(f"joint:{row['original_id']}:{epoch}", seed))
                rate = 0 if rng.random() < cfg["clean_probability"] else int(rng.integers(1, 9))
                rates[rate] += 1
        sampling.append({"seed": seed, "samples": sum(rates.values()), "counts_by_rate_index": dict(rates),
                         "synthetic_fraction": 1 - rates[0] / sum(rates.values())})
    versions = {}
    for package in ["torch", "torchvision", "facenet-pytorch", "numpy", "pandas", "scipy", "scikit-learn",
                    "Pillow", "matplotlib", "gradio", "python-docx", "python-pptx", "PyMuPDF"]:
        versions[package] = importlib.metadata.version(package)
    result = {"datasets": {name: {"original_images": len(rows), "identities": len(people[name])} for name, rows in groups.items()},
              "pairwise_identity_overlaps": overlaps, "legacy_manifest_sha256": sha256(ROOT / "data/local_cbam/prepared/manifest.jsonl"),
              "fresh_manifest_sha256": sha256(FOLDER / "fresh/manifest.json"), "real_manifest_sha256": sha256(FOLDER / "real/manifest.json"),
              "constructed_synthetic_fraction_train": 8 / 9,
              "constructed_synthetic_fraction_new_train_val_test_and_real":
                  (len(groups["train"]) + len(groups["val"]) + len(fresh)) * 8 /
                  ((len(groups["train"]) + len(groups["val"]) + len(fresh)) * 9 + len(real)),
              "actual_training_sampling": sampling, "real_attribute_counts": dict(Counter(r["attribute"] for r in real)),
              "real_verification_protocol": {"eligible_identities_with_both_classes": len(eligible),
                  "eligible_images": sum(sum(c.values()) for c in eligible.values()), "positive_pairs": real_positive,
                  "negative_pairs": min(10000, real_negative),
                  "attribute_evaluation_uses_all_retained_images": len(real)},
              "pretrained_identity_overlap": "Not audited; no claim of identities unseen by pretraining.",
              "coverage_definition": "Number of template alpha>=128 pixels / aligned 112x112 crop area; nominal 10% steps, renderer tolerance <=2.5 percentage points.",
              "reconstruction_mask_definition": "Input/target absolute difference greater than 1/255 in any RGB channel; used as TRAIN loss/evaluation region, never inference input.",
              "environment": {"python": platform.python_version(), "os": platform.platform(), "processor": platform.processor(),
                              "packages": versions, "device": "CPU", "threads": 4}}
    json_dump(OUTPUT / "data_and_environment_audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()

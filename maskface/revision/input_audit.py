"""Count materialized training versions, independently of repeated sampling."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

from maskface.common import json_dump, sha256

from .mixed import FOLDER, MixedTrainingDataset


def audit_filename(epochs, limit=None):
    return f"construction_audit_{epochs:03d}" + (f"_n{limit}" if limit is not None else "") + ".json"


def audit(seed=42, epochs=12, limit=None):
    dataset = MixedTrainingDataset(seed)
    synthetic, observed_originals, materialized_inputs = set(), set(), set()
    rates, domains = Counter(), Counter()
    errors, evidence, missing = [], [], []
    for epoch in range(1, epochs + 1):
        path = dataset.cache / f"epoch_{epoch:03d}.npy"
        meta_path = path.with_suffix(".json")
        if not path.exists() or not meta_path.exists():
            missing.append(epoch)
            continue
        meta = json.loads(meta_path.read_text("utf-8"))
        digest = sha256(path)
        if meta["signature"] != dataset.signature or digest != meta["cache_sha256"]:
            raise ValueError(f"Input provenance mismatch: {path}")
        arrays = np.load(path, mmap_mode="r")
        if len(arrays) != len(meta["samples"]):
            raise ValueError("Image cache and sampling ledger disagree")
        selected = len(arrays) if limit is None else min(limit, len(arrays))
        for pixels, row in zip(arrays[:selected], meta["samples"][:selected]):
            # A repeated draw, byte-identical view, or horizontal mirror does
            # not add another independent constructed version to this count.
            key = min(hashlib.sha256(pixels[:3].tobytes()).hexdigest(),
                      hashlib.sha256(pixels[:3, :, ::-1].tobytes()).hexdigest())
            materialized_inputs.add(key)
            observed_originals.add(row["original_id"])
            domains[row["domain"]] += 1
            if row["domain"] == "synthetic":
                synthetic.add(key)
                rates[str(row["rate"])] += 1
                area = row["area"]
                errors.append(abs(area["target"] - area["measured_bbox_rate"]))
        evidence.append({"epoch": epoch, "cache": str(path.relative_to(FOLDER)),
                         "sha256": digest, "ledger_sha256": sha256(meta_path)})
    original_count = len({r["original_id"] for r in dataset.rows})
    # Conservative denominator includes EVERY selected original, even an
    # original never sampled, as well as distinct actual synthetic versions.
    constructed_fraction = len(synthetic) / (len(synthetic) + original_count)
    result = {"seed": seed, "requested_epochs": epochs, "missing_epochs": missing,
              "maximum_base_samples_per_epoch": limit,
              "complete": not missing, "input_signature": dataset.signature,
              "selected_original_images": original_count,
              "observed_original_images": len(observed_originals),
              "distinct_synthetic_versions_excluding_horizontal_mirrors": len(synthetic),
              "distinct_all_cached_inputs_excluding_horizontal_mirrors": len(materialized_inputs),
              "conservative_synthetic_construction_fraction": constructed_fraction,
              "construction_fraction_pass": constructed_fraction >= .6,
              "sampling_domain_counts": dict(domains), "synthetic_rate_counts": dict(sorted(rates.items())),
              "maximum_bbox_fraction_error": max(errors) if errors else None,
              "bbox_fraction_tolerance": .01, "area_pass": bool(errors) and max(errors) <= .01,
              "evidence": evidence,
              "interpretation": "Distinct generated views are not independent people; counts do not establish statistical sample independence."}
    destination = dataset.cache / audit_filename(epochs, limit)
    json_dump(destination, result)
    print(json.dumps({k: v for k, v in result.items() if k != "evidence"}, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    audit(args.seed, args.epochs, args.limit)

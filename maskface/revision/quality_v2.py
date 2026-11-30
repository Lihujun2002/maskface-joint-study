"""Versioned detector correction; preserve the first development data audit."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from maskface.common import ROOT, json_dump, sha256

from .data import FOLDER as LFW_FOLDER
from .real_data import FOLDER as REAL_FOLDER

DECISIONS = ROOT / "configs/rmfrd_geometry_decisions_v2.json"


def geometry_failure(row, minimum_side=32, minimum_eye_distance=8):
    x0, y0, x1, y1 = row["bbox_pixels"]
    if min(x1 - x0, y1 - y0) < minimum_side:
        return "detected face side below 32 pixels in original image, before detector upscaling"
    points = np.asarray(row["landmarks"])
    if np.linalg.norm(points[0] - points[1]) < minimum_eye_distance:
        return "detected inter-eye distance below 8 pixels in original image"
    return None


def apply():
    decisions = json.loads(DECISIONS.read_text("utf-8"))
    manual = {r["original_id"]: r["reason"] for r in decisions["manual_detection_exclusions"]}
    lfw = json.loads((LFW_FOLDER / "manifest.json").read_text("utf-8"))
    if any(geometry_failure(r) for r in lfw):
        raise ValueError("Uniform detector rule changes LFW; requires a separate LFW version")
    original = REAL_FOLDER / "manifest_audited.json"
    rows = json.loads(original.read_text("utf-8"))
    candidates, exclusions = [], []
    for row in rows:
        reason = geometry_failure(row) or manual.get(row["original_id"])
        if reason:
            exclusions.append({**row, "geometry_failure": reason})
        else:
            candidates.append(row)
    attributes = defaultdict(set)
    for row in candidates:
        attributes[row["person"]].add(row["attribute"])
    retained = []
    for row in candidates:
        if attributes[row["person"]] != {0, 1}:
            exclusions.append({**row, "geometry_failure": "identity lacks both attributes after detector correction"})
        else:
            retained.append(row)
    destination = REAL_FOLDER / "manifest_audited_v2.json"
    if destination.exists() and json.loads(destination.read_text("utf-8")) != retained:
        raise ValueError("Existing detector-corrected manifest differs; do not overwrite an established protocol")
    json_dump(destination, retained)
    json_dump(REAL_FOLDER / "geometry_exclusions_v2.json", exclusions)
    result = {"parent_manifest_sha256": sha256(original), "manifest_sha256": sha256(destination),
              "decisions_sha256": sha256(DECISIONS), "parent_count": len(rows), "retained": len(retained),
              "images": dict(Counter(r["split"] for r in retained)),
              "identities": {s: len({r["person"] for r in retained if r["split"] == s}) for s in ["train", "validation", "test"]},
              "attributes": {s: dict(Counter(r["attribute"] for r in retained if r["split"] == s)) for s in ["train", "validation", "test"]},
              "exclusions": dict(Counter(r["geometry_failure"] for r in exclusions)),
              "lfw_exclusions": 0, "original_files_preserved": True,
              "development_scores_already_seen": True, "test_model_scores_seen": False,
              "selection_uses_image_geometry_and_visual_detection_review_not_score_thresholds": True,
              "previous_mixed_B_s42_v1": "superseded development diagnostic; not a formal baseline for corrected data"}
    json_dump(REAL_FOLDER / "quality_audit_v2.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    apply()

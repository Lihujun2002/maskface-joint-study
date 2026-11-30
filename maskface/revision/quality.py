"""Apply documented input/label quality decisions before any real model scoring."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from maskface.common import ROOT, json_dump, sha256

from .data import FOLDER as LFW_FOLDER
from .geometry import align
from .real_data import FOLDER as REAL_FOLDER


def apply_quality():
    decision_path = ROOT / "configs/rmfrd_quality_decisions.json"
    decisions = json.loads(decision_path.read_text("utf-8"))
    excluded = {r["original_id"]: r["reason"] for r in decisions["exclusions"]}
    audits = {}
    for domain, folder in [("lfw", LFW_FOLDER), ("rmfrd", REAL_FOLDER)]:
        rows = json.loads((folder / "manifest.json").read_text("utf-8"))
        candidates, failures = [], []
        for row in rows:
            frame = align(Image.new("L", tuple(row["source_size"]), 255), row["matrix"])
            fraction = float((np.asarray(frame) >= 128).mean())
            reason = "less than half of aligned frame contains source pixels" if fraction < .5 else excluded.get(row["original_id"])
            if reason:
                failures.append({**row, "quality_failure": reason, "source_pixel_fraction": fraction})
            else:
                candidates.append({**row, "source_pixel_fraction": fraction})
        if domain == "lfw":
            if failures:
                raise ValueError("Uniform quality rule would change the existing LFW protocol; requires an explicit new version")
            audits[domain] = {"retained": len(candidates), "quality_exclusions": 0}
            continue
        attributes = defaultdict(set)
        for row in candidates:
            attributes[row["person"]].add(row["attribute"])
        retained = []
        for row in candidates:
            if attributes[row["person"]] != {0, 1}:
                failures.append({**row, "quality_failure": "identity no longer has both valid masked and unmasked photographs"})
            else:
                retained.append(row)
        json_dump(folder / "manifest_audited.json", retained)
        json_dump(folder / "quality_exclusions.json", failures)
        audits[domain] = {"previous_detection_retained": len(rows), "retained": len(retained), "quality_exclusions": len(failures),
                          "failure_reasons": dict(Counter(r["quality_failure"] for r in failures)),
                          "images": dict(Counter(r["split"] for r in retained)),
                          "identities": {s: len({r["person"] for r in retained if r["split"] == s}) for s in ["train", "validation", "test"]},
                          "attribute_counts": {s: dict(Counter(r["attribute"] for r in retained if r["split"] == s)) for s in ["train", "validation", "test"]},
                          "manifest_sha256": sha256(folder / "manifest_audited.json")}
    result = {"decision_sha256": sha256(decision_path), "audits": audits, "all_raw_inputs_preserved": True,
              "model_scores_used": False, "real_scores_computed_before_quality_freeze": False,
              "rules": decisions, "coverage_note": "Report acquisition, detection, alignment and label exclusions separately; retained-set TAR is conditional on preprocessing success."}
    json_dump(REAL_FOLDER / "quality_audit.json", result)
    print(json.dumps(audits, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    apply_quality()

"""Check rendered coverage and cached pixels without evaluating trained models."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from maskface.common import ROOT, json_dump, stable_seed
from maskface.research.images import STYLES, MaskRenderer

from .data import FOLDER, OUTPUT


def audit():
    protocol = json.loads((ROOT / "configs/joint_diagnostics.json").read_text("utf-8"))
    rows = json.loads((FOLDER / "fresh/manifest.json").read_text("utf-8"))
    pixels = np.load(FOLDER / "fresh/pixels.npy", mmap_mode="r")
    renderer = MaskRenderer(ROOT / "data/research/assets")
    records = []
    for i in protocol["sample_indices"]:
        row = rows[i]
        seed = stable_seed(f"fresh:{row['original_id']}", 2026)
        style = np.random.default_rng(seed).choice(STYLES, p=[.4, .4, .1, .1])
        with Image.open(FOLDER / "fresh" / row["image_path"]) as source:
            clean = source.convert("RGB")
        for rate in range(1, 9):
            image, measured = renderer.render(clean, style, rate / 10, seed)
            if not np.array_equal(np.asarray(image).transpose(2, 0, 1), pixels[i, rate]):
                raise ValueError(f"Cached synthetic pixels differ from documented renderer: {i}/{rate}")
            records.append({"sample_index": i, "style": str(style), "target_rate": rate / 10,
                            "measured_rate": measured, "absolute_error_pp": abs(measured - rate / 10) * 100})
    frame = pd.DataFrame(records)
    frame.to_csv(OUTPUT / "coverage_audit.csv", index=False, encoding="utf-8-sig")
    grouped = frame.groupby("target_rate").agg(measured_mean=("measured_rate", "mean"),
                                               measured_min=("measured_rate", "min"),
                                               measured_max=("measured_rate", "max"),
                                               maximum_error_pp=("absolute_error_pp", "max"))
    grouped.to_csv(OUTPUT / "coverage_summary.csv", encoding="utf-8-sig")
    json_dump(OUTPUT / "coverage_audit.json", {"images": len(protocol["sample_indices"]), "versions": len(frame),
              "all_cached_pixels_match": True, "maximum_error_pp": float(frame.absolute_error_pp.max()),
              "within_renderer_tolerance": bool(frame.absolute_error_pp.max() <= 2.5),
              "selection": "Same predetermined 100-image diagnostic sample; no model-score selection."})
    print(grouped.to_string(), flush=True)


if __name__ == "__main__":
    audit()

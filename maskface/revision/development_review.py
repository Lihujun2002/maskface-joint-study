"""Review validation-only development runs without opening test inputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from maskface.common import json_dump, sha256

from .data import OUTPUT


def summarize(name):
    folder = OUTPUT / "small_development" / name
    spec = json.loads((folder / "specification.json").read_text("utf-8"))
    history = json.loads((folder / "history.json").read_text("utf-8"))
    candidates = [r for r in history if "validation" in r]
    best = max(candidates, key=lambda r: (r["validation"]["mean_tar"], -r["validation"]["mean_eer"]))
    validation = best["validation"]
    complete_path = folder / "complete.json"
    complete = complete_path.exists()
    if complete:
        record = json.loads(complete_path.read_text("utf-8"))
        expected = [validation["mean_tar"], -validation["mean_eer"]]
        if record["best_key"] != expected or record["best_sha256"] != sha256(folder / "best.pt"):
            raise ValueError(f"Saved best model disagrees with validation records: {name}")
    epochs = [r for r in history if r["epoch"] > 0]
    seconds = [r["training_seconds_including_cache"] - r["input_cache_seconds"] for r in epochs]
    return {"name": name, "variant": spec["arguments"]["variant"], "seed": spec["arguments"]["seed"],
            "stage": spec["arguments"]["stage"], "complete": complete,
            "completed_epochs": history[-1]["epoch"], "best_epoch": best["epoch"],
            "mean_tar_pct": 100 * validation["mean_tar"], "mean_eer_pct": 100 * validation["mean_eer"],
            "high_tar_pct": 100 * validation["high_tar"], "high_eer_pct": 100 * validation["high_eer"],
            "synthetic_attribute_pct": 100 * validation["attribute_accuracy"] if "attribute_accuracy" in validation else None,
            "real_attribute_pct": 100 * validation["real_validation"]["attribute_accuracy"] if "attribute_accuracy" in validation["real_validation"] else None,
            "real_tar_pct": 100 * validation["real_validation"]["tar_at_far_001"],
            "real_eer_pct": 100 * validation["real_validation"]["eer"],
            "training_seconds_excluding_input_generation_mean": float(np.mean(seconds)) if seconds else None,
            "source_specification_sha256": sha256(folder / "specification.json"),
            "validation": validation}


def review(names, destination):
    runs = [summarize(name) for name in names]
    groups = {}
    for run in runs:
        if run["stage"] != "comparison":
            continue
        key = (run["seed"], run["variant"])
        if key in groups:
            raise ValueError("One fixed candidate per seed/variant is required; review alternatives separately")
        groups[key] = run
    comparisons = []
    for seed in sorted({r["seed"] for r in runs}):
        for improved, baseline, effect in [("A", "B", "attention"), ("AT", "A", "attribute_without_restoration"),
                                            ("ART", "AR", "attribute_with_restoration"), ("ART", "AT", "restoration"),
                                            ("ART", "B", "complete_method")]:
            left, right = groups.get((seed, improved)), groups.get((seed, baseline))
            if left is not None and right is not None:
                comparisons.append({"seed": seed, "comparison": f"{improved}-{baseline}", "effect": effect,
                                    "both_complete": left["complete"] and right["complete"],
                                    "mean_tar_gain_pp": left["mean_tar_pct"] - right["mean_tar_pct"],
                                    "mean_eer_change_pp": left["mean_eer_pct"] - right["mean_eer_pct"],
                                    "high_tar_gain_pp": left["high_tar_pct"] - right["high_tar_pct"],
                                    "high_eer_change_pp": left["high_eer_pct"] - right["high_eer_pct"]})
    result = {"status": "validation_only_not_final_confirmation", "runs": runs, "comparisons": comparisons,
              "interpretation": "Different selected epochs are allowed under one identical identity-first selection rule; developing on these identities is not an independent test."}
    destination = Path(destination)
    json_dump(destination.with_suffix(".json"), result)
    rows = [{k: v for k, v in r.items() if k != "validation"} for r in runs]
    with destination.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"runs": rows, "comparisons": comparisons}, ensure_ascii=False), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--output", default=str(OUTPUT / "small_development/review"))
    args = parser.parse_args()
    review(args.names, args.output)

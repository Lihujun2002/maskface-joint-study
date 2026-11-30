"""Reproduce the public frozen FaceNet LFW verification baseline.

Protocol/preprocessing reference: timesler/facenet-pytorch examples/lfw_evaluate.ipynb
(MIT): MTCNN 160 pixels, margin 14, center_weighted_size selection. Implementation
below is project code; use the existing upstream weights and official 6000 pairs.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image

from maskface.common import ROOT, json_dump, seed_everything, sha256
from maskface.metrics import calibrate_threshold
from maskface.vision import FaceEncoder


def run():
    seed_everything(42, threads=2)
    output = ROOT / "artifacts/joint_completion/standard_lfw"
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/research/assets/lfw_pairs.txt"
    lines = [x.split() for x in source.read_text().splitlines() if x.strip()]
    assert lines[0] == ["10", "300"] and len(lines) == 6001
    pairs, labels, files = [], [], set()
    for fields in lines[1:]:
        if len(fields) == 3:
            person, a, b = fields
            first, second, label = (person, int(a)), (person, int(b)), 1
        else:
            person_a, a, person_b, b = fields
            first, second, label = (person_a, int(a)), (person_b, int(b)), 0
        names = [f"{p}/{p}_{n:04d}.jpg" for p, n in [first, second]]
        pairs.append(names)
        labels.append(label)
        files.update(names)
    names = sorted(files)
    cache_path = output / "embeddings.npz"
    if not cache_path.exists():
        detector = MTCNN(image_size=160, margin=14, device="cpu", selection_method="center_weighted_size")
        encoder = FaceEncoder(ROOT / "models/20180402-114759-vggface2.pt").model
        embeddings = np.full((len(names), 512), np.nan, dtype=np.float32)
        failures = []
        started = time.perf_counter()
        for start in range(0, len(names), 16):
            images = [Image.open(ROOT / "data/raw/lfw_funneled" / name).convert("RGB") for name in names[start:start+16]]
            with torch.inference_mode():
                crops = detector(images)
                valid = [i for i, crop in enumerate(crops) if crop is not None]
                if valid:
                    values = encoder(torch.stack([crops[i] for i in valid])).numpy()
                    embeddings[np.asarray(valid) + start] = values
            failures.extend(names[start+i] for i, crop in enumerate(crops) if crop is None)
            if start % 320 == 0:
                print(f"Standard LFW {start}/{len(names)}", flush=True)
        np.savez_compressed(cache_path, names=np.asarray(names), embeddings=embeddings)
        json_dump(output / "detection.json", {"attempted_images": len(names), "failures": failures,
                  "seconds": time.perf_counter() - started, "policy": "No image/identity label used to override failed detection."})
    cache = np.load(cache_path)
    lookup = {name: i for i, name in enumerate(cache["names"])}
    indices = np.asarray([[lookup[a], lookup[b]] for a, b in pairs])
    features = cache["embeddings"]
    scores = np.sum(features[indices[:, 0]] * features[indices[:, 1]], axis=1)
    labels = np.asarray(labels)
    valid = np.isfinite(scores)
    folds, predictions = [], np.zeros(6000, dtype=bool)
    for fold in range(10):
        heldout = np.arange(6000) // 600 == fold
        fitting = ~heldout & valid
        threshold = calibrate_threshold(labels[fitting], scores[fitting])
        correct = ((scores >= threshold) == labels) & valid
        predictions[heldout] = correct[heldout]
        folds.append({"fold": fold + 1, "threshold_from_other_nine_folds": threshold,
                      "accuracy_all_600": float(correct[heldout].mean()),
                      "accuracy_valid_pairs": float(correct[heldout & valid].mean()),
                      "valid_pairs": int(np.sum(heldout & valid))})
    result = {"protocol": "Official 6000 LFW pairs, 10 folds; pretrained encoder fixed, threshold calibrated on other nine folds",
              "preprocessing": "MTCNN bounding-box crop, margin 14, 160x160, center_weighted_size; upstream standardization",
              "model": "VGGFace2 pretrained InceptionResnetV1", "folds": folds,
              "accuracy_mean": float(np.mean([x["accuracy_all_600"] for x in folds])),
              "accuracy_std": float(np.std([x["accuracy_all_600"] for x in folds], ddof=1)),
              "valid_pairs": int(valid.sum()), "total_pairs": 6000,
              "upstream_reported_accuracy": .9965,
              "upstream_reference": "https://github.com/timesler/facenet-pytorch#pretrained-models",
              "pair_file_sha256": sha256(source), "weights_sha256": sha256(ROOT / "models/20180402-114759-vggface2.pt"),
              "limitation": "Pretraining/evaluation identity overlap not audited; reproduction is a separate baseline experiment, not the joint model score."}
    result["difference_from_upstream_pp"] = 100 * (result["accuracy_mean"] - result["upstream_reported_accuracy"])
    result["within_two_percentage_points"] = abs(result["difference_from_upstream_pp"]) <= 2
    json_dump(output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    run()

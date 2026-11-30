from __future__ import annotations

import csv

import numpy as np
import torch

from .common import json_dump, sha256
from .data import load_features, make_pairs
from .metrics import calibrate_threshold, pair_scores, verification_metrics
from .model import restore_adapter


def evaluate(cfg):
    data = load_features(cfg)
    adapter, saved = restore_adapter(cfg, data)
    with torch.inference_mode():
        corrected, logits = adapter(torch.from_numpy(data["features"]))
    feature_sets = {"baseline": data["features"], "adapted": corrected.numpy()}
    rates = [0.0] + cfg["mask_rates"]
    thresholds, validation = {}, {}
    for name, features in feature_sets.items():
        all_labels, all_scores = [], []
        for rate in rates:
            pairs, labels = make_pairs(data, "val", rate, cfg["pairs_per_class"], cfg["seed"])
            all_labels.append(labels)
            all_scores.append(pair_scores(features, pairs))
        labels, scores = np.concatenate(all_labels), np.concatenate(all_scores)
        thresholds[name] = calibrate_threshold(labels, scores)
        validation[name] = verification_metrics(labels, scores, thresholds[name])
    selected = "adapted" if validation["adapted"]["balanced_accuracy"] > validation["baseline"]["balanced_accuracy"] + 1e-6 else "baseline"
    selection = {"selected": selected, "thresholds": thresholds, "validation": validation,
                 "selection_rule": "maximum validation balanced accuracy; tie keeps baseline",
                 "checkpoint_sha256": sha256(cfg["paths"]["checkpoint"]),
                 "weights_sha256": str(data["weights_sha256"]),
                 "manifest_sha256": str(data["manifest_sha256"]), "training_epoch": saved["epoch"]}
    # Selection is finalized from validation BEFORE any test metrics are computed.
    json_dump(cfg["paths"]["artifacts"] / "selection.json", selection)
    results, predictions = [], []
    for rate in rates:
        pairs, labels = make_pairs(data, "test", rate, cfg["pairs_per_class"], cfg["seed"])
        for name, features in feature_sets.items():
            scores = pair_scores(features, pairs)
            row = {"model": name, "occlusion_rate": rate,
                   **verification_metrics(labels, scores, thresholds[name])}
            results.append(row)
            for (reference, probe), label, score in zip(pairs, labels, scores):
                prediction = int(score >= thresholds[name])
                predictions.append({"model": name, "rate": rate,
                                    "reference": str(data["path"][reference]), "probe": str(data["path"][probe]),
                                    "reference_original": str(data["original_id"][reference]),
                                    "probe_original": str(data["original_id"][probe]),
                                    "label": int(label), "score": float(score), "threshold": thresholds[name],
                                    "prediction": prediction, "correct": prediction == int(label)})
            print(f"{name:8s} 遮挡 {rate:.0%}: 准确率 {row['accuracy']:.2%}, EER {row['eer']:.2%}", flush=True)
    test = data["split"] == "test"
    mask_labels = (data["rate"][test] > 0).astype(np.int64)
    mask_prob = logits.sigmoid().numpy()[test]
    mask_stats = verification_metrics(mask_labels, mask_prob, 0.5)
    mask_stats["unmasked_recall"] = 1 - mask_stats["far"]
    mask_stats["masked_recall"] = 1 - mask_stats["frr"]
    # FAR/FRR fields here apply to the mask classifier, not identity verification.
    mask_stats["label_meaning"] = "1=synthetic mask, 0=clean; separate from identity metrics"
    artifact_dir = cfg["paths"]["artifacts"]
    for filename, rows in [("verification.csv", results), ("predictions.csv", predictions)]:
        with (artifact_dir / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    json_dump(artifact_dir / "evaluation.json", {
        "selection": selection, "verification": results, "mask_classification": mask_stats,
        "protocol": "identity-disjoint local split; clean reference vs different original probe; same pairs at every rate",
        "test_tuned": False, "seed": cfg["seed"], "real_mask_test": False,
        "coverage_definition": "opaque pixels / aligned crop pixels",
        "limitations": ["single training seed", "synthetic masks", "correlated pairs share identities",
                        "pretraining identity overlap not excluded", "not the official LFW benchmark protocol"],
    })
    print(f"验证集选择的默认模型：{selected}；口罩分类准确率：{mask_stats['accuracy']:.2%}", flush=True)

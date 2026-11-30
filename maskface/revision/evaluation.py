from __future__ import annotations

import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from maskface.research.metrics import threshold_for_far

from .data import FOLDER, RATES, read_rows


def verification_metrics(labels, scores, threshold=None):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError("Verification requires finite scores and both pair classes")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    difference = fpr - (1 - tpr)
    upper = int(np.flatnonzero(difference >= 0)[0])
    if upper == 0:
        eer = float(fpr[0])
    else:
        fraction = -difference[upper - 1] / (difference[upper] - difference[upper - 1])
        eer = float(fpr[upper - 1] + fraction * (fpr[upper] - fpr[upper - 1]))
    if threshold is None:
        threshold = threshold_for_far(scores[labels == 0], .001)
    positive, negative = scores[labels == 1], scores[labels == 0]
    return {"tar_at_far_001": float(tpr[fpr <= .001].max()), "eer": eer,
            "auc": float(roc_auc_score(labels, scores)), "threshold": float(threshold),
            "tar_at_threshold": float((positive >= threshold).mean()),
            "far_at_threshold": float((negative >= threshold).mean()),
            "balanced_accuracy_at_threshold": float(((positive >= threshold).mean() + (negative < threshold).mean()) / 2),
            "positive_pairs": len(positive), "negative_pairs": len(negative)}


class ValidationInputs:
    def __init__(self):
        self.rows = [r for r in read_rows() if r["split"] == "validation"]
        folder = FOLDER / "evaluation/validation"
        self.pairs = np.asarray(json.loads((folder / "pairs.json").read_text("utf-8")), dtype=np.int64)
        arrays = []
        for row in self.rows:
            with np.load(folder / f"{row['original_id']}.npz") as source:
                arrays.append(source["images"])
        self.images = np.stack(arrays)

    def evaluate(self, model, batch_size=16):
        started = time.perf_counter()
        training = model.training
        model.eval()
        device = next(model.parameters()).device
        embeddings, attribute_logits = [], []
        with torch.inference_mode():
            for rate in range(9):
                emb, logits = [], []
                for start in range(0, len(self.rows), batch_size):
                    image = torch.from_numpy(self.images[start:start + batch_size, rate].astype(np.float32) / 255).to(device)
                    result = model(image)
                    emb.append(result["embedding"].cpu().numpy())
                    if result["attribute"] is not None:
                        logits.extend(result["attribute"].cpu().tolist())
                embeddings.append(np.concatenate(emb))
                attribute_logits.append(logits)
        model.train(training)
        embeddings = np.stack(embeddings)
        a, b, labels = self.pairs.T
        levels = []
        for r, rate in enumerate(RATES):
            scores = (embeddings[0, a] * embeddings[r, b]).sum(1)
            levels.append({"rate": rate, **verification_metrics(labels, scores)})
        output = {"levels": levels, "mean_tar": float(np.mean([x["tar_at_far_001"] for x in levels[1:]])),
                  "mean_eer": float(np.mean([x["eer"] for x in levels[1:]])),
                  "high_tar": float(np.mean([x["tar_at_far_001"] for x in levels[5:]])),
                  "high_eer": float(np.mean([x["eer"] for x in levels[5:]])),
                  "seconds": time.perf_counter() - started, "split": "validation"}
        if attribute_logits[0]:
            predicted = np.asarray(attribute_logits) >= 0
            truth = np.broadcast_to(np.arange(9)[:, None] > 0, predicted.shape)
            output["attribute_accuracy"] = float((predicted == truth).mean())
            output["attribute_balanced_accuracy"] = float(((~predicted[0]).mean() + predicted[1:].mean()) / 2)
        return output

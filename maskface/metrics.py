from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def calibrate_threshold(labels, scores):
    """Call ONLY on validation pairs. Maximize balanced accuracy, ties favor lower FAR."""
    fpr, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    best = np.flatnonzero(np.isclose(tpr - fpr, np.max(tpr - fpr), atol=1e-12, rtol=0))[0]
    return float(thresholds[best]) if np.isfinite(thresholds[best]) else 1.000001


def verification_metrics(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("评估必须包含有效的同人与不同人配对。")
    predicted = scores >= threshold
    tp = int(np.sum(predicted & (labels == 1)))
    tn = int(np.sum(~predicted & (labels == 0)))
    fp = int(np.sum(predicted & (labels == 0)))
    fn = int(np.sum(~predicted & (labels == 1)))
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    difference = fpr - (1 - tpr)
    right = int(np.flatnonzero(difference >= 0)[0])
    if right == 0 or difference[right] == 0:
        eer = float(fpr[right])
    else:
        left = right - 1
        ratio = -difference[left] / (difference[right] - difference[left])
        eer = float(fpr[left] + ratio * (fpr[right] - fpr[left]))
    return {"accuracy": (tp + tn) / len(labels),
            "balanced_accuracy": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            "far": fp / (fp + tn), "frr": fn / (fn + tp), "eer": eer,
            "auc": float(roc_auc_score(labels, scores)), "threshold": threshold,
            "true_accepts": tp, "true_rejects": tn, "false_accepts": fp,
            "false_rejects": fn, "positive_pairs": tp + fn, "negative_pairs": tn + fp}


def pair_scores(features, pairs):
    return np.clip(np.sum(features[pairs[:, 0]] * features[pairs[:, 1]], axis=1), -1, 1)

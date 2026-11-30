from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import roc_curve


def threshold_for_far(negative_scores, target):
    scores = np.asarray(negative_scores, dtype=np.float64)
    if not len(scores) or not np.isfinite(scores).all() or not 0 <= target < 1:
        raise ValueError("FAR 校准需要有效的不同人分数和 [0,1) 内的目标。")
    descending = np.sort(scores)[::-1]
    allowed = math.floor(target * len(scores))
    # Use a float32-representable strict boundary, including for tied scores.
    return float(np.nextafter(np.float32(descending[allowed]), np.float32(np.inf)))


def low_far_summary(labels, scores, validation_threshold, target, minimum_negatives):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    if not len(positives) or not len(negatives):
        raise ValueError("低 FAR 评价需要同人和不同人配对。")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {
        "tar_at_validation_far_threshold": float(np.mean(positives >= validation_threshold)),
        "actual_test_far_at_validation_threshold": float(np.mean(negatives >= validation_threshold)),
        "validation_far_threshold": validation_threshold,
        "empirical_test_roc_tar_at_far_leq_target": float(np.max(tpr[fpr <= target])),
        "far_target": target, "negative_pairs": len(negatives),
        "false_accept_count_at_validation_threshold": int(np.sum(negatives >= validation_threshold)),
        "expected_false_accepts_at_target": len(negatives) * target,
        "low_far_resolution_limited": len(negatives) < minimum_negatives,
        "note": "ROC-derived test TAR is descriptive only. Deployment threshold comes from validation; actual test FAR may differ. Shared identities make pair observations correlated.",
    }

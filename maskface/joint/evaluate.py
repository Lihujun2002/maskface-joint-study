from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, t
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_curve
from torch.nn import functional as F

from maskface.common import ROOT, json_dump, seed_everything, sha256, stable_seed
from maskface.metrics import verification_metrics

from .data import FOLDER, OUTPUT, settings
from .engine import load_compact, provenance, summarize_verification
from .models import JointModel


def registered_runs(cfg):
    return ([(v, s) for s in cfg["seeds"] for v in cfg["variants"]]
            + [(v, s) for s in cfg["primary_extra_seeds"] for v in ["baseline", "joint"]])


def freeze():
    cfg = settings()
    expected = provenance(cfg)
    cache_name = "face_cache.json" if cfg.get("backbone") == "face_pretrained" else "cache.json"
    evaluation_inputs = {}
    for name in ["fresh", "real"]:
        folder = FOLDER / name
        cache = json.loads((folder / cache_name).read_text("utf-8"))
        spatial_path = folder / ("face_spatial.npy" if cfg.get("backbone") == "face_pretrained" else "spatial.npy")
        if sha256(spatial_path) != cache.get("sha256", cache.get("spatial_sha256")):
            raise ValueError("Evaluation feature cache integrity check failed.")
        if sha256(folder / "pixels.npy") != cache["pixels_sha256"]:
            raise ValueError("Evaluation pixel cache integrity check failed.")
        evaluation_inputs[name] = {"pixels_sha256": cache["pixels_sha256"],
                                   "spatial_sha256": cache.get("sha256", cache.get("spatial_sha256")),
                                   "manifest_sha256": sha256(folder / "manifest.json")}
    runs = []
    for variant, seed in registered_runs(cfg):
        folder = OUTPUT / "formal" / f"{variant}_seed{seed}"
        record = json.loads((folder / "run.json").read_text("utf-8"))
        if not record["complete"] or record["epochs"] != cfg["epochs"] or any(record[k] != v for k, v in expected.items()):
            raise ValueError(f"Incomplete or mismatched run: {variant}/{seed}")
        runs.append({"variant": variant, "seed": seed, "checkpoint_sha256": sha256(folder / "best.pt")})
    destination = OUTPUT / "frozen.json"
    result = {"settings": cfg, "runs": runs, **expected,
              "evaluation_inputs": evaluation_inputs,
              "fresh_cache_sha256": sha256(FOLDER / ("fresh/face_cache.json" if cfg.get("backbone") == "face_pretrained" else "fresh/cache.json")),
              "real_cache_sha256": sha256(FOLDER / ("real/face_cache.json" if cfg.get("backbone") == "face_pretrained" else "real/cache.json")),
              "evaluation_code_sha256": sha256(ROOT / "maskface/joint/evaluate.py"),
              "diagnostics_protocol_sha256": sha256(ROOT / "configs/joint_diagnostics.json"),
              "diagnostics_code_sha256": sha256(ROOT / "maskface/joint/analysis.py"),
              "selection": "All models selected by validation, no joint model test scores used before freezing.",
              "statistical_unit": "Training seed; occlusion conditions are repeated measurements.",
              "primary_comparison": "joint vs baseline using six paired seeds; secondary ablations use three common seeds."}
    result["secondary_test_plan"] = {
        "high_occlusion": "Mean TAR over 50%, 60%, 70%, 80%; attention vs baseline (3 seeds), joint vs baseline (6 seeds).",
        "module_ablation": "Mean TAR over 10%-80%; joint vs attention_restoration, attention_restoration vs restoration, attention_restoration vs attention (3 seeds each).",
        "test": "Two-sided exact paired signed-rank sign enumeration; Holm correction within each secondary family; alpha=0.05.",
        "direction": "An improvement claim requires a positive mean difference and adjusted p<0.05.",
        "timing": "Specified before any trained-model final test evaluation; secondary analyses do not replace the primary comparison."}
    if destination.exists():
        if json.loads(destination.read_text("utf-8")) != result:
            raise ValueError("Frozen experiment differs. Do not replace a completed test protocol.")
    else:
        json_dump(destination, result)
    print(f"Frozen {len(runs)} trained models.", flush=True)


def ssim_batch(a, b):
    axis = torch.arange(11, dtype=a.dtype, device=a.device) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    window = (kernel[:, None] * kernel[None, :])[None, None].expand(3, 1, 11, 11)
    mean_a = F.conv2d(a, window, groups=3)
    mean_b = F.conv2d(b, window, groups=3)
    var_a = F.conv2d(a * a, window, groups=3) - mean_a.square()
    var_b = F.conv2d(b * b, window, groups=3) - mean_b.square()
    cov = F.conv2d(a * b, window, groups=3) - mean_a * mean_b
    score = ((2 * mean_a * mean_b + .01 ** 2) * (2 * cov + .03 ** 2)
             / ((mean_a.square() + mean_b.square() + .01 ** 2) * (var_a + var_b + .03 ** 2)))
    return score.mean((1, 2, 3))


def real_pairs(rows, seed):
    groups = defaultdict(lambda: {0: [], 1: []})
    for i, row in enumerate(rows):
        groups[row["person"]][row["attribute"]].append(i)
    eligible = sorted(p for p, g in groups.items() if g[0] and g[1])
    positives = [(a, b) for p in eligible for a in groups[p][0] for b in groups[p][1]]
    negatives = [(a, b) for p in eligible for q in eligible if p != q for a in groups[p][0] for b in groups[q][1]]
    rng = np.random.default_rng(seed)
    if len(negatives) > 10000:
        negatives = [negatives[i] for i in rng.choice(len(negatives), 10000, replace=False)]
    return np.asarray(positives + negatives), np.asarray([1] * len(positives) + [0] * len(negatives))


def inference(model, name):
    folder = FOLDER / name
    rows = json.loads((folder / "manifest.json").read_text("utf-8"))
    pixels = np.load(folder / "pixels.npy", mmap_mode="r")
    spatial = np.load(folder / ("face_spatial.npy" if settings().get("backbone") == "face_pretrained" else "spatial.npy"), mmap_mode="r")
    features, attributes, reconstruction = {}, {}, []
    with torch.inference_mode():
        for rate in range(pixels.shape[1]):
            vectors, probs = [], []
            restoration_metrics = defaultdict(list)
            for start in range(0, len(rows), 32):
                image = torch.from_numpy(pixels[start:start+32, rate].astype(np.float32) / 255)
                cached = torch.from_numpy(spatial[start:start+32, rate].astype(np.float32))
                result = model(cached, image)
                vectors.append(result["embedding"].numpy())
                if result["attribute"] is not None:
                    probs.extend(result["attribute"].sigmoid().tolist())
                if name == "fresh" and model.use_restoration and rate:
                    clean = torch.from_numpy(pixels[start:start+32, 0].astype(np.float32) / 255)
                    mask = (image - clean).abs().amax(1, keepdim=True) > 1 / 255
                    restored = result["restored"]
                    for tag, value in [("input", image), ("restored", restored)]:
                        difference = (value - clean).square()
                        mse = difference.mean((1, 2, 3)).clamp_min(1e-12)
                        masked_mse = ((difference * mask).sum((1, 2, 3))
                                      / (3 * mask.sum((1, 2, 3))).clamp_min(1)).clamp_min(1e-12)
                        restoration_metrics[f"{tag}_psnr"].extend((-10 * mse.log10()).tolist())
                        restoration_metrics[f"{tag}_masked_psnr"].extend((-10 * masked_mse.log10()).tolist())
                        restoration_metrics[f"{tag}_ssim"].extend(ssim_batch(value, clean).tolist())
            features[rate] = np.concatenate(vectors)
            if probs:
                attributes[rate] = np.asarray(probs)
            if restoration_metrics:
                reconstruction.append({"rate": rate / 10, "images": len(rows),
                                       **{key: float(np.mean(value)) for key, value in restoration_metrics.items()}})
    return rows, features, attributes, reconstruction


def summarize_attribute(rows, probs, name):
    if name == "real":
        truth = np.asarray([r["attribute"] for r in rows])
        probability = probs[0]
    else:
        truth = np.concatenate([np.full(len(rows), int(rate > 0)) for rate in probs])
        probability = np.concatenate(list(probs.values()))
    predicted = probability >= .5
    return {"accuracy": float(np.mean(predicted == truth)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
            "threshold": .5, "images_or_versions": len(truth)}


def evaluate():
    seed_everything(42)
    frozen = json.loads((OUTPUT / "frozen.json").read_text("utf-8"))
    if settings() != frozen["settings"]:
        raise ValueError("Current settings differ from the frozen test protocol.")
    if frozen["evaluation_code_sha256"] != sha256(ROOT / "maskface/joint/evaluate.py"):
        raise ValueError("Evaluation implementation differs from the frozen version.")
    cfg = frozen["settings"]
    if provenance(cfg)["training_code_sha256"] != frozen["training_code_sha256"]:
        raise ValueError("Model/training implementation differs from the frozen experiment.")
    for name, expected in frozen["evaluation_inputs"].items():
        folder = FOLDER / name
        spatial_name = "face_spatial.npy" if cfg.get("backbone") == "face_pretrained" else "spatial.npy"
        for filename, key in [("pixels.npy", "pixels_sha256"), (spatial_name, "spatial_sha256"), ("manifest.json", "manifest_sha256")]:
            if sha256(folder / filename) != expected[key]:
                raise ValueError(f"Frozen evaluation input changed: {name}/{filename}")
    destination = OUTPUT / "evaluation"
    destination.mkdir(exist_ok=True)
    (destination / "pair_scores").mkdir(exist_ok=True)
    for run in frozen["runs"]:
        variant, seed = run["variant"], run["seed"]
        saved_path = destination / f"{variant}_seed{seed}.json"
        checkpoint = OUTPUT / "formal" / f"{variant}_seed{seed}" / "best.pt"
        if sha256(checkpoint) != run["checkpoint_sha256"]:
            raise ValueError("Trained model changed after freezing.")
        if saved_path.exists():
            existing = json.loads(saved_path.read_text("utf-8"))
            if existing.get("checkpoint_sha256") != run["checkpoint_sha256"] or not all(
                    (destination / "pair_scores" / f"{name}_{variant}_{seed}.npz").exists() for name in ["fresh", "real"]):
                raise ValueError("Saved evaluation result is incomplete or belongs to another checkpoint.")
            continue
        saved = torch.load(checkpoint, weights_only=True)
        model = JointModel(variant, seed).eval()
        load_compact(model, saved["model"])
        record = {"variant": variant, "seed": seed, "epoch": saved["epoch"], "checkpoint_sha256": run["checkpoint_sha256"]}
        for name in ["fresh", "real"]:
            rows, features, attributes, recovery = inference(model, name)
            if name == "fresh":
                metrics, pairs, labels, scores = summarize_verification(features, rows, list(range(len(rows))), cfg,
                                      stable_seed("joint-fresh", cfg["fresh_split_seed"]), saved["validation"]["thresholds"])
            else:
                pairs, labels = real_pairs(rows, stable_seed("joint-real", 20261127))
                score = np.sum(features[0][pairs[:, 0]] * features[0][pairs[:, 1]], axis=1)
                thresholds = saved["validation"]["thresholds"]
                result = verification_metrics(labels, score, thresholds["balanced"])
                fpr, tpr, _ = roc_curve(labels, score, drop_intermediate=False)
                result.update({"roc_tar_at_far": float(tpr[fpr <= cfg["far_target"]].max()),
                               "tar_at_validation_threshold": float((score[labels == 1] >= thresholds["far"]).mean()),
                               "actual_far": float((score[labels == 0] >= thresholds["far"]).mean())})
                metrics, scores = {"by_rate": [result], "thresholds": thresholds}, {0: score}
            metrics["restoration"] = recovery
            if attributes:
                metrics["attribute"] = summarize_attribute(rows, attributes, name)
            record[name] = metrics
            np.savez_compressed(destination / "pair_scores" / f"{name}_{variant}_{seed}.npz",
                                pairs=pairs, labels=labels, **{f"rate_{r}": s for r, s in scores.items()})
        # Isolated embedding/restoration network latency, no detector or file IO.
        sample = torch.zeros(1, 3, 112, 112)
        times = []
        with torch.inference_mode():
            for i in range(40):
                begin = time.perf_counter()
                model(sample, sample, cached=False)
                if i >= 10:
                    times.append((time.perf_counter() - begin) * 1000)
        record["benchmark"] = {"parameters": sum(p.numel() for p in model.parameters()),
                               "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                               "scope": "CPU batch 1 FP32; recognition plus available restoration/attribute heads; excludes detection and file IO."}
        json_dump(saved_path, record)
        print(f"Evaluated {variant}/{seed}: fresh macro TAR={record['fresh']['mean_masked_tar']:.4f}; "
              f"real TAR={record['real']['by_rate'][0]['roc_tar_at_far']:.4f}", flush=True)
    summarize()


def exact_paired_p(differences):
    values = np.round(np.asarray(differences), 12)
    values = values[values != 0]
    if not len(values):
        return 1.
    ranks = rankdata(np.abs(values))
    observed = abs(np.dot(np.sign(values), ranks))
    distribution = [abs(np.dot(signs, ranks)) for signs in itertools.product([-1, 1], repeat=len(values))]
    return float(np.mean(np.asarray(distribution) >= observed - 1e-12))


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.minimum(1., np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    result = np.empty_like(values)
    result[order] = adjusted
    return result.tolist()


def secondary_tests(frame, macro, cfg):
    high = frame[(frame.dataset == "fresh") & (frame.rate >= .5)]
    high = high.groupby(["variant", "seed"]).roc_tar_at_far.mean().reset_index()
    rows = []
    comparisons = [
        ("high_occlusion", "attention", "baseline", high, cfg["seeds"]),
        ("high_occlusion", "joint", "baseline", high, cfg["seeds"] + cfg["primary_extra_seeds"]),
        ("module_ablation", "joint", "attention_restoration", macro, cfg["seeds"]),
        ("module_ablation", "attention_restoration", "restoration", macro, cfg["seeds"]),
        ("module_ablation", "attention_restoration", "attention", macro, cfg["seeds"])]
    for family, improved, control, source, seeds in comparisons:
        pivot = source[source.seed.isin(seeds)].pivot(index="seed", columns="variant", values="roc_tar_at_far")
        difference = (pivot[improved] - pivot[control]).to_numpy() * 100
        rows.append({"family": family, "improved": improved, "control": control,
                     "paired_seeds": pivot.index.tolist(), "paired_differences_pp": difference.tolist(),
                     "difference_pp": float(difference.mean()), "difference_sd_pp": float(difference.std(ddof=1)),
                     "raw_exact_wilcoxon_p": exact_paired_p(difference)})
    for family in ["high_occlusion", "module_ablation"]:
        subset = [row for row in rows if row["family"] == family]
        for row, adjusted in zip(subset, holm_adjust([r["raw_exact_wilcoxon_p"] for r in subset])):
            row["holm_adjusted_p"] = adjusted
            row["significant_improvement"] = bool(row["difference_pp"] > 0 and adjusted < .05)
    return rows


def summarize():
    cfg = settings()
    records = [json.loads((OUTPUT / "evaluation" / f"{v}_seed{s}.json").read_text("utf-8")) for v, s in registered_runs(cfg)]
    rows, recovery, attributes, performance = [], [], [], []
    for record in records:
        tags = {"variant": record["variant"], "seed": record["seed"]}
        performance.append({**tags, **record["benchmark"]})
        for dataset in ["fresh", "real"]:
            rows.extend({**tags, "dataset": dataset, **m} for m in record[dataset]["by_rate"])
            recovery.extend({**tags, "dataset": dataset, **m} for m in record[dataset]["restoration"])
            if "attribute" in record[dataset]:
                attributes.append({**tags, "dataset": dataset, **record[dataset]["attribute"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(recovery).to_csv(OUTPUT / "restoration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(performance).to_csv(OUTPUT / "performance.csv", index=False, encoding="utf-8-sig")
    json_dump(OUTPUT / "attributes.json", attributes)
    metrics = ["balanced_accuracy", "eer", "auc", "roc_tar_at_far", "tar_at_validation_threshold", "actual_far"]
    common = frame[frame.seed.isin(cfg["seeds"])]
    summary = common.groupby(["dataset", "rate", "variant"], dropna=False)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUTPUT / "summary_common_three_seeds.csv", encoding="utf-8-sig")
    macro = frame[(frame.dataset == "fresh") & (frame.rate > 0)].groupby(["variant", "seed"])[metrics].mean().reset_index()
    macro.to_csv(OUTPUT / "macro_by_seed.csv", index=False, encoding="utf-8-sig")
    primary = macro[macro.variant.isin(["baseline", "joint"])].pivot(index="seed", columns="variant", values="roc_tar_at_far")
    differences = (primary.joint - primary.baseline).values * 100
    se = np.std(differences, ddof=1) / np.sqrt(len(differences))
    half = t.ppf(.975, len(differences) - 1) * se
    result = {"primary_metric": cfg["primary_endpoint"], "paired_seeds": primary.index.tolist(),
              "baseline_mean_percent": 100 * float(primary.baseline.mean()),
              "joint_mean_percent": 100 * float(primary.joint.mean()),
              "difference_pp": float(differences.mean()), "difference_sd_pp": float(differences.std(ddof=1)),
              "exact_paired_wilcoxon_p": exact_paired_p(differences),
              "seed_mean_difference_t_interval_95_pp": [float(differences.mean() - half), float(differences.mean() + half)],
              "interval_scope": "Training-seed uncertainty on one held-out identity set; t interval assumes approximately normal seed-level differences. Not an independent-subject deployment confidence interval.",
              "six_pp_target_met": bool(differences.mean() >= 6),
              "attribute_results": attributes,
              "secondary_tests": secondary_tests(frame, macro, cfg),
              "statistical_note": "One preregistered primary comparison; do not pool occlusion levels as independent repeats. Secondary high-occlusion and module-ablation families use separately Holm-adjusted exact tests."}
    json_dump(OUTPUT / "conclusions.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "attribute_results"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "evaluate", "summarize"])
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate, "summarize": summarize}[args.command]()

"""Evaluate the sealed models once, retaining pair-level evidence."""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch.nn import functional as F

from maskface.common import ROOT, json_dump, sha256

from .data import FOLDER as LFW_FOLDER
from .data import RATES, read_rows
from .evaluation import verification_metrics
from .final_protocol import FINAL, read, verify_seal
from .mixed import FOLDER
from .model_factory import model_class
from .models import RecognitionModel


def attribute_metrics(labels, logits):
    labels = np.asarray(labels).ravel()
    prediction = np.asarray(logits).ravel() >= 0
    return {"accuracy": float(accuracy_score(labels, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
            "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
            "samples": len(labels), "class_order": ["unmasked", "masked"]}


def image_metrics(image, clean, mask):
    error = (image - clean).square()
    psnr = -10 * error.mean((1, 2, 3)).clamp_min(1e-12).log10()
    masked_mse = (error * mask).sum((1, 2, 3)) / (3 * mask.sum((1, 2, 3))).clamp_min(1)
    masked_psnr = -10 * masked_mse.clamp_min(1e-12).log10()
    mean_a, mean_b = F.avg_pool2d(image, 7, 1), F.avg_pool2d(clean, 7, 1)
    var_a = F.avg_pool2d(image.square(), 7, 1) - mean_a.square()
    var_b = F.avg_pool2d(clean.square(), 7, 1) - mean_b.square()
    covariance = F.avg_pool2d(image * clean, 7, 1) - mean_a * mean_b
    ratio = ((2 * mean_a * mean_b + .01 ** 2) * (2 * covariance + .03 ** 2)
             / ((mean_a.square() + mean_b.square() + .01 ** 2) * (var_a + var_b + .03 ** 2)))
    return {"psnr": psnr.cpu().numpy(), "ssim": ratio.mean((1, 2, 3)).cpu().numpy(),
            "masked_psnr": masked_psnr.cpu().numpy()}


def fixed_threshold(validation):
    return max([r["threshold"] for r in validation["levels"]] + [validation["real_validation"]["threshold"]])


def identity_metrics(labels, scores, threshold):
    result = verification_metrics(labels, scores, threshold)
    binary = attribute_metrics(labels, np.asarray(scores, dtype=float) - threshold)
    return {**result, "accuracy_at_threshold": binary["accuracy"],
            "macro_f1_at_threshold": binary["macro_f1"],
            "confusion_matrix_at_threshold": binary["confusion_matrix"]}


class TestInputs:
    def __init__(self):
        # The guard must run before constructing this class in the final entry.
        self.rows = [r for r in read_rows() if r["split"] == "test"]
        folder = LFW_FOLDER / "evaluation/test"
        self.pairs = np.asarray(read(folder / "pairs.json"), dtype=np.int64)
        images, masks = [], []
        for row in self.rows:
            with np.load(folder / f"{row['original_id']}.npz") as source:
                images.append(source["images"])
                masks.append(source["masks"])
        self.images, self.masks = np.stack(images), np.stack(masks)
        payload = read(FOLDER / "real_test_pairs.json")
        self.real_rows = payload["rows"]
        self.real_pairs = np.asarray(payload["pairs"], dtype=np.int64)
        real = []
        for row in self.real_rows:
            with Image.open(ROOT / row["image_path"]) as f:
                real.append(np.asarray(f.convert("RGB")).transpose(2, 0, 1))
        self.real_images = np.stack(real)

    def prepare_shared_diagnostics(self, target, batch_size=16):
        """Immutable reference calculations shared by every compared model."""
        embeddings, quality = [], []
        with torch.inference_mode():
            for level in range(9):
                vectors, measures = [], []
                for start in range(0, len(self.rows), batch_size):
                    image = torch.from_numpy(self.images[start:start + batch_size, level].astype(np.float32) / 255)
                    vectors.append(target(image)[0].numpy())
                    if level:
                        clean = torch.from_numpy(self.images[start:start + batch_size, 0].astype(np.float32) / 255)
                        mask = torch.from_numpy(self.masks[start:start + batch_size, level].astype(np.float32) / 255)
                        measures.append(image_metrics(image, clean, mask))
                embeddings.append(np.concatenate(vectors))
                quality.append({k: np.concatenate([r[k] for r in measures]) for k in measures[0]} if measures else {})
        self.target_embeddings, self.input_quality = np.stack(embeddings), quality


def model_from_record(record):
    checkpoint = torch.load(ROOT / record["checkpoint"], map_location="cpu", weights_only=True)
    constructor = model_class(record.get("source_specification", {}).get("implementation"))
    model = constructor(record["variant"], record["seed"], pretrained=False).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def benchmark(model, image):
    tensor = torch.from_numpy(image[None].astype(np.float32) / 255)
    times = []
    with torch.inference_mode():
        for i in range(40):
            start = time.perf_counter()
            model(tensor)
            if i >= 8:
                times.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(np.mean(times)), "parameters": sum(p.numel() for p in model.parameters()),
            "batch_size": 1, "timed_repeats": 32, "cpu_threads": torch.get_num_threads(),
            "scope": "preprocessed input to all model outputs; excludes reading, detection and UI"}


def evaluate_model(record, inputs, target, batch_size=16):
    model = model_from_record(record)
    threshold = fixed_threshold(record["validation"])
    embeddings, logits, recovery = [], [], []
    with torch.inference_mode():
        for level, rate in enumerate(RATES):
            level_embeddings, level_logits, diagnostics = [], [], []
            for start in range(0, len(inputs.rows), batch_size):
                stop = start + batch_size
                image = torch.from_numpy(inputs.images[start:stop, level].astype(np.float32) / 255)
                result = model(image)
                level_embeddings.append(result["embedding"].numpy())
                if result["attribute"] is not None:
                    level_logits.extend(result["attribute"].tolist())
                if level > 0:
                    clean = torch.from_numpy(inputs.images[start:stop, 0].astype(np.float32) / 255)
                    mask = torch.from_numpy(inputs.masks[start:stop, level].astype(np.float32) / 255)
                    restored = result["restoration"]["image"] if result["restoration"] is not None else image
                    original_quality = {k: v[start:stop] for k, v in inputs.input_quality[level].items()}
                    restored_quality = image_metrics(restored, clean, mask) if result["restoration"] is not None else original_quality
                    reference = inputs.target_embeddings[0, start:stop]
                    input_cosine = (inputs.target_embeddings[level, start:stop] * reference).sum(1)
                    restored_cosine = (target(restored)[0].numpy() * reference).sum(1) if result["restoration"] is not None else input_cosine
                    for i in range(len(image)):
                        diagnostics.append({"original_id": inputs.rows[start + i]["original_id"],
                            **{f"input_{k}": float(v[i]) for k, v in original_quality.items()},
                            **{f"restored_{k}": float(v[i]) for k, v in restored_quality.items()},
                            "input_identity_cosine": float(input_cosine[i]), "restored_identity_cosine": float(restored_cosine[i])})
            embeddings.append(np.concatenate(level_embeddings))
            logits.append(level_logits)
            if diagnostics:
                numeric = [k for k in diagnostics[0] if k != "original_id"]
                recovery.append({"rate": rate, "images": len(diagnostics),
                                 **{k: float(np.mean([r[k] for r in diagnostics])) for k in numeric}})
                json_dump(FINAL / "recovery_per_image" / f"{record['variant']}_s{record['seed']}_r{level}.json", diagnostics)
    embeddings = np.stack(embeddings)
    a, b, labels = inputs.pairs.T
    scores = np.stack([(embeddings[0, a] * embeddings[level, b]).sum(1) for level in range(9)])
    levels = [{"rate": rate, **identity_metrics(labels, values, threshold)} for rate, values in zip(RATES, scores)]
    synthetic = {"levels": levels, "mean_tar": float(np.mean([r["tar_at_far_001"] for r in levels[1:]])),
                 "mean_eer": float(np.mean([r["eer"] for r in levels[1:]])),
                 "high_tar": float(np.mean([r["tar_at_far_001"] for r in levels[5:]])),
                 "high_eer": float(np.mean([r["eer"] for r in levels[5:]])), "recovery": recovery}
    if logits[0]:
        truth = np.broadcast_to(np.arange(9)[:, None] > 0, (9, len(inputs.rows)))
        synthetic["attribute"] = attribute_metrics(truth, logits)
    real_embeddings, real_logits = [], []
    with torch.inference_mode():
        for start in range(0, len(inputs.real_rows), batch_size):
            image = torch.from_numpy(inputs.real_images[start:start + batch_size].astype(np.float32) / 255)
            result = model(image)
            real_embeddings.append(result["embedding"].numpy())
            if result["attribute"] is not None:
                real_logits.extend(result["attribute"].tolist())
    real_embeddings = np.concatenate(real_embeddings)
    a, b, labels = inputs.real_pairs.T
    real_scores = (real_embeddings[a] * real_embeddings[b]).sum(1)
    real = identity_metrics(labels, real_scores, threshold)
    if real_logits:
        real["attribute"] = attribute_metrics([r["attribute"] for r in inputs.real_rows], real_logits)
    destination = FINAL / "pair_scores" / f"{record['variant']}_s{record['seed']}.npz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, synthetic_pairs=inputs.pairs, synthetic_scores=scores,
                        real_pairs=inputs.real_pairs, real_scores=real_scores,
                        synthetic_attribute_logits=np.asarray(logits), real_attribute_logits=np.asarray(real_logits))
    return {"variant": record["variant"], "seed": record["seed"], "best_epoch": record["best_epoch"],
            "checkpoint_sha256": record["checkpoint_sha256"], "deployment_threshold": threshold,
            "synthetic": synthetic, "real": real, "benchmark": benchmark(model, inputs.images[0, 0]),
            "pair_scores_sha256": sha256(destination),
            "restoration_metrics": "mean per-image PSNR, uniform valid 7x7 SSIM; same-source cosine from fixed shared R18; not a replacement for cross-photo verification",
            "real_scope": "conditional on preprocessing and fixed detector/label quality rules; see quality audit for all exclusions"}


def evaluate():
    seal = verify_seal(open_test=True)
    torch.set_num_threads(4)
    inputs = TestInputs()
    initial = seal["models"][0]["arguments"]["initial"]
    checkpoint = torch.load(ROOT / initial, map_location="cpu", weights_only=True)
    target = RecognitionModel("B", pretrained=False).encoder.eval().requires_grad_(False)
    target.load_state_dict({k.removeprefix("encoder."): v for k, v in checkpoint["model"].items() if k.startswith("encoder.")})
    inputs.prepare_shared_diagnostics(target)
    for record in seal["models"]:
        path = FINAL / "evaluation" / f"{record['variant']}_s{record['seed']}.json"
        if path.exists():
            previous = read(path)
            score_path = FINAL / "pair_scores" / f"{record['variant']}_s{record['seed']}.npz"
            if (previous["checkpoint_sha256"] != record["checkpoint_sha256"]
                    or previous["pair_scores_sha256"] != sha256(score_path)):
                raise ValueError("Cached evaluation does not match the sealed checkpoint or scores")
            continue
        result = evaluate_model(record, inputs, target)
        json_dump(path, result)
        print(json.dumps({"variant": record["variant"], "seed": record["seed"],
                          "test_mean_tar": result["synthetic"]["mean_tar"], "test_real_tar": result["real"]["tar_at_far_001"]}), flush=True)


if __name__ == "__main__":
    evaluate()

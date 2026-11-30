from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from maskface.common import ROOT, json_dump, seed_everything, sha256, stable_seed

from .geometry import BBoxMaskRenderer, align, alignment_matrix, pixel_box

FOLDER = ROOT / "data/a07_revision_v1"
OUTPUT = ROOT / "artifacts/a07_revision_v1"
ASSETS = ROOT / "data/research/assets"
CANDIDATES = ROOT / "artifacts/a07_revision_plan/candidate_split.json"
RATES = [r / 10 for r in range(9)]


def read_rows():
    return json.loads((FOLDER / "manifest.json").read_text("utf-8"))


def open_source(path):
    with Image.open(ROOT / path) as f:
        return ImageOps.exif_transpose(f).convert("RGB")


def prepare_lfw(batch_size=8):
    """Only detection and input preparation, never identification scoring."""
    from facenet_pytorch import MTCNN

    seed_everything(42)
    signature = sha256(CANDIDATES)
    people = json.loads(CANDIDATES.read_text("utf-8"))
    candidates = [{"source": p, "person": row["person"], "split": row["split"],
                   "dataset": "lfw", "attribute": 0}
                  for row in people for p in row["selected_sources"]]
    for name in ["detection", "images", "evaluation"]:
        (FOLDER / name).mkdir(parents=True, exist_ok=True)
    detector = MTCNN(keep_all=True, device="cpu", min_face_size=20)
    pending, records = [], []
    started = time.perf_counter()
    for row in candidates:
        digest = sha256(ROOT / row["source"])
        cache = FOLDER / "detection" / f"{digest}.json"
        if cache.exists():
            result = json.loads(cache.read_text("utf-8"))
            records.append({**row, **result})
        else:
            pending.append({**row, "original_id": digest})
    print(f"Detection: {len(records)} cached, {len(pending)} pending", flush=True)
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        images = [open_source(r["source"]) for r in batch]
        if len({im.size for im in images}) != 1:
            raise ValueError("Batch detector expects equal-size LFW source images")
        boxes, probabilities, landmarks = detector.detect(images, landmarks=True)
        for row, image, box, prob, points in zip(batch, images, boxes, probabilities, landmarks):
            result = {"original_id": row["original_id"], "source_size": list(image.size), "status": "failed"}
            try:
                valid = [] if box is None else np.flatnonzero(np.asarray(prob) >= .9)
                if len(valid) != 1:
                    raise ValueError(f"Expected one reliable face; detected {len(valid)}")
                i = valid[0]
                matrix = alignment_matrix(points[i])
                image_path = f"images/{row['original_id']}.png"
                aligned = align(image, matrix)
                aligned.save(FOLDER / image_path)
                result.update({"status": "aligned", "bbox": box[i].tolist(), "bbox_pixels": pixel_box(box[i], image.size),
                               "landmarks": points[i].tolist(), "matrix": matrix.tolist(), "confidence": float(prob[i]),
                               "image_path": image_path, "aligned_sha256": sha256(FOLDER / image_path),
                               "pixel_sha256": hashlib.sha256(np.asarray(aligned).tobytes()).hexdigest()})
            except (ValueError, np.linalg.LinAlgError) as exc:
                result["error"] = str(exc)
            json_dump(FOLDER / "detection" / f"{row['original_id']}.json", result)
            records.append({**row, **result})
        if start % 128 == 0:
            print(f"Detection {min(start + batch_size, len(pending))}/{len(pending)}; {time.perf_counter()-started:.1f}s", flush=True)
    # Restore candidate ordering so resumed runs produce byte-identical manifests.
    by_source = {r["source"]: r for r in records}
    records = [by_source[r["source"]] for r in candidates]
    counts = Counter(r["person"] for r in records if r["status"] == "aligned")
    rows = [r for r in records if r["status"] == "aligned" and counts[r["person"]] >= 2]
    duplicates = defaultdict(list)
    for row in rows:
        duplicates[row["pixel_sha256"]].append(row)
    duplicate_groups = [[{"person": r["person"], "split": r["split"], "source": r["source"]} for r in group]
                        for group in duplicates.values() if len(group) > 1]
    conflicts = [g for g in duplicate_groups if len({r["person"] for r in g}) > 1]
    json_dump(FOLDER / "detection_inventory.json", records)
    json_dump(FOLDER / "duplicate_audit.json", {"duplicate_groups": duplicate_groups, "identity_conflicts": conflicts})
    if conflicts:
        raise ValueError("Exact duplicate images have conflicting identities; inspect duplicate_audit.json before training")
    seen = set()
    unique = []
    for row in rows:
        if row["pixel_sha256"] not in seen:
            unique.append(row)
            seen.add(row["pixel_sha256"])
    counts = Counter(r["person"] for r in unique)
    rows = [r for r in unique if counts[r["person"]] >= 2]
    groups = {s: {r["person"] for r in rows if r["split"] == s} for s in ["train", "validation", "test"]}
    if any(groups[a] & groups[b] for a, b in combinations(groups, 2)):
        raise ValueError("Identity leakage")
    json_dump(FOLDER / "manifest.json", rows)
    report = {"status": "lfw_detected_and_aligned_not_real_mixed_training", "candidate_sha256": signature,
              "manifest_sha256": sha256(FOLDER / "manifest.json"), "detector": "facenet-pytorch MTCNN, probability>=0.9, exactly one face",
              "candidates": len(candidates), "images": dict(Counter(r["split"] for r in rows)),
              "identities": {s: len(v) for s, v in groups.items()}, "detection_failures": sum(r["status"] != "aligned" for r in records),
              "other_exclusions": sum(r["status"] == "aligned" for r in records) - len(rows),
              "duplicate_conflicts": len(conflicts), "model_scores_computed": False,
              "bbox_definition": "floor(left,top), ceil(right,bottom), clipped to EXIF-corrected source image",
              "real_training_ready": False, "seconds": time.perf_counter() - started}
    json_dump(FOLDER / "audit.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def prepare_evaluation(split="validation"):
    if split not in {"validation", "test"}:
        raise ValueError(split)
    rows = [r for r in read_rows() if r["split"] == split]
    destination = FOLDER / "evaluation" / split
    destination.mkdir(parents=True, exist_ok=True)
    renderer = BBoxMaskRenderer(ASSETS)
    all_metadata = []
    for i, row in enumerate(rows):
        path = destination / f"{row['original_id']}.npz"
        meta_path = path.with_suffix(".json")
        if path.exists() and meta_path.exists():
            all_metadata.extend(json.loads(meta_path.read_text("utf-8")))
            continue
        raw = open_source(row["source"])
        seed = stable_seed(f"{split}:{row['original_id']}:evaluation", 20261128)
        images, masks, metadata = [], [], []
        for rate in RATES:
            masked, alpha, meta = renderer.render(raw, row["bbox"], row["landmarks"], rate, seed)
            images.append(np.asarray(align(masked, row["matrix"])).transpose(2, 0, 1))
            masks.append(np.asarray(align(alpha, row["matrix"]))[None])
            meta.update({"original_id": row["original_id"], "aligned_coverage": float((masks[-1] >= 128).mean())})
            metadata.append(meta)
        np.savez_compressed(path, images=np.stack(images), masks=np.stack(masks))
        json_dump(meta_path, metadata)
        all_metadata.extend(metadata)
        if i % 50 == 0:
            print(f"Fixed {split} input {i}/{len(rows)}", flush=True)
    pairs = make_pairs(rows)
    json_dump(destination / "pairs.json", pairs)
    json_dump(destination / "audit.json", {"images": len(rows), "rates": RATES, "measurements": all_metadata,
              "max_area_error": max(abs(m["target"] - m["measured_bbox_rate"]) for m in all_metadata),
              "positive_pairs": sum(p[2] for p in pairs), "negative_pairs": sum(p[2] == 0 for p in pairs),
              "manifest_sha256": sha256(FOLDER / "manifest.json"), "model_scores_computed": False})
    print(f"Prepared {split}: {len(rows)} images x 9 levels; {len(pairs)} unique pairs", flush=True)


def make_pairs(rows, negative_count=50000, seed=20261128):
    people = defaultdict(list)
    for i, row in enumerate(rows):
        people[row["person"]].append(i)
    positives = [(a, b, 1) for indices in people.values() for a, b in combinations(indices, 2)]
    rng = np.random.default_rng(seed)
    if len(positives) > 2000:
        positives = [positives[int(i)] for i in rng.choice(len(positives), 2000, replace=False)]
    maximum = len(rows) * (len(rows) - 1) // 2 - sum(len(v) * (len(v)-1)//2 for v in people.values())
    target = min(negative_count, maximum)
    negatives = set()
    while len(negatives) < target:
        for a, b in rng.integers(0, len(rows), size=(4096, 2)):
            a, b = sorted((int(a), int(b)))
            if a != b and rows[a]["person"] != rows[b]["person"]:
                negatives.add((a, b, 0))
            if len(negatives) == target:
                break
    return positives + sorted(negatives)


class TrainingDataset(Dataset):
    """Deterministic per-epoch augmentation; no training access to test identities."""
    def __init__(self, seed=42, epoch=0, clean_probability=.125, rows=None):
        self.rows = rows if rows is not None else [r for r in read_rows() if r["split"] == "train"]
        if any(r["split"] != "train" for r in self.rows):
            raise ValueError("Training accepts training identities only")
        self.people = sorted({r["person"] for r in self.rows})
        self.classes = {p: i for i, p in enumerate(self.people)}
        self.seed, self.epoch, self.clean_probability = seed, epoch, clean_probability
        self.renderer = BBoxMaskRenderer(ASSETS)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        seed = stable_seed(f"{row['original_id']}:{self.epoch}", self.seed)
        rng = np.random.default_rng(seed)
        rate = 0. if rng.random() < self.clean_probability else float(rng.integers(1, 9) / 10)
        raw = open_source(row["source"])
        masked, alpha, _ = self.renderer.render(raw, row["bbox"], row["landmarks"], rate, seed)
        image, clean, mask = [np.asarray(align(x, row["matrix"]), dtype=np.float32) / 255 for x in (masked, raw, alpha)]
        if rng.random() < .5:
            image, clean, mask = image[:, ::-1].copy(), clean[:, ::-1].copy(), mask[:, ::-1].copy()
        return {"image": torch.from_numpy(image.transpose(2, 0, 1).copy()),
                "clean": torch.from_numpy(clean.transpose(2, 0, 1).copy()), "mask": torch.from_numpy(mask[None].copy()),
                "identity": self.classes[row["person"]], "attribute": float(rate > 0), "paired": True, "rate": rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["detect", "validation", "test"])
    args = parser.parse_args()
    if args.action == "detect":
        prepare_lfw()
    else:
        prepare_evaluation(args.action)

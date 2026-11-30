from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import torch
from PIL import Image

from maskface.common import json_dump, json_load, sha256, stable_seed

from .config import data_signature
from .protocol import audit


def prepare(cfg, detector_device="cpu"):
    from maskface.vision import FaceDetector

    if detector_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前环境不能使用 CUDA；可在现有 CPU 环境预处理，再将准备好的数据复制到 GPU 环境。")
    sources, audit_record = audit(cfg)
    folder = cfg["paths"]["prepared"]
    (folder / "images").mkdir(parents=True, exist_ok=True)
    detector = FaceDetector(0.9)
    detector.model.to(detector_device)
    detector.model.device = torch.device(detector_device)
    seen, records, failures = {}, [], []
    # Check the held-out source first, so exact image copies are removed from CASIA.
    sources.sort(key=lambda r: (r["dataset"] != "lfw", r["source_path"]))
    for number, source in enumerate(sources, 1):
        digest = sha256(source["source_path"])
        if digest in seen:
            previous = seen[digest]
            if source["dataset"] == "casia" and previous["dataset"] == "lfw":
                failures.append({**source, "reason": "exact image duplicate of LFW; excluded from training source"})
                continue
            if previous["person"] != source["person"]:
                raise ValueError(f"相同图片被映射为不同身份，请核对：{source['source_path']} 和 {previous['source_path']}")
            if source["dataset"] == "casia":
                failures.append({**source, "reason": "duplicate image in same canonical identity"})
                continue
        seen[digest] = source
        image_path = f"images/{digest}_{cfg['image_size']}.png"
        destination = folder / image_path
        try:
            if not destination.exists():
                face, _, _, _ = detector.face(source["source_path"])
                face.resize((cfg["image_size"], cfg["image_size"]), Image.Resampling.BILINEAR).save(destination)
            records.append({**source, "original_id": digest, "image_path": image_path})
        except (ValueError, OSError, RuntimeError) as error:
            failures.append({**source, "reason": str(error)})
        if number % 500 == 0:
            print(f"人脸预处理 {number}/{len(sources)}，有效 {len(records)}", flush=True)
    counts = Counter((row["split"], row["person"]) for row in records)
    dropped = [row for row in records if row["split"] != "test" and counts[(row["split"], row["person"])] < 2]
    failures.extend({**row, "reason": "fewer than two usable originals in this identity after preprocessing"}
                    for row in dropped)
    records = [row for row in records if row["split"] == "test" or counts[(row["split"], row["person"])] >= 2]
    for split in ["train", "val", "test"]:
        if len({r["person"] for r in records if r["split"] == split}) < 2:
            raise ValueError(f"{split} 的有效身份不足。")
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    json_dump(folder / "metadata.json", {
        "data_signature": data_signature(cfg), "manifest_sha256": sha256(manifest),
        "identity_audit": audit_record, "images_by_split": dict(Counter(r["split"] for r in records)),
        "identities_by_split": {s: len({r["person"] for r in records if r["split"] == s}) for s in ["train", "val", "test"]},
        "alignment": "MTCNN five-point similarity on original unmasked/unaltered source, resized to configured input",
        "failure_count": len(failures), "test_source_image_count": sum(r["split"] == "test" for r in sources),
    })
    json_dump(folder / "failures.json", failures)
    print(f"预处理完成：{len(records)} 张有效图片；遮挡在训练/评估时确定性生成。", flush=True)


def load_manifest(cfg):
    folder = cfg["paths"]["prepared"]
    if not (folder / "metadata.json").exists():
        raise FileNotFoundError("缺少正式实验预处理结果，请先完成身份映射、audit 和 prepare。")
    metadata = json_load(folder / "metadata.json")
    if metadata["data_signature"] != data_signature(cfg) or metadata["manifest_sha256"] != sha256(folder / "manifest.jsonl"):
        raise ValueError("预处理设置或清单发生变化，请重新准备正式实验数据。")
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    sets = {s: {r["person"] for r in rows if r["split"] == s} for s in ["train", "val", "test"]}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise ValueError("正式实验数据存在跨集合身份重叠。")
    return rows, metadata


def validation_indices(rows, limit, seed):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if row["split"] == "val":
            groups[row["person"]].append(index)
    rng = np.random.default_rng(seed)
    people = sorted(groups)
    rng.shuffle(people)
    selected = []
    for person in people:
        budget = min(10, limit - len(selected))
        if budget < 2:
            break
        choices = groups[person].copy()
        rng.shuffle(choices)
        selected.extend(choices[:budget])
    return selected


def sample_pairs(rows, indices, positive_count, negative_count, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i in indices:
        groups[rows[i]["person"]].append(i)
    people = sorted(groups)
    if len(people) < 2:
        raise ValueError("验证配对至少需要两个身份。")
    positives = []
    # Bounded per-identity proposals avoid constructing an all-images N² matrix.
    for person in people:
        candidates = groups[person]
        chosen = rng.choice(candidates, min(20, len(candidates)), replace=False).tolist()
        positives.extend((a, b) for a, b in combinations(chosen, 2) if rows[a]["original_id"] != rows[b]["original_id"])
    if not positives:
        raise ValueError("没有来自不同原图的同人配对。")
    positive_indices = rng.choice(len(positives), min(positive_count, len(positives)), replace=False)
    selected_positive = [positives[int(i)] for i in positive_indices]
    maximum_negative = (len(indices) ** 2 - sum(len(group) ** 2 for group in groups.values())) // 2
    target = min(negative_count, maximum_negative)
    negative_set = set()
    attempts = 0
    while len(negative_set) < target and attempts < max(1000, target * 100):
        a, b = rng.choice(len(people), 2, replace=False)
        pair = tuple(sorted((int(rng.choice(groups[people[a]])), int(rng.choice(groups[people[b]])))))
        if rows[pair[0]]["original_id"] != rows[pair[1]]["original_id"]:
            negative_set.add(pair)
        attempts += 1
    if len(negative_set) < target:
        raise ValueError("无法生成所需数量的不同人配对，请检查数据规模或降低配对预算。")
    pairs = selected_positive + sorted(negative_set)
    labels = [1] * len(selected_positive) + [0] * len(negative_set)
    pairs = np.asarray(pairs, dtype=np.int64)
    swap = rng.random(len(pairs)) < 0.5
    pairs[swap] = pairs[swap, ::-1]
    return pairs, np.asarray(labels, dtype=np.int64)


def official_lfw_pairs(cfg, rows):
    path = cfg["paths"]["assets"] / "lfw_pairs.txt"
    if not path.exists():
        raise FileNotFoundError("缺少 LFW 官方配对清单，请运行 research assets。")
    lines = [line.strip().split() for line in path.read_text().splitlines() if line.strip()]
    folds, per_class = map(int, lines[0])
    if len(lines) - 1 != folds * per_class * 2:
        raise ValueError("LFW 配对清单行数与协议不符。")
    lookup = {(r["source_id"], r["filename"]): i for i, r in enumerate(rows) if r["split"] == "test"}
    pairs, labels, fold_ids, skipped = [], [], [], []
    for index, fields in enumerate(lines[1:]):
        if len(fields) == 3:
            person_a, number_a, number_b = fields
            person_b, label = person_a, 1
        elif len(fields) == 4:
            person_a, number_a, person_b, number_b = fields
            label = 0
        else:
            raise ValueError("LFW 配对清单格式无效。")
        key_a = (person_a, f"{person_a}_{int(number_a):04d}.jpg")
        key_b = (person_b, f"{person_b}_{int(number_b):04d}.jpg")
        if key_a not in lookup or key_b not in lookup:
            skipped.append(index)
            continue
        a, b = lookup[key_a], lookup[key_b]
        if (rows[a]["person"] == rows[b]["person"]) != bool(label):
            raise ValueError("人物映射与 LFW 官方同人/不同人标签冲突。")
        if rows[a]["original_id"] == rows[b]["original_id"]:
            skipped.append(index)
            continue
        pairs.append([a, b])
        labels.append(label)
        fold_ids.append(index // (per_class * 2))
    return np.asarray(pairs, dtype=np.int64), np.asarray(labels), {
        "official_pairs_total": folds * per_class * 2, "used_pairs": len(pairs),
        "skipped_pairs": skipped, "fold_ids": fold_ids,
        "protocol_note": "Official pair list with thresholds calibrated on external CASIA validation identities; NOT standard nine-fold threshold tuning.",
    }


def validation_pairs(cfg, rows):
    settings = cfg["evaluation"]
    indices = validation_indices(rows, settings["validation_max_images"], cfg["split_seed"])
    return sample_pairs(rows, indices, settings["validation_positive_pairs"],
                        settings["validation_negative_pairs"], stable_seed("val-pairs", cfg["split_seed"]))

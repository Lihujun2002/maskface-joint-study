from __future__ import annotations

import collections
import json
import time
from itertools import combinations

import numpy as np

from .common import ROOT, config_signature, json_dump, json_load, sha256, stable_seed

PREPROCESS_VERSION = "five-point-similarity-160-opaque-mask-v1"


def split_identities(identities, fractions, seed):
    identities = sorted(set(identities))
    np.random.default_rng(seed).shuffle(identities)
    first = int(len(identities) * fractions[0])
    second = first + int(len(identities) * fractions[1])
    return {"train": identities[:first], "val": identities[first:second], "test": identities[second:]}


def read_manifest(cfg):
    path = cfg["paths"]["prepared"] / "manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError("缺少数据清单，请先运行 python -m maskface prepare。")
    metadata = json_load(path.parent / "dataset.json")
    if metadata["config_signature"] != config_signature(cfg):
        raise ValueError("数据设置已变化，请重新运行 prepare 和 extract，不能混用旧数据。")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line], path


def prepare(cfg):
    from PIL import Image

    from .vision import FaceDetector, synthetic_mask

    raw = cfg["paths"]["raw"]
    if not raw.exists():
        raise FileNotFoundError("缺少 LFW 原图，请先运行 python -m maskface download。")
    prepared = cfg["paths"]["prepared"]
    prepared.mkdir(parents=True, exist_ok=True)
    failures, by_hash = [], collections.defaultdict(list)
    for path in sorted(raw.glob("*/*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            by_hash[sha256(path)].append(path)
    groups = collections.defaultdict(list)
    for digest, paths in by_hash.items():
        if len({p.parent.name for p in paths}) > 1:
            failures.append({"reason": "相同图片属于不同身份，整组排除", "paths": list(map(str, paths))})
            continue
        path = paths[0]
        groups[path.parent.name].append((path, digest))
        for duplicate in paths[1:]:
            failures.append({"path": str(duplicate), "reason": "重复原图"})
    eligible = [identity for identity, items in groups.items() if len(items) >= 2]
    splits = split_identities(eligible, cfg["split_fractions"], cfg["seed"])
    detector = FaceDetector(cfg["min_detection_probability"])
    records, statistics = [], {}
    start = time.perf_counter()
    for split, identities in splits.items():
        count = 0
        used = 0
        for identity in identities:
            remaining = cfg["image_limits"][split] - count
            if remaining < 2:
                break
            candidates = list(groups[identity])
            np.random.default_rng(stable_seed(identity, cfg["seed"])).shuffle(candidates)
            accepted = []
            for source, digest in candidates:
                if len(accepted) >= min(remaining, cfg["max_images_per_identity"]):
                    break
                folder = prepared / "images" / digest[:20]
                clean_path = folder / "clean.png"
                info_path = folder / "face.json"
                try:
                    if clean_path.exists() and info_path.exists() and json_load(info_path).get("version") == PREPROCESS_VERSION:
                        face = Image.open(clean_path).convert("RGB")
                    else:
                        face, _, box, probability = detector.face(source)
                        folder.mkdir(parents=True, exist_ok=True)
                        face.save(clean_path)
                        json_dump(info_path, {"box": box, "probability": probability,
                                             "source_sha256": digest, "version": PREPROCESS_VERSION})
                    accepted.append((source, digest, face, folder))
                except (ValueError, OSError, RuntimeError) as error:
                    failures.append({"path": str(source), "reason": str(error)})
            if len(accepted) < 2:
                failures.append({"identity": identity, "reason": "有效原图不足两张，排除该身份"})
                continue
            used += 1
            for source, digest, face, folder in accepted:
                for rate in [0.0] + cfg["mask_rates"]:
                    path = folder / ("clean.png" if rate == 0 else f"mask_{rate:.2f}.png")
                    if rate:
                        masked, actual = synthetic_mask(face, rate, stable_seed(f"{digest}:{rate}", cfg["seed"]))
                        masked.save(path)
                    else:
                        actual = 0.0
                    records.append({"original_id": digest, "identity": identity, "split": split,
                                    "rate": rate, "actual_rate": actual, "path": str(path.relative_to(ROOT)),
                                    "image_sha256": sha256(path), "source": str(source.relative_to(ROOT))})
                count += 1
            if count % 100 < len(accepted):
                print(f"{split}: 已处理 {count}/{cfg['image_limits'][split]} 张原图", flush=True)
        if used < 2:
            raise ValueError(f"{split} 中有效身份不足，无法进行同人／不同人验证。")
        statistics[split] = {"identities": used, "originals": count,
                             "total_images": count * (len(cfg["mask_rates"]) + 1)}
        print(f"{split} 完成：{used} 个身份，{count} 张原图", flush=True)
    manifest = prepared / "manifest.jsonl"
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    json_dump(prepared / "dataset.json", {
        "statistics": statistics, "config_signature": config_signature(cfg),
        "preprocess_version": PREPROCESS_VERSION, "manifest_sha256": sha256(manifest),
        "seed": cfg["seed"], "synthetic_fraction": len(cfg["mask_rates"]) / (len(cfg["mask_rates"]) + 1),
        "coverage_denominator": "entire aligned 160x160 crop, not anatomical face area",
        "duration_seconds": time.perf_counter() - start, "failures": len(failures),
    })
    json_dump(prepared / "failures.json", failures)
    print(f"数据清单：{manifest}", flush=True)


def extract(cfg):
    from .vision import FaceEncoder

    records, manifest = read_manifest(cfg)
    fingerprint = sha256(manifest)
    weights_hash = sha256(cfg["paths"]["weights"])
    path = cfg["paths"]["cache"]
    if path.exists():
        try:
            old = load_features(cfg)
            if str(old["weights_sha256"]) == weights_hash:
                print("已有匹配的特征缓存，无需重复计算。", flush=True)
                return
        except ValueError:
            pass
    encoder = FaceEncoder(cfg["paths"]["weights"])
    vectors, times = [], []
    started = time.perf_counter()
    for offset in range(0, len(records), cfg["batch_size"]):
        batch = records[offset:offset + cfg["batch_size"]]
        for row in batch:
            if sha256(ROOT / row["path"]) != row["image_sha256"]:
                raise ValueError(f"处理后的图片已变化，请重新运行 prepare：{row['path']}")
        tick = time.perf_counter()
        vectors.append(encoder.encode([ROOT / row["path"] for row in batch]))
        times.append((time.perf_counter() - tick) / len(batch))
        if offset % (cfg["batch_size"] * 10) == 0:
            print(f"特征提取 {min(offset + len(batch), len(records))}/{len(records)}，已用 {time.perf_counter() - started:.0f} 秒", flush=True)
    payload = {key: np.array([row[key] for row in records]) for key in
               ["original_id", "identity", "split", "rate", "actual_rate", "path"]}
    payload.update(features=np.concatenate(vectors).astype(np.float32),
                   manifest_sha256=np.array(fingerprint), weights_sha256=np.array(weights_hash))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    temporary.replace(path)
    json_dump(cfg["paths"]["artifacts"] / "extraction.json", {
        "images": len(records), "total_seconds": time.perf_counter() - started,
        "seconds_per_face_batch_p50": float(np.median(times)),
        "seconds_per_face_batch_p90": float(np.percentile(times, 90)),
        "batch_size": cfg["batch_size"], "threads": cfg["threads"],
        "note": "CPU batch feature extraction; excludes initial detector, not end-to-end UI latency",
    })
    print(f"特征缓存已保存：{path}", flush=True)


def load_features(cfg):
    if not cfg["paths"]["cache"].exists():
        raise FileNotFoundError("缺少特征缓存，请先运行 python -m maskface extract。")
    _, manifest = read_manifest(cfg)
    with np.load(cfg["paths"]["cache"], allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    if str(payload["manifest_sha256"]) != sha256(manifest):
        raise ValueError("数据清单与特征缓存不匹配，请重新提取特征。")
    if str(payload["weights_sha256"]) != sha256(cfg["paths"]["weights"]):
        raise ValueError("预训练权重发生变化，请重新提取特征。")
    return payload


def make_pairs(data, split, rate, limit, seed):
    """Reference is clean; probe is a DIFFERENT original, optionally occluded."""
    clean = np.flatnonzero((data["split"] == split) & (data["rate"] == 0))
    probe = {str(data["original_id"][i]): i for i in np.flatnonzero(
        (data["split"] == split) & np.isclose(data["rate"], rate))}
    positive, negative = [], []
    for a, b in combinations(clean.tolist(), 2):
        if data["original_id"][a] == data["original_id"][b]:
            raise ValueError("重复原图不能用于验证配对。")
        bucket = positive if data["identity"][a] == data["identity"][b] else negative
        bucket.append((a, b))
    count = min(limit, len(positive), len(negative))
    if count < 2:
        raise ValueError(f"{split} 的有效正负配对不足。")
    rng = np.random.default_rng(stable_seed(split, seed))
    selected, labels = [], []
    for bucket, label in [(positive, 1), (negative, 0)]:
        for choice in rng.choice(len(bucket), count, replace=False):
            a, b = bucket[choice]
            if rng.random() < 0.5:
                a, b = b, a
            selected.append((a, probe[str(data["original_id"][b])]))
            labels.append(label)
    return np.asarray(selected, dtype=np.int64), np.asarray(labels, dtype=np.int64)

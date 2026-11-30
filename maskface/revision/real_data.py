from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import zipfile
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

from maskface.common import ROOT, json_dump, seed_everything, sha256, stable_seed

from .geometry import align, alignment_matrix, pixel_box

FOLDER = ROOT / "data/a07_revision_real_v1"
RAW = ROOT / "data/raw/rmfrd/selected"
SOURCE = "https://pan.baidu.com/s/1XvGepj84SCA9rlVb9rGhEQ"

# Source labels, not predictions from face images. Conservative cross-source
# exclusions include commonly used English stage names as well as name order.
ALIASES = {
    "chenglong": ["Jackie Chan"], "lilianjie": ["Jet Li"], "liangchaowei": ["Tony Leung", "Tony Leung Chiu Wai"],
    "liudehua": ["Andy Lau"], "guofucheng": ["Aaron Kwok"], "zhourunfa": ["Chow Yun Fat"],
    "zhouxingchi": ["Stephen Chow"], "wangfei": ["Faye Wong"], "chenhuilin": ["Kelly Chen"],
    "meiyanfang": ["Anita Mui"], "zhangxueyou": ["Jacky Cheung"], "zhangbaizhi": ["Cecilia Cheung"],
    "chenguanxi": ["Edison Chen"], "xietingfeng": ["Nicholas Tse"], "liujialing": ["Carina Lau"],
    "zhangziyi": ["Zhang Ziyi", "Ziyi Zhang"], "shuqi": ["Shu Qi"], "zhaowei": ["Vicki Zhao", "Wei Zhao"],
    "zhoujielun": ["Jay Chou"], "caiyilin": ["Jolin Tsai"], "caizhuoyan": ["Charlene Choi"],
    "zhongxintong": ["Gillian Chung"], "yangqianhua": ["Miriam Yeung"], "zhangshaohan": ["Angela Chang"],
    "wanglihong": ["Leehom Wang"], "mowenwei": ["Karen Mok"], "xuruoxuan": ["Vivian Hsu"],
    "linxinru": ["Ruby Lin"], "daipeini": ["Penny Tai"], "chenyixun": ["Eason Chan"],
    "rongzuer": ["Joey Yung"], "gutianle": ["Louis Koo"], "huangqiusheng": ["Anthony Wong"],
    "yaoming": ["Yao Ming"], "liuxiang": ["Liu Xiang"], "guojingjing": ["Guo Jingjing"],
}


def normalized(text):
    return "".join(c.lower() for c in text if c.isalnum())


def exclusion_names():
    names = [p.name for p in (ROOT / "data/raw/lfw_funneled").iterdir() if p.is_dir()]
    mfr2 = ROOT / "data/joint_completion/external/mfr2/mfr2"
    names += [p.name for p in mfr2.iterdir() if p.is_dir()]
    result = defaultdict(set)
    for name in names:
        tokens = name.replace("-", "_").split("_")
        forms = [name] + (["".join(p) for p in permutations(tokens)] if len(tokens) <= 3 else [])
        for form in forms:
            result[normalized(form)].add(name)
    return result


def select_and_extract(archive):
    archive = Path(archive)
    if archive.suffix.lower() != ".zip" or archive.stat().st_size != 639995058:
        raise ValueError("Expected completed 639995058-byte official ZIP, not the client's partial download")
    exclusions = exclusion_names()
    groups = {0: defaultdict(list), 1: defaultdict(list)}
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            parts = PurePosixPath(info.filename).parts
            if info.is_dir() or len(parts) != 4 or Path(parts[-1]).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            domain = {"AFDB_face_dataset": 0, "AFDB_masked_face_dataset": 1}.get(parts[1])
            if domain is not None:
                groups[domain][parts[2]].append(info)
        common = sorted(set(groups[0]) & set(groups[1]))
        overlaps, eligible = {}, []
        for name in common:
            candidates = [name] + ALIASES.get(name, [])
            hits = sorted(set().union(*(exclusions.get(normalized(n), set()) for n in candidates)))
            if hits:
                overlaps[name] = hits
            else:
                eligible.append(name)
        order = np.random.default_rng(20261128).permutation(len(eligible))
        test_count = round(.15 * len(eligible))
        validation_count = round(.15 * len(eligible))
        tests = {eligible[int(i)] for i in order[:test_count]}
        validation = {eligible[int(i)] for i in order[test_count:test_count + validation_count]}
        rows = []
        RAW.mkdir(parents=True, exist_ok=True)
        root = RAW.resolve()
        for name in eligible:
            split = "test" if name in tests else "validation" if name in validation else "train"
            for attribute in [0, 1]:
                choices = sorted(groups[attribute][name], key=lambda i: i.filename)
                cap = 12 if split == "train" else 6
                order = np.random.default_rng(stable_seed(f"rmfrd:{name}:{attribute}", 20261128)).permutation(len(choices))
                for index in order[:cap]:
                    info = choices[int(index)]
                    target = (RAW / info.filename).resolve()
                    if not target.is_relative_to(root) or stat.S_ISLNK(info.external_attr >> 16):
                        raise ValueError("Unsafe archive entry")
                    if info.file_size > 25 * 1024 * 1024:
                        raise ValueError("Unexpectedly large individual image")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        with zipped.open(info) as source, target.open("wb") as destination:
                            shutil.copyfileobj(source, destination)
                    if target.stat().st_size != info.file_size:
                        raise ValueError(f"Incomplete extraction: {info.filename}")
                    rows.append({"source": str(target.relative_to(ROOT)), "person": f"rmfrd:{name}", "source_person": name,
                                 "split": split, "dataset": "rmfrd", "attribute": attribute, "original_id": sha256(target)})
    candidate_path = FOLDER / "candidates.json"
    if candidate_path.exists() and json.loads(candidate_path.read_text("utf-8")) != rows:
        raise ValueError("Previously reserved real identities differ; do not silently redraw the split")
    json_dump(candidate_path, rows)
    json_dump(FOLDER / "source_audit.json", {"source": SOURCE, "archive": str(archive), "archive_sha256": sha256(archive),
              "raw_clean_directories": len(groups[0]), "raw_clean_images": sum(map(len, groups[0].values())),
              "raw_masked_directories": len(groups[1]), "raw_masked_images": sum(map(len, groups[1].values())),
              "matched_directory_labels": len(common), "excluded_overlaps": overlaps, "aliases": ALIASES,
              "selected_identities": len(eligible), "selected_images_before_detection": len(rows),
              "identity_split_seed": 20261128, "model_scores_used": False,
              "identity_audit_scope": "Dataset-provided directory identity labels; normalized names, token order, documented stage-name aliases, exact image hashes and later image-similarity review. Not a proof that every annotation in the public source is correct."})
    print(f"RMFRD: {len(common)} matched labels; {len(overlaps)} cross-source identities excluded; {len(rows)} candidate images", flush=True)
    return rows


def prepare(archive):
    from facenet_pytorch import MTCNN

    seed_everything(42, threads=2)
    rows = select_and_extract(archive)
    for name in ["detection", "images"]:
        (FOLDER / name).mkdir(parents=True, exist_ok=True)
    detector = MTCNN(keep_all=True, device="cpu", min_face_size=20)
    inventory = []
    for number, row in enumerate(rows):
        record = FOLDER / "detection" / f"{row['original_id']}.json"
        if record.exists():
            result = json.loads(record.read_text("utf-8"))
        else:
            result = {"status": "failed"}
            try:
                with Image.open(ROOT / row["source"]) as f:
                    original = ImageOps.exif_transpose(f).convert("RGB")
                if min(original.size) < 32:
                    raise ValueError("Minimum source dimension below 32 pixels")
                scale = min(max(1., 160 / min(original.size)), 512 / max(original.size))
                image = original.resize(tuple(round(x * scale) for x in original.size), Image.Resampling.BILINEAR)
                boxes, probabilities, points = detector.detect(image, landmarks=True)
                valid = [] if boxes is None else np.flatnonzero(np.asarray(probabilities) >= .9)
                if len(valid) != 1:
                    raise ValueError(f"Expected one reliable face; detected {len(valid)}")
                i = valid[0]
                scales = np.asarray(image.size) / np.asarray(original.size)
                box = (boxes[i].reshape(2, 2) / scales).reshape(-1)
                landmarks = points[i] / scales
                matrix = alignment_matrix(landmarks)
                aligned = align(original, matrix)
                path = FOLDER / "images" / f"{row['original_id']}.png"
                aligned.save(path)
                result = {"status": "aligned", "bbox": box.tolist(), "bbox_pixels": pixel_box(box, original.size),
                          "landmarks": landmarks.tolist(), "matrix": matrix.tolist(), "confidence": float(probabilities[i]),
                          "source_size": list(original.size), "detector_size": list(image.size),
                          "image_path": str(path.relative_to(ROOT)), "aligned_sha256": sha256(path),
                          "pixel_sha256": hashlib.sha256(np.asarray(aligned).tobytes()).hexdigest()}
            except (ValueError, OSError, np.linalg.LinAlgError) as exc:
                result["error"] = str(exc)
            json_dump(record, result)
        inventory.append({**row, **result})
        if number % 100 == 0:
            print(f"RMFRD detection {number}/{len(rows)}", flush=True)
    json_dump(FOLDER / "inventory.json", inventory)
    aligned = [r for r in inventory if r["status"] == "aligned"]
    grouped = defaultdict(list)
    for row in aligned:
        grouped[row["pixel_sha256"]].append(row)
    conflicts = {digest for digest, group in grouped.items() if len({(r["person"], r["attribute"]) for r in group}) > 1}
    json_dump(FOLDER / "duplicate_conflicts.json", [grouped[k] for k in sorted(conflicts)])
    unique, seen = [], set()
    for row in aligned:
        if row["pixel_sha256"] not in seen and row["pixel_sha256"] not in conflicts:
            unique.append(row)
            seen.add(row["pixel_sha256"])
    labels = defaultdict(set)
    for row in unique:
        labels[row["person"]].add(row["attribute"])
    retained = [r for r in unique if labels[r["person"]] == {0, 1}]
    json_dump(FOLDER / "manifest.json", retained)
    audit = {"raw_candidates": len(rows), "detection_failures": sum(r["status"] != "aligned" for r in inventory),
             "conflicting_duplicate_groups_excluded": len(conflicts), "other_exclusions": len(aligned) - len(retained),
             "images": dict(Counter(r["split"] for r in retained)),
             "identities": {s: len({r["person"] for r in retained if r["split"] == s}) for s in ["train", "validation", "test"]},
             "attribute_counts": {s: dict(Counter(r["attribute"] for r in retained if r["split"] == s)) for s in ["train", "validation", "test"]},
             "manifest_sha256": sha256(FOLDER / "manifest.json"), "label_source": "official paired-identity directory structure",
             "pixel_targets_from_real_masked_photos": False, "model_scores_computed": False,
             "pending": ["cross-source exact/perceptual-image duplicate audit", "sample-level visual label and alignment review"]}
    json_dump(FOLDER / "audit.json", audit)
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    prepare(parser.parse_args().archive)

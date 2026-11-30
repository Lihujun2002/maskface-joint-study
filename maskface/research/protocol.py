from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from maskface.common import json_dump, sha256

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
MAP_FIELDS = ["dataset", "source_id", "canonical_id", "verified", "evidence"]


def scan_folders(root):
    root = Path(root)
    if not root.is_dir():
        return {}
    groups = {}
    for folder in sorted(root.iterdir()):
        if folder.is_dir():
            images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
            if images:
                groups[folder.name] = images
    return groups


def identity_template(cfg):
    path = cfg["paths"]["identity_map"].with_name("identity_map.template.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=MAP_FIELDS)
        writer.writeheader()
        for dataset, root in [("casia", cfg["paths"]["training_root"]), ("lfw", cfg["paths"]["lfw_root"])]:
            groups = scan_folders(root)
            counts[dataset] = len(groups)
            for name in groups:
                writer.writerow({"dataset": dataset, "source_id": name,
                                 "canonical_id": f"lfw:{name}" if dataset == "lfw" else "",
                                 "verified": "yes" if dataset == "lfw" else "no",
                                 "evidence": "LFW supplied folder label; cross-dataset matching still required" if dataset == "lfw" else ""})
    print(f"模板已生成：{path}；已发现身份数：{counts}。CASIA 行仍需来自可核验资料的跨库人物对应。", flush=True)


def read_identity_map(path, groups):
    if not path.exists():
        raise FileNotFoundError("缺少 identity_map.csv。先运行 identity-template，再填入可核验的跨数据集人物对应。")
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(MAP_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"身份映射表必须包含字段：{MAP_FIELDS}")
        for row in reader:
            key = (row["dataset"].strip(), row["source_id"].strip())
            if key in mapping:
                raise ValueError(f"身份映射重复：{key}")
            mapping[key] = {field: row[field].strip() for field in MAP_FIELDS}
    missing = []
    for dataset, identities in groups.items():
        for identity in identities:
            row = mapping.get((dataset, identity))
            if not row or not row["canonical_id"] or row["verified"].lower() != "yes" or not row["evidence"]:
                missing.append(f"{dataset}/{identity}")
    if missing:
        raise ValueError(f"有 {len(missing)} 个身份缺少已核验映射/证据，例如 {missing[:5]}。目录名不同不能证明不是同一人。")
    return mapping


def split_after_exclusion(training_people, test_people, validation_fraction, seed):
    excluded = set(training_people) & set(test_people)
    candidates = sorted(set(training_people) - excluded)
    if len(candidates) < 4:
        raise ValueError("排除与 LFW 重叠的人物后，训练来源至少需要四个有效身份。")
    np.random.default_rng(seed).shuffle(candidates)
    validation_count = max(2, min(len(candidates) - 2, round(len(candidates) * validation_fraction)))
    assignments = {person: "val" if index < validation_count else "train" for index, person in enumerate(candidates)}
    return assignments, sorted(excluded)


def audit(cfg):
    groups = {"casia": scan_folders(cfg["paths"]["training_root"]), "lfw": scan_folders(cfg["paths"]["lfw_root"])}
    if not groups["casia"]:
        raise FileNotFoundError(f"缺少 CASIA-WebFace 训练图片目录：{cfg['paths']['training_root']}。不能以现有 LFW 训练图冒充独立训练来源。")
    if not groups["lfw"]:
        raise FileNotFoundError("缺少完整 LFW 测试图片目录。")
    mapping = read_identity_map(cfg["paths"]["identity_map"], groups)
    merged = defaultdict(list)
    for source_id, paths in groups["casia"].items():
        person = mapping[("casia", source_id)]["canonical_id"]
        merged[person].extend(paths)
    valid_people = {person for person, paths in merged.items() if len(paths) >= 2}
    test_people = {mapping[("lfw", name)]["canonical_id"] for name in groups["lfw"]}
    assignments, excluded = split_after_exclusion(valid_people, test_people,
                                                  cfg["validation_identity_fraction"], cfg["split_seed"])
    source_rows = []
    for dataset, identities in groups.items():
        for source_id, paths in identities.items():
            person = mapping[(dataset, source_id)]["canonical_id"]
            if dataset == "casia" and person not in assignments:
                continue
            split = "test" if dataset == "lfw" else assignments[person]
            for path in paths:
                source_rows.append({"dataset": dataset, "source_id": source_id, "person": person,
                                    "split": split, "source_path": str(path.resolve()), "filename": path.name})
    summary = {"status": "mapping_checked", "identity_map_sha256": sha256(cfg["paths"]["identity_map"]),
               "source_identity_counts": {key: len(value) for key, value in groups.items()},
               "retained_casia_identities": dict(Counter(assignments.values())),
               "lfw_identities": len(test_people), "excluded_overlap_count": len(excluded),
               "excluded_overlap_people": excluded,
               "limitation": "Checks rely on the correctness of the supplied identity mapping and evidence; this is not automatic face-identity verification."}
    cfg["paths"]["output"].mkdir(parents=True, exist_ok=True)
    json_dump(cfg["paths"]["output"] / "identity_audit.json", summary)
    print(f"身份审计：排除重叠人物 {len(excluded)} 个；CASIA 保留 {summary['retained_casia_identities']}。", flush=True)
    return source_rows, summary

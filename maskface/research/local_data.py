from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image

from maskface.common import ROOT, json_dump, sha256

from .config import data_signature


def prepare_local(cfg):
    if cfg.get("protocol") != "lfw_identity_holdout_local":
        raise ValueError("该入口仅用于明确标注的 LFW 身份隔离课程实验。")
    source = cfg["paths"]["source_manifest"]
    original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    clean = [row for row in original if row["rate"] == 0.0]
    identities = {s: {r["identity"] for r in clean if r["split"] == s} for s in ["train", "val", "test"]}
    if any(identities[a] & identities[b] for a, b in [("train", "val"), ("train", "test"), ("val", "test")]):
        raise ValueError("已有清单的身份划分存在交叉，不能复用。")
    counts = Counter((r["split"], r["identity"]) for r in clean)
    folder = cfg["paths"]["prepared"]
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rows, seen = [], set()
    for row in clean:
        if counts[(row["split"], row["identity"])] < 2:
            continue
        if row["original_id"] in seen:
            raise ValueError("清单存在重复原图，不能复用。")
        seen.add(row["original_id"])
        path = ROOT / row["path"]
        if sha256(path) != row["image_sha256"] or sha256(ROOT / row["source"]) != row["original_id"]:
            raise ValueError(f"已有图片校验失败：{path}")
        name = f"images/{row['original_id']}.png"
        with Image.open(path) as image:
            image.convert("RGB").resize((cfg["image_size"], cfg["image_size"]), Image.Resampling.BILINEAR).save(folder / name)
        rows.append({"dataset": "lfw_local_holdout", "split": row["split"], "person": row["identity"],
                     "source_id": row["identity"], "original_id": row["original_id"], "image_path": name,
                     "image_sha256": sha256(folder / name), "filename": Path(row["source"]).name,
                     "source_path": row["source"]})
    manifest = folder / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    metadata = {"protocol": cfg["protocol"], "data_signature": data_signature(cfg), "manifest_sha256": sha256(manifest),
                "source_manifest_sha256": sha256(source), "images_by_split": dict(Counter(r["split"] for r in rows)),
                "identities_by_split": {s: len({r['person'] for r in rows if r['split'] == s}) for s in identities},
                "identity_audit": {"pairwise_disjoint": True, "identity_source": "LFW supplied person labels"},
                "alignment": "reuse integrity-checked original MTCNN five-point crops, resize 160 to 112",
                "limitations": ["LFW internal identity split; not CASIA training or official LFW benchmark",
                                "Split previously used by another coursework model; exploratory rather than a new blind dataset",
                                "Synthetic occlusion only; ImageNet-pretrained frozen backbone; limited images per person"]}
    json_dump(folder / "metadata.json", metadata)
    json_dump(cfg["paths"]["output"] / "identity_audit.json", metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)

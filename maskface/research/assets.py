from __future__ import annotations

import json
import urllib.request

from maskface.common import json_dump, sha256
from maskface.download import fetch

PAIR_URL = "https://ndownloader.figshare.com/files/5976006"
PAIR_SHA256 = "ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592"
RESNET_URL = "https://download.pytorch.org/models/resnet50-11ad3fa6.pth"


def github_json(path):
    request = urllib.request.Request("https://api.github.com/repos/aqeelanwar/MaskTheFace/" + path,
                                     headers={"User-Agent": "maskface-coursework-research"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def download_assets(cfg):
    folder = cfg["paths"]["assets"]
    folder.mkdir(parents=True, exist_ok=True)
    metadata_path = folder / "sources.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        revision = metadata["masktheface_revision"]
    else:
        revision = github_json("commits/master")["sha"]
        metadata = {"masktheface_revision": revision, "templates": {}}
        json_dump(metadata_path, metadata)
    for name in cfg["mask_style_weights"]:
        url = f"https://raw.githubusercontent.com/aqeelanwar/MaskTheFace/{revision}/masks/templates/{name}.png"
        destination = folder / f"{name}.png"
        previous_hash = metadata["templates"].get(name, {}).get("sha256")
        fetch(url, destination, previous_hash)
        metadata["templates"][name] = {"url": url, "sha256": sha256(destination)}
    license_info = github_json("license")
    license_url = f"https://raw.githubusercontent.com/aqeelanwar/MaskTheFace/{revision}/{license_info['path']}"
    fetch(license_url, folder / "MaskTheFace-LICENSE.txt")
    metadata["license"] = {"source": license_url, "spdx": license_info.get("license", {}).get("spdx_id")}
    fetch(PAIR_URL, folder / "lfw_pairs.txt", PAIR_SHA256)
    fetch(RESNET_URL, cfg["paths"]["initial_weights"])
    initial_hash = sha256(cfg["paths"]["initial_weights"])
    if not initial_hash.startswith("11ad3fa6"):
        raise ValueError("ResNet50 权重与 torchvision 官方文件名的 SHA256 前缀不符。")
    metadata["lfw_pairs"] = {"url": PAIR_URL, "sha256": PAIR_SHA256}
    metadata["initial_weights"] = {"url": RESNET_URL, "sha256": initial_hash,
                                   "training_source": "ImageNet-1K; not VGGFace2/MS1M/CASIA face-ID weights"}
    metadata["generator"] = "Self-implemented crop-space alpha overlay using upstream PNG templates; not the full MaskTheFace algorithm."
    json_dump(metadata_path, metadata)
    print("四种口罩模板、来源许可、LFW 官方配对和 ResNet50 初始权重已就绪。", flush=True)


def verify_assets(cfg):
    folder = cfg["paths"]["assets"]
    metadata = json.loads((folder / "sources.json").read_text(encoding="utf-8"))
    files = [(folder / f"{name}.png", metadata["templates"][name]["sha256"])
             for name in cfg["mask_style_weights"]]
    files += [(folder / "lfw_pairs.txt", PAIR_SHA256),
              (cfg["paths"]["initial_weights"], metadata["initial_weights"]["sha256"])]
    for path, expected in files:
        if not path.exists() or sha256(path) != expected:
            raise ValueError(f"实验资源缺失或发生变化：{path}。请核对 assets 下载记录。")
    return metadata

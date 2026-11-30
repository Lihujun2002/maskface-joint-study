from __future__ import annotations

import tarfile
import time
import urllib.request
from pathlib import Path

from .common import ROOT, json_dump, sha256

WEIGHTS_URL = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"


def fetch(url, destination, expected_sha256=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not expected_sha256 or sha256(destination) == expected_sha256:
            print(f"已存在：{destination.name}", flush=True)
            return
        raise ValueError(f"已有文件校验失败，请检查后移走再重试：{destination}")
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "maskface-study/0.1 (academic local experiment)"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response:
                resumed = offset > 0 and response.status == 206
                if not resumed:
                    offset = 0
                remaining = int(response.headers.get("Content-Length", 0))
                total = offset + remaining
                current, last = offset, time.monotonic()
                with partial.open("ab" if resumed else "wb") as handle:
                    while block := response.read(1024 * 1024):
                        handle.write(block)
                        current += len(block)
                        if time.monotonic() - last > 8:
                            print(f"{destination.name}: {current / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                            last = time.monotonic()
                if remaining and current != total:
                    raise IOError(f"下载不完整：{current}/{total}")
            if expected_sha256 and sha256(partial) != expected_sha256:
                raise ValueError(f"下载校验失败：{partial}；保留文件供检查。")
            partial.replace(destination)
            return
        except ValueError:
            raise
        except (OSError, EOFError) as error:
            print(f"下载尝试 {attempt + 1}/3 失败：{error}", flush=True)
            if attempt == 2:
                raise
            time.sleep(2)


def safe_extract(archive, parent):
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle.getmembers():
            target = (parent / member.name).resolve()
            if not target.is_relative_to(parent) or not (member.isdir() or member.isfile()):
                raise ValueError(f"拒绝不安全的归档成员：{member.name}")
        handle.extractall(parent)


def download(cfg):
    # Use the version-pinned sklearn source's published SHA256, not an invented checksum.
    from sklearn.datasets._lfw import FUNNELED_ARCHIVE

    remote = FUNNELED_ARCHIVE
    archive = cfg["paths"]["raw"].parent / remote.filename
    fetch(remote.url, archive, remote.checksum)
    marker = cfg["paths"]["raw"] / ".extracted.json"
    if not marker.exists():
        print("解压 LFW 数据集……", flush=True)
        safe_extract(archive, archive.parent)
        json_dump(marker, {"archive_sha256": sha256(archive), "source": remote.url})
    fetch(WEIGHTS_URL, cfg["paths"]["weights"])
    json_dump(ROOT / "data" / "sources.json", {
        "lfw": {"url": remote.url, "sha256": sha256(archive), "checksum_verified": True,
                "reference": "https://vis-www.cs.umass.edu/lfw/", "purpose": "coursework research"},
        "facenet_weights": {"url": WEIGHTS_URL, "sha256": sha256(cfg["paths"]["weights"]),
                            "checksum_note": "下载后记录的校验值；上游未提供独立校验值。",
                            "pretraining": "VGGFace2; overlap with evaluation identities is not ruled out"},
        "real_mask_dataset": "not included; synthetic occlusion results must not be presented as real-mask validation",
    })
    print("数据与预训练权重已准备好。", flush=True)

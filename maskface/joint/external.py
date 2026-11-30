from __future__ import annotations

import json
import urllib.request
import zipfile

from maskface.common import ROOT, json_dump, sha256


def fetch_external():
    folder = ROOT / "data/joint_completion/external"
    folder.mkdir(parents=True, exist_ok=True)
    base = "https://www.kaggle.com/api/v1/datasets"
    source = "ducbvh/mfr2-data"
    archive = folder / "mfr2_mirror.zip"
    metadata_url = f"{base}/view/{source}"
    try:
        with urllib.request.urlopen(metadata_url, timeout=30) as response:
            metadata = json.load(response)
        json_dump(folder / "kaggle_metadata.json", metadata)
        print("Mirror metadata downloaded.", flush=True)
    except Exception as exc:
        json_dump(folder / "metadata_failure.json", {"url": metadata_url, "error": str(exc)})
    url = f"{base}/download/{source}"
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        request = urllib.request.Request(url, headers={"User-Agent": "A07-coursework-reproducibility/1.0"})
        with urllib.request.urlopen(request, timeout=40) as response, temporary.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("Mirror did not return a valid ZIP archive.")
        temporary.replace(archive)
    destination = folder / "mfr2"
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("ZIP contains a path outside the dataset directory.")
        zipped.extractall(destination)
        names = zipped.namelist()
    json_dump(folder / "sources.json", {
        "dataset": "MFR2 third-party public mirror; validate identity/image inventory against source publication",
        "mirror": url, "metadata": metadata_url, "archive_sha256": sha256(archive),
        "original_project": "https://github.com/aqeelanwar/MaskTheFace",
        "original_download_attempts": ["Google Drive original link timed out on 2026-11-27"],
        "archive_entries": len(names), "distribution": "Local research evaluation; raw images excluded from delivery package."
    })
    print(json.dumps({"entries": len(names), "sample": names[:25]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    fetch_external()

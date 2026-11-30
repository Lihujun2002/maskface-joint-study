"""Download the author's public identity-labelled RMFRD share, with no login.

The public extraction code is published in the original project's README.
Session cookies and temporary download signatures are never saved or logged.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import zipfile

import requests

from maskface.common import ROOT, json_dump, sha256

SOURCE = "https://pan.baidu.com/s/1XvGepj84SCA9rlVb9rGhEQ"
FOLDER = ROOT / "data/raw/rmfrd"


def fetch():
    FOLDER.mkdir(parents=True, exist_ok=True)
    archive = FOLDER / "self-built-masked-face-recognition-dataset.zip"
    if not archive.exists():
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": SOURCE})
        session.get(SOURCE, timeout=(10, 30)).raise_for_status()
        verify = session.post("https://pan.baidu.com/share/verify", params={"surl": "XvGepj84SCA9rlVb9rGhEQ"},
                              data={"pwd": "j3aq"}, timeout=(10, 30)).json()
        if verify.get("errno") != 0:
            raise RuntimeError(f"Public share verification failed with errno={verify.get('errno')}")
        page = session.get(SOURCE, timeout=(10, 30)).text
        marker = re.search(r'"file_list"\s*:', page)
        if not marker:
            raise ValueError("Author share did not expose a file list")
        files, _ = json.JSONDecoder().raw_decode(page[marker.end():].lstrip())
        matches = [f for f in files if f.get("server_filename") == archive.name]
        if len(matches) != 1:
            raise ValueError("Expected exactly one named identity-recognition archive")
        item = matches[0]
        json_dump(FOLDER / "official_file_metadata.json", {
            "source": SOURCE, "filename": item["server_filename"], "bytes": item["size"],
            "status": "official identity-recognition archive located; acquisition not yet verified",
            "browser_download_message": "Files over 50 MB require the Baidu Netdisk desktop client",
            "expected_local_path": str(archive)})
        tpl = session.get("https://pan.baidu.com/share/tplconfig", params={"surl": "1XvGepj84SCA9rlVb9rGhEQ",
                          "fields": "sign,timestamp", "channel": "chunlei", "web": 1, "app_id": 250528}, timeout=(10, 30)).json()
        if tpl.get("errno") != 0:
            raise RuntimeError("Public download configuration unavailable")
        response = session.post("https://pan.baidu.com/api/sharedownload", params={
            "sign": tpl["data"]["sign"], "timestamp": tpl["data"]["timestamp"], "channel": "chunlei", "web": 1,
            "app_id": 250528}, data={"encrypt": 0, "product": "share", "uk": "558289364", "primaryid": "121320542",
            "fid_list": json.dumps([item["fs_id"]]), "extra": json.dumps({"sekey": urllib.parse.unquote(session.cookies.get("BDCLND", ""))})},
            timeout=(10, 30)).json()
        if response.get("errno") != 0:
            raise RuntimeError(f"Anonymous official download unavailable, errno={response.get('errno')}; no login or restrictions bypassed")
        links = response.get("list", [])
        if isinstance(links, str):
            try:
                links = json.loads(links)
            except json.JSONDecodeError as exc:
                raise RuntimeError("Official endpoint did not return plain download links. The normal webpage requires the desktop client; use that client to save the named public ZIP, then rerun this command to inventory it.") from exc
        if response.get("dlink"):
            links = [{"dlink": response["dlink"]}]
        if len(links) != 1 or not links[0].get("dlink"):
            raise ValueError(f"No direct public archive link returned; response field types: {[(k, type(v).__name__) for k, v in response.items()]}")
        temporary = archive.with_suffix(".partial")
        started = time.perf_counter()
        with session.get(links[0]["dlink"], stream=True, timeout=(15, 40)) as download:
            download.raise_for_status()
            length = 0
            with temporary.open("wb") as stream:
                for chunk in download.iter_content(1024 * 1024):
                    if not length and chunk[:4] != b"PK\x03\x04":
                        raise ValueError("Download response is not a ZIP file")
                    stream.write(chunk)
                    length += len(chunk)
                    if length // (32 * 1024 * 1024) > (length - len(chunk)) // (32 * 1024 * 1024):
                        print(f"Official RMFRD {length/1e6:.0f}/{item['size']/1e6:.0f} MB, {time.perf_counter()-started:.0f}s", flush=True)
        if length != item["size"] or not zipfile.is_zipfile(temporary):
            raise ValueError("Archive size/format does not match official share metadata")
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as zipped:
        entries = [{"name": item.filename, "bytes": item.file_size} for item in zipped.infolist()]
    json_dump(FOLDER / "source.json", {"source": SOURCE,
              "source_documentation": "https://github.com/X-zhangyang/Real-World-Masked-Face-Dataset",
              "archive": archive.name, "bytes": archive.stat().st_size, "sha256": sha256(archive),
              "access": "public author's share, anonymous session, extraction code from official README",
              "entries": len(entries), "identity_audit_status": "pending; archive acquisition alone does not establish labels"})
    json_dump(FOLDER / "archive_inventory.json", entries)
    print(json.dumps({"entries": len(entries), "sample": entries[:15]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    fetch()

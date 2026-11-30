from __future__ import annotations

import zipfile

from .common import ROOT, json_dump, sha256


def package(cfg):
    required = [cfg["paths"]["weights"], cfg["paths"]["checkpoint"],
                cfg["paths"]["artifacts"] / "evaluation.json",
                cfg["paths"]["artifacts"] / "课题实验报告.html"]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"交付材料尚未齐全：{path}")
    files = []
    for directory in ["maskface", "configs", "docs", "tests", "lessons"]:
        files.extend(path for path in (ROOT / directory).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts)
    for pattern in ["*.md", "*.txt", "*.ps1", "*.cmd", "pyproject.toml", ".gitignore"]:
        files.extend(ROOT.glob(pattern))
    files.append(cfg["paths"]["weights"])
    files.extend(path for path in cfg["paths"]["artifacts"].rglob("*")
                 if path.is_file() and path.suffix.lower() in {".json", ".csv", ".pt", ".png", ".jpg", ".md", ".html", ".xml"})
    for path in [ROOT / "data" / "sources.json", cfg["paths"]["prepared"] / "dataset.json",
                 cfg["paths"]["prepared"] / "manifest.jsonl", cfg["paths"]["prepared"] / "failures.json"]:
        if path.exists():
            files.append(path)
    output = ROOT / "release" / "maskface-coursework.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(set(files)):
            archive.write(path, path.relative_to(ROOT))
    json_dump(output.with_suffix(".json"), {"file": output.name, "sha256": sha256(output),
              "bytes": output.stat().st_size, "files": len(set(files)),
              "contents": "source, locked dependencies, pretrained and trained weights, reports, metrics, public demo samples",
              "excluded": "virtual environment, download archives, full raw/prepared images, cached embeddings",
              "usage": "Install dependencies before demo. Re-run download/prepare/extract for full experiment reproduction."})
    print(f"交付包：{output}（{output.stat().st_size / 1e6:.1f} MB）", flush=True)

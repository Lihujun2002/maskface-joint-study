"""Assemble a reviewable delivery without overwriting historical experiment folders."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from maskface.common import ROOT, json_dump, sha256

from .data import FOLDER, OUTPUT, settings


def copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def samples():
    """Use the first suitable manifest identity, not scores, to select demo photos."""
    rows = json.loads((FOLDER / "fresh/manifest.json").read_text("utf-8"))
    reference = rows[0]
    same = next(r for r in rows[1:] if r["person"] == reference["person"])
    different = next(r for r in rows if r["person"] != reference["person"])
    directory = ROOT / "demo_samples"
    directory.mkdir(exist_ok=True)
    record = []
    for name, row in [("reference", reference), ("same_person", same), ("different_person", different)]:
        copy_file(ROOT / row["source"], directory / f"{name}.jpg")
        record.append({"demo_file": f"{name}.jpg", "dataset": "LFW", "person": row["person"],
                       "source": row["source"], "source_sha256": sha256(ROOT / row["source"]),
                       "purpose": "Small local coursework demonstration; chosen by manifest order, never by verification score."})
    json_dump(directory / "sources.json", record)


def assemble():
    destination = Path(settings()["delivery_directory"])
    if not (OUTPUT / "conclusions.json").exists():
        raise ValueError("Do not package unfinished experiments as final results.")
    destination.mkdir(parents=True, exist_ok=True)
    code = destination / "代码与演示"
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    for name in tracked:
        if name and (ROOT / name).is_file():
            copy_file(ROOT / name, code / name)
    # Include newly generated source files, but never environment/cache/dataset trees.
    for name in ["maskface", "configs", "tests", "docs"]:
        for path in (ROOT / name).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                copy_file(path, code / path.relative_to(ROOT))
    if (code / "README.md").exists():
        shutil.copy2(code / "README.md", code / "README_历史路线.md")
    shutil.copy2(ROOT / "docs/完整实验复现与演示.md", code / "README.md")
    for name in ["20180402-114759-vggface2.pt", "resnet50-11ad3fa6.pth"]:
        copy_file(ROOT / "models" / name, code / "models" / name)
    shutil.copytree(ROOT / "data/research/assets", code / "data/research/assets", dirs_exist_ok=True)
    samples()
    shutil.copytree(ROOT / "demo_samples", code / "demo_samples", dirs_exist_ok=True)
    # Keep every completed joint model, including optimizer checkpoints and raw scores.
    shutil.copytree(OUTPUT, code / "artifacts/joint_completion", dirs_exist_ok=True)
    results = destination / "实验结果"
    for name in ["results.csv", "summary_common_three_seeds.csv", "macro_by_seed.csv", "restoration.csv", "attributes.json",
                 "conclusions.json", "performance.csv", "boundary_analysis.json", "failure_cases.json", "data_and_environment_audit.json"]:
        copy_file(OUTPUT / name, results / "联合恢复实验" / name)
    for name in ["coverage_audit.csv", "coverage_summary.csv", "coverage_audit.json"]:
        copy_file(OUTPUT / name, results / "联合恢复实验" / name)
    if (OUTPUT / "selected_checkpoints.csv").exists():
        copy_file(OUTPUT / "selected_checkpoints.csv", results / "联合恢复实验/selected_checkpoints.csv")
    for name in ["diagnostics", "standard_lfw", "evaluation"]:
        shutil.copytree(OUTPUT / name, results / "联合恢复实验" / name, dirs_exist_ok=True)
    for source, label in [(ROOT / "artifacts/ablation_step10_final", "四模型九档"),
                          (ROOT / "artifacts/cbam_local_final", "两模型三种子"),
                          (ROOT / "artifacts/cbam_local", "CBAM失败预实验"),
                          (ROOT / "artifacts/cbam_local_stability_pilot", "梯度裁剪预实验")]:
        if not source.exists():
            continue
        for path in source.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".json", ".csv", ".log", ".md", ".png", ".jpg", ".npz"}:
                copy_file(path, results / label / path.relative_to(source))
    for name in ["training.json", "training_history.csv", "selection.json", "evaluation.json", "verification.csv",
                 "predictions.csv", "training_curve.png", "occlusion_curve.png", "failure_cases.png", "environment.json"]:
        copy_file(ROOT / "artifacts" / name, results / "早期轻量适配" / name)
    copy_file(ROOT / "artifacts/adapter.pt", code / "artifacts/adapter.pt")
    evidence = destination / "过程与依据"
    for base, subdir in [(FOLDER, "联合数据审计"), (ROOT / "data/local_cbam/prepared", "历史数据审计")]:
        for path in base.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl", ".txt"}:
                continue
            if "external" in path.relative_to(base).parts:
                continue
            copy_file(path, evidence / subdir / path.relative_to(base))
    for name in ["sources.json", "kaggle_metadata.json"]:
        copy_file(FOLDER / "external" / name, evidence / "真实数据来源" / name)
    copy_file(ROOT / "data/sources.json", evidence / "历史下载来源.json")
    copy_file(FOLDER / "nine_rate_example.png", evidence / "九档合成样例.png")
    copy_file(OUTPUT / "references_metadata.json", evidence / "文献DOI核对.json")
    for name in ["开题报告(A07).pdf", "要求图片"]:
        source = ROOT.parents[1] / name
        if source.is_dir():
            shutil.copytree(source, evidence / name, dirs_exist_ok=True)
        elif source.exists():
            copy_file(source, evidence / name)
    evidence.mkdir(parents=True, exist_ok=True)
    history = subprocess.check_output(["git", "log", "--date=iso-strict", "--format=%h %ad %s"], cwd=ROOT).decode("utf-8")
    (evidence / "真实Git提交记录.txt").write_text(history, encoding="utf-8")
    bundle = evidence / "过程记录.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True, capture_output=True)
    launcher = '''@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0代码与演示\start_joint_demo.ps1"
pause
'''
    (destination / "启动演示.cmd").write_text(launcher, encoding="utf-8", newline="\r\n")
    script = f'''param([string]$PythonPath = "")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not $PythonPath) {{
    $localInterpreter = Join-Path $PSScriptRoot '.venv\\Scripts\\python.exe'
    $originalInterpreter = '{str(ROOT / '.venv/Scripts/python.exe').replace("'", "''")}'
    if (Test-Path -LiteralPath $localInterpreter) {{ $PythonPath = $localInterpreter }}
    elseif (Test-Path -LiteralPath $originalInterpreter) {{ $PythonPath = $originalInterpreter }}
    else {{ $PythonPath = (Get-Command python -ErrorAction Stop).Source }}
}}
Write-Host '打开浏览器：http://127.0.0.1:7861；停止时按 Ctrl+C。'
& $PythonPath -m maskface.joint.demo --port 7861
if ($LASTEXITCODE -ne 0) {{ throw '演示启动失败，请按 README.md 安装依赖。' }}
'''
    (code / "start_joint_demo.ps1").write_text(script, encoding="utf-8-sig")
    (destination / "先读我.md").write_text(
        "# A07 最终交付\n\n先阅读《技术报告.pdf》和《要求核对表.md》，后者明确列出数值目标的实际达成情况。\n\n"
        "- 技术报告：技术报告.pdf、技术报告-最终版.docx、技术报告.md源稿；具体最新文件名见交付文档入口.json。\n"
        "- 若看到技术报告.docx或答辩汇报.pptx，它们是被其他程序占用后保留的早期预览，请用最终版。\n"
        "- 答辩：答辩汇报-最终版.pptx、答辩汇报.pdf、答辩讲稿.md（10分钟）；最新文件名见交付文档入口.json。\n"
        "- 演示：双击启动演示.cmd，浏览器打开 http://127.0.0.1:7861；按运行与复现说明演示5分钟。\n"
        "- 代码与演示：源码、固定配置、正式模型、依赖和实验复现入口。\n"
        "- 实验结果：早期轻量适配、失败预实验、两模型、四模型九档和新联合实验的真实记录。\n"
        "- 过程与依据：真实Git记录、原始要求、数据审计与文献核对。\n\n"
        "本机启动器优先使用交付目录的虚拟环境，其次复用原项目环境；迁移到其他电脑需按README安装。"
        "原始大型数据和冻结特征缓存未重复打包，可按登记来源重建。"
        "新联合实验保留全部模型与断点；历史实验提供原始结果和复现源码，原权重仍留在原项目。"
        "已有实验文件仍保留在原项目目录，历史上没有的Git提交未补造。\n", encoding="utf-8")
    print(f"Assembled code, models, evidence and results in {destination}", flush=True)


def manifest():
    destination = Path(settings()["delivery_directory"])
    rows = []
    for path in sorted(destination.rglob("*")):
        if not path.is_file() or path.name.startswith("~$") or path.name in {"文件校验清单.json", "交付校验结果.json"}:
            continue
        if any(p in {"__pycache__", ".cache"} for p in path.relative_to(destination).parts):
            continue
        rows.append({"path": str(path.relative_to(destination)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    json_dump(destination / "文件校验清单.json", {"files": rows, "total_bytes": sum(r["bytes"] for r in rows)})
    print(f"Hashed {len(rows)} delivery files", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["samples", "assemble", "manifest"])
    args = parser.parse_args()
    globals()[args.command]()

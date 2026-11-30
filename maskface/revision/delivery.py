"""Build reviewable submission files only from completed, sealed experiments."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import fitz
from docx import Document
from pptx import Presentation

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT, read_rows
from .document_render import build_docx, build_pdf
from .figures import build_assets
from .final_protocol import FINAL, now, read, verify_seal
from .input_audit import audit_filename
from .mixed import MixedTrainingDataset
from .presentation import build_presentation
from .report_content import content, table


def export_demo(directory, seal):
    destination = directory / "代码与演示"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "maskface", destination / "maskface", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "configs", destination / "configs", dirs_exist_ok=True)
    shutil.copytree(ROOT / "docs/third_party_licenses", destination / "docs/third_party_licenses", dirs_exist_ok=True)
    shutil.copytree(ROOT / "data/research/assets", destination / "data/research/assets", dirs_exist_ok=True)
    for name in ["requirements.txt", "requirements-delivery.txt", "requirements-research.txt", "requirements-local.lock.txt", "pyproject.toml"]:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, destination / name)
    (destination / "tests").mkdir(exist_ok=True)
    for path in (ROOT / "tests").glob("test_revision*.py"):
        shutil.copy2(path,destination / "tests" / path.name)
    shutil.copy2(ROOT / "docs/A07正式报告正文模板.md",destination / "docs/A07正式报告正文模板.md")
    shutil.copy2(ROOT / "docs/A07第三方来源与复用说明.md",destination / "docs/A07第三方来源与复用说明.md")
    target = next(r for r in seal["models"] if r["variant"] == "ART" and r["seed"] == 42)
    model = destination / "models/a07_ART_s42.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / target["checkpoint"], model)
    examples, example_audit = export_examples(destination)
    json_dump(destination / "bundle.json", {"status": "exported_from_sealed_final_model", "created_at": now(),
        "source_seal_sha256": sha256(FINAL / "sealed.json"), "source_design_sha256": sha256(FINAL / "design.json"),
        "model": {**target, "checkpoint": "models/a07_ART_s42.pt"}, "selection": "ART seed 42 fixed before final scoring",
        "examples": examples})
    json_dump(destination / "演示样例说明.json",example_audit)
    existing_python = ROOT / ".venv/Scripts/python.exe"
    launcher = ('@echo off\nchcp 65001 >nul\ncd /d "%~dp0"\n'
        'if exist ".venv\\Scripts\\python.exe" (\n  set "A07PY=.venv\\Scripts\\python.exe"\n'
        f') else if exist "{existing_python}" (\n  set "A07PY={existing_python}"\n'
        ') else (\n  echo 请先按README安装Python环境。\n  pause\n  exit /b 1\n)\n'
        'echo 浏览器访问 http://127.0.0.1:7863\n"%A07PY%" -m maskface.revision.demo --bundle bundle.json\npause\n')
    (destination / "启动身份验证.cmd").write_text(launcher, encoding="utf-8")
    (destination / "安装环境.ps1").write_text(
        "$ErrorActionPreference = 'Stop'\nSet-Location -LiteralPath $PSScriptRoot\n"
        "if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) { python -m venv .venv }\n"
        "& '.venv/Scripts/python.exe' -m pip install -r requirements.txt -r requirements-delivery.txt\n"
        "if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请核对Python版本与网络连接。' }\n",encoding="utf-8-sig")
    text = ("# A07 代码与身份验证演示\n\n"
        "本目录包含实际冻结的ART种子42模型、相同推理代码及口罩模板。模型表现以技术报告的实际结果为准。\n\n"
        "当前电脑：双击‘启动身份验证.cmd’，在浏览器打开 http://127.0.0.1:7863 。启动脚本优先使用本目录虚拟环境，"
        "否则使用原课题已有环境。\n\n其他电脑：安装Python 3.10—3.12，在本目录执行‘安装环境.ps1’，再运行启动脚本。"
        "依赖安装需要网络，模型推理在本机完成。\n\n"
        "演示顺序：上传参考原图与待验证原图；点击开始身份验证；查看固定阈值、身份结果、对齐图、恢复图、属性与耗时。"
        "合成实验对原本无遮挡的待验证照片设置0%、10%至80%；真实戴口罩照片不再加合成口罩。\n\n"
        "复现实验的固定参数、数据清单、逐轮日志、所有种子的逐对分数及统计记录见上级‘实验依据’。"
        "演示包不内置公开数据原始全集，也不将预训练FaceNet作为本模型。完整训练数据及缓存仍保存在原课题目录。\n\n"
        f"原课题目录：{ROOT}\n\n"
        "在原目录使用已有 .venv/Scripts/python.exe：\n\n"
        "```powershell\npython -m maskface.revision.formal_queue\npython -m maskface.revision.final_statistics\n"
        "python -m maskface.revision.delivery\n```\n\n"
        "formal_queue按冻结design.json复用已完成任务；更改模型或数据需要另建实验版本，不能覆盖本次测试封存记录。"
        "从零训练时应先按清单获取同版本LFW、RMFRD和模板，准备相同数据划分与共同初始化；命令参数在specification.json和design.json中完整列出。"
        "仅复制演示包并不等于已具备全部训练数据。\n")
    (destination / "README.md").write_text(text, encoding="utf-8")


def export_examples(destination):
    """Select validation examples by existing pair order, never model scores."""
    rows = [r for r in read_rows() if r["split"] == "validation"]
    pairs = json.loads((ROOT / "data/a07_revision_v1/evaluation/validation/pairs.json").read_text("utf-8"))
    examples, evidence = [], []
    for label, title in [(1,"同人"),(0,"异人")]:
        seen = set()
        for a,b,y in pairs:
            if y != label or rows[b]["person"] in seen:
                continue
            seen.add(rows[b]["person"])
            paths = []
            for role,index in [("参考",a),("待验证",b)]:
                source = ROOT / rows[index]["source"]
                relative = f"examples/{title}{len(seen):02d}_{role}{source.suffix}"
                path = destination / relative
                path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,path)
                paths.append(relative)
            examples.append([*paths,50])
            evidence.append({"files":paths,"same_person_truth":bool(label),"split":"validation", "synthetic_rate_percent":50,
                             "original_ids":[rows[a]["original_id"],rows[b]["original_id"]]})
            if len(seen)==3:
                break
    return examples, {"selection":"first three different probe identities per pair class in fixed validation pair order; no score-based filtering",
                      "expected_identity_is_not_supplied_to_model":True,"prediction_not_guaranteed_correct":True,"cases":evidence}


def export_evidence(directory, seal):
    evidence = directory / "实验依据"
    evidence.mkdir(parents=True, exist_ok=True)
    # Evidence includes all registered seed results, not only the demonstration model.
    for name in ["design.json", "sealed.json", "results.csv", "restoration.csv", "performance.csv", "attributes.json", "common_seed_summary.csv", "conclusions.json"]:
        shutil.copy2(FINAL / name, evidence / name)
    for name in ["evaluation", "pair_scores"]:
        shutil.copytree(FINAL / name, evidence / name, dirs_exist_ok=True)
    shutil.copytree(FINAL / 'recovery_per_image', evidence / 'recovery_per_image', dirs_exist_ok=True)
    for r in seal["models"]:
        folder = (ROOT / r["checkpoint"]).parent
        target = evidence / "training" / folder.name
        target.mkdir(parents=True, exist_ok=True)
        for name in ["specification.json", "history.json", "complete.json"]:
            shutil.copy2(folder / name, target / name)
        shutil.copy2(ROOT / r['checkpoint'], target / 'best.pt')
    # Include the shared inputs to training so the final comparisons can be
    # reproduced without repeating the earlier CPU preparation work.
    pending = [ROOT / r['arguments'][key] for r in seal['models'] for key in ['initial', 'restoration_initial']
               if r['arguments'].get(key)]
    seen, shared = set(), []
    while pending:
        checkpoint = pending.pop()
        if str(checkpoint) in seen:
            continue
        seen.add(str(checkpoint))
        target = evidence / 'shared_preparation' / checkpoint.parent.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(checkpoint, target / checkpoint.name)
        for name in ['specification.json', 'history.json', 'complete.json']:
            if (checkpoint.parent / name).exists():
                shutil.copy2(checkpoint.parent / name, target / name)
        shared.append({'original_path': str(checkpoint.relative_to(ROOT)),
                       'delivery_path': str((target / checkpoint.name).relative_to(directory)), 'sha256': sha256(checkpoint)})
        spec = read(checkpoint.with_name('specification.json'))
        for key in ['initial', 'restoration_initial']:
            if spec.get('arguments', {}).get(key):
                pending.append(ROOT / spec['arguments'][key])
    json_dump(evidence / '共同初始化索引.json', shared)
    audit_files = ["data/a07_revision_v1/audit.json", "data/a07_revision_v1/manifest.json",
        "data/a07_revision_real_v1/source_audit.json", "data/a07_revision_real_v1/audit.json",
        "data/a07_revision_real_v1/quality_audit.json", "data/a07_revision_real_v1/quality_audit_v2.json",
        "data/a07_revision_real_v1/manifest_audited_v2.json", "data/a07_revision_small_v3/train.json",
        "data/a07_revision_small_v3/selection.json", "configs/rmfrd_quality_decisions.json",
        "configs/rmfrd_geometry_decisions_v2.json", "artifacts/joint_completion/standard_lfw/result.json",
        "artifacts/a07_revision_v1/references_metadata_verified.json"]
    for relative in audit_files:
        target = evidence / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    args = seal['models'][0]['arguments']
    for seed in read(FINAL / 'design.json')['common_seeds']:
        audit = MixedTrainingDataset(seed).cache / audit_filename(args['epochs'], args.get('epoch_samples'))
        target = evidence / "construction_audits" / f"{audit.parent.name}.json"
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(audit,target)
    log = subprocess.run(["git","log","-12","--date=iso","--format=%h %ad %s"],cwd=ROOT,text=True,encoding="utf-8",capture_output=True,check=True).stdout
    (evidence / "Git记录.txt").write_text(log,encoding="utf-8")
    subprocess.run(["git", "bundle", "create", str(evidence / "代码历史.bundle"), "--all"],
                   cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["git", "bundle", "verify", str(evidence / "代码历史.bundle")],
                   cwd=ROOT, check=True, capture_output=True)


def validate_documents(directory, metadata):
    with fitz.open(directory/"技术报告.pdf") as pdf:
        text = "\n".join(page.get_text() for page in pdf)
        if "\ufffd" in text or "{{" in text or not all(term in text for term in ["ResNet18", "参考文献", "ArcFace"]):
            raise ValueError("PDF text integrity check failed")
        pages = len(pdf)
        previews = directory / "排版检查"
        previews.mkdir(exist_ok=True)
        for page in [0,1,len(pdf)-1]:
            pdf[page].get_pixmap(matrix=fitz.Matrix(1.2,1.2)).save(previews/f"page_{page+1:02d}.png")
    document = Document(directory/"技术报告.docx")
    body = "\n".join(p.text for p in document.paragraphs)
    if "{{" in body or len(document.inline_shapes) != 6:
        raise ValueError("Word content or figure count is incomplete")
    slides = Presentation(directory/"答辩汇报.pptx")
    if len(slides.slides) != 12 or any(not s.notes_slide.notes_text_frame.text.strip() for s in slides.slides):
        raise ValueError("Presentation is incomplete")
    return {**metadata,"pdf_pages":pages,"word_figures":len(document.inline_shapes),"ppt_slides":len(slides.slides),
            "unfilled_placeholders":False,"document_integrity_checks_passed":True,
            "visual_review_required":"Inspect exported previews and the final PDF; structural checks do not prove every page layout."}


def acceptance_note(directory,metadata):
    result=read(FINAL/"conclusions.json")
    names={"validation_mean_tar_gain_at_least_6pp":"验证八档TAR增益≥6个百分点",
           "test_mean_tar_gain_at_least_6pp":"独立测试八档TAR增益≥6个百分点",
           "attention_high_tar_gain":"CBAM高遮挡TAR提高","attention_high_eer_reduction":"CBAM高遮挡EER降低",
           "complete_high_tar_gain":"完整组高遮挡TAR提高","complete_high_eer_reduction":"完整组高遮挡EER降低",
           "attribute_identity_or_convergence_gain":"属性平均身份收益或收敛收益（描述性）","restoration_identity_gain":"恢复平均身份收益（描述性）",
           "synthetic_attribute_at_least_95pct":"合成属性准确率≥95%","real_attribute_at_least_95pct":"真实属性准确率≥95%",
           "attention_high_tar_significant":"CBAM高遮挡TAR经校正后显著","complete_high_tar_significant":"完整组高遮挡TAR经校正后显著"}
    rows=[[names.get(k,k),"达到" if passed else "未达到"] for k,passed in result["requirements"].items()]
    text=("# 交付与验收核对\n\n本目录的报告和结果来自本次冻结的ResNet18实验，不混入旧模型成绩。\n\n"
          "技术报告.docx／技术报告.pdf：正文、方法、数据、实际结果和失败分析。\n\n"
          "答辩汇报.pptx／答辩讲稿.md：12页，约10分钟。\n\n"
          "assets/occlusion_examples.png：0%至80%九档输入样例，逐图标注原图检测框内实测比例。\n\n"
          "代码与演示／启动身份验证.cmd：固定ART种子42，输入两张照片进行身份验证。\n\n"
          "实验依据：全部15次比较的训练记录、逐对分数、统计、数据清单及Git记录。\n\n"
          f"报告正文计数：{metadata['body_count_chinese_characters_and_latin_number_words']}（汉字逐字、连续英文与数字按词，参考文献另计）；"
          "参考文献24篇，其中2024—2026年8篇。\n\n"+table(["性能验收项目","实际状态"],rows)+
          "\n\n配对t推断依赖种子差值近似正态的假设，三种子无法可靠检验该假设；精确Wilcoxon结果同时保留，最小双侧p为0.25。"
          "训练种子重复不能替代更大规模的人群外部验证。\n")
    if not result["all_performance_targets_met"]:
        text += "\n仍有性能目标未达到，不能将这份交付描述为‘所有指标完全达标’。具体数值和证据见报告及实验依据。\n"
    (directory/"交付与验收核对.md").write_text(text,encoding="utf-8")


def write_checksums(destination, include_roots=None):
    destination = Path(destination)
    files = {}
    for path in destination.rglob('*'):
        relative = path.relative_to(destination)
        if include_roots is not None and relative.parts[0] not in include_roots:
            continue
        if (path.is_file() and path.name != '文件校验.json' and path.suffix != '.pyc'
                and not path.name.startswith('~$') and not {'.cache', '__pycache__'}.intersection(relative.parts)):
            files[str(relative)] = sha256(path)
    json_dump(destination / '文件校验.json', files)


def build(destination):
    seal = verify_seal()
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    # Rebuild only a dedicated staging directory. Publishing into X2 is separate.
    markdown, metadata = content()
    build_assets(destination)
    (destination/"技术报告.md").write_text(markdown,encoding="utf-8")
    build_docx(markdown,destination)
    build_pdf(markdown,destination)
    metadata.update(build_presentation(destination))
    export_demo(destination,seal)
    export_evidence(destination,seal)
    metadata = validate_documents(destination,metadata)
    acceptance_note(destination,metadata)
    metadata["created_at"] = now()
    json_dump(destination/"交付检查.json",metadata)
    write_checksums(destination)
    print(json.dumps(metadata,ensure_ascii=False,indent=2),flush=True)
    return destination


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--destination",default=str(OUTPUT/"submission_staging"))
    args=parser.parse_args()
    build(args.destination)

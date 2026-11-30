"""Build a standalone academic report from frozen results, without process history."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import fitz
import pandas as pd
from docx import Document

from maskface.common import ROOT, json_dump, sha256

from .data import OUTPUT, settings
from .documents import content, pm, table, word_report
from .pdf_report import build_pdf, fonts
from .report_figures import format_confusion_matrix


def render_source():
    _, context = content()
    values = context["values"].copy()
    values["参考文献"] = (values["参考文献"]
        .replace(" 模板版本与许可见交付来源记录。", "")
        .replace(" 本项目使用2.6.0版；预训练VGGFace2权重与复现协议另有哈希记录。", ""))
    conclusions = context["conclusions"]
    cfg = settings()
    results = pd.read_csv(OUTPUT / "results.csv")
    macro = pd.read_csv(OUTPUT / "macro_by_seed.csv")
    attributes = pd.DataFrame(json.loads((OUTPUT / "attributes.json").read_text("utf-8")))
    recovery = pd.read_csv(OUTPUT / "restoration.csv")
    recovery = recovery[(recovery.variant == "joint") & recovery.seed.isin(cfg["seeds"])].groupby("seed").mean(numeric_only=True)
    identity = pd.read_csv(OUTPUT / "diagnostics/identity_preservation.csv")
    identity = identity[identity.variant == "joint"].groupby("seed").mean(numeric_only=True)
    baseline = macro[macro.variant == "baseline"]
    joint = macro[macro.variant == "joint"]
    values["提交摘要结果"] = (
        f"完整模型在合成与真实数据上的属性准确率分别为{attributes[attributes.dataset == 'fresh'].accuracy.mean():.2%}和"
        f"{attributes[attributes.dataset == 'real'].accuracy.mean():.2%}；恢复PSNR由{recovery.input_psnr.mean():.2f}提高至"
        f"{recovery.restored_psnr.mean():.2f} dB。但八档平均TAR由{baseline.roc_tar_at_far.mean():.2%}降至"
        f"{joint.roc_tar_at_far.mean():.2%}，差值为{conclusions['difference_pp']:.2f}个百分点，未达到预设提升目标。")
    values["提交数据表"] = table(["数据子集", "身份数", "原图数", "用途"], [
        ["LFW训练集", 326, 1199, "参数优化与合成监督"],
        ["LFW验证集", 105, 400, "模型选择与阈值校准"],
        ["LFW测试集", 246, 682, "九档遮挡评价"],
        ["MFR2真实测试集", 53, 260, "真实口罩外部评价"]])
    values["提交分组表"] = table(["模型", "注意力", "恢复", "属性", "种子数"], [
        ["B：基线", "无", "无", "无", 6], ["A：注意力", "有", "无", "无", 3],
        ["R：恢复", "无", "有", "无", 3], ["AR：注意力＋恢复", "有", "有", "无", 3],
        ["J：完整联合", "有", "有", "有", 6]])
    ci = conclusions["seed_mean_difference_t_interval_95_pp"]
    values["提交主比较"] = (
        f"六种子主比较中，基线八档平均TAR为{pm(baseline.roc_tar_at_far)}%，完整模型为{pm(joint.roc_tar_at_far)}%，"
        f"成对差为{conclusions['difference_pp']:.2f}±{conclusions['difference_sd_pp']:.2f}个百分点，未达到提高6个百分点的目标。"
        f"差值的95% t区间为[{ci[0]:.2f}，{ci[1]:.2f}]个百分点，双侧精确Wilcoxon p={conclusions['exact_paired_wilcoxon_p']:.4f}，"
        "按预设检验未达到0.05显著性水平。t区间与精确检验的假设及离散分辨率不同，显著性结论以预设Wilcoxon检验为准。\n\n"
        + values["总体指标解释"] + "下表使用公共三个种子，保证五组模型可比；AUC为ROC曲线下面积。")
    rows = []
    for variant, label in [("baseline", "B"), ("attention", "A"), ("restoration", "R"),
                           ("attention_restoration", "AR"), ("joint", "J")]:
        a = macro[(macro.variant == variant) & macro.seed.isin(cfg["seeds"])]
        real = results[(results.variant == variant) & (results.dataset == "real") & results.seed.isin(cfg["seeds"])]
        rows.append([label, pm(a.roc_tar_at_far), pm(a.eer), pm(a.balanced_accuracy), pm(a.auc, 1, 3), pm(real.roc_tar_at_far)])
    values["新结果表"] = table(["模型", "合成TAR %", "合成EER %", "合成BA %", "合成AUC", "真实TAR %"], rows)
    rows = []
    for rate in cfg["rates"]:
        r = results[(results.dataset == "fresh") & (results.rate == rate)]
        b = r[r.variant == "baseline"].roc_tar_at_far.mean() * 100
        j = r[r.variant == "joint"].roc_tar_at_far.mean() * 100
        rows.append([f"{rate:.0%}", f"{b:.2f}", f"{j:.2f}", f"{j-b:+.2f}"])
    values["提交九档表"] = table(["遮挡比例", "基线B", "完整模型J", "差值/百分点"], rows)
    boundary = next(row for row in context["boundaries"] if row["variant"] == "joint")
    values["提交边界解释"] = (
        f"公共三种子曲线的最大相邻TAR下降位于{boundary['largest_decline_interval'][0]:.0%}—"
        f"{boundary['largest_decline_interval'][1]:.0%}，下降{boundary['decline_pp']:.2f}个百分点，反映初次遮挡引起的信息损失。"
        "这一描述性区间不等同于10%就无法识别，也不是全部人物的统一失效阈值。"
        "随着遮挡增大，TAR总体下降、EER上升；高遮挡条件下的相对改善仍须结合较低的绝对TAR解释。"
        "当前10%步长仅支持档间比较，不能据此给出未经测量的精确临界比例。")
    rows = []
    labels = {"joint": ("属性", "J − AR"), "restoration": ("注意力", "AR − R"), "attention": ("恢复", "AR − A")}
    for row in conclusions["secondary_tests"]:
        if row["family"] != "module_ablation":
            continue
        name, contrast = labels["joint" if row["improved"] == "joint" else row["control"]]
        rows.append([name, contrast, f"{row['difference_pp']:+.2f}±{row['difference_sd_pp']:.2f}",
                     f"{row['raw_exact_wilcoxon_p']:.2f}", f"{row['holm_adjusted_p']:.2f}"])
    values["提交消融表"] = table(["检验模块", "比较", "TAR差/百分点", "原始p", "校正p"], rows)
    high = next(r for r in conclusions["secondary_tests"] if r["family"] == "high_occlusion" and r["improved"] == "joint")
    far = results[(results.variant == "joint") & (results.dataset == "fresh")].actual_far
    values["提交高遮挡结果"] = (
        f"在50%—80%区间，完整模型相对基线的六种子TAR差为{high['difference_pp']:+.2f}±{high['difference_sd_pp']:.2f}个百分点，"
        f"原始p={high['raw_exact_wilcoxon_p']:.5f}，Holm校正后p={high['holm_adjusted_p']:.4f}，尚未确认显著增益。"
        "六种子双侧精确检验在两项校正后的最小p为0.0625，统计分辨率有限。"
        f"固定验证阈值下，完整模型各档实际FAR为{far.min():.3%}—{far.max():.3%}，存在阈值迁移偏差。")
    values["提交恢复结果"] = (
        f"公共三种子八档平均全图PSNR由输入的{recovery.input_psnr.mean():.2f} dB提高至{pm(recovery.restored_psnr,1)} dB，"
        f"SSIM由{recovery.input_ssim.mean():.3f}提高至{pm(recovery.restored_ssim,1,3)}，变化区域PSNR为{pm(recovery.restored_masked_psnr,1)} dB。"
        "像素误差和结构相似性均有所改善。\n\n"
        f"固定100图的身份诊断中，输入、恢复图及平均脸填补的平均余弦相似度分别为{identity.input_cosine.mean():.4f}、"
        f"{pm(identity.restored_cosine,1,4)}和{pm(identity.mean_fill_cosine,1,4)}。恢复图未优于遮挡输入，身份保持改善未得到支持。"
        "该结果由相同图像、编码器与三个种子计算；样例按预先固定的编号选取，注意力显示范围固定为0—2。")
    values["提交属性表"] = table(["测试数据", "普通准确率 %", "平衡准确率 %", "宏F1"], [
        [label, pm(a.accuracy), pm(a.balanced_accuracy), pm(a.macro_f1, 1, 3)]
        for name, label in [("fresh", "合成测试"), ("real", "真实MFR2")]
        for a in [attributes[attributes.dataset == name]]])
    perf = pd.read_csv(OUTPUT / "performance.csv")
    perf = perf[perf.seed.isin(cfg["seeds"])].groupby("variant").mean(numeric_only=True)
    values["提交效率结果"] = (
        f"CPU单张网络前向的中位延迟，基线约{perf.loc['baseline','median_ms']:.1f} ms，完整模型约{perf.loc['joint','median_ms']:.1f} ms；"
        f"完整模型约{perf.loc['joint','parameters']/1e6:.2f}百万参数。21次训练及周期验证合计{sum(r['seconds'] for r in context['runs'])/3600:.2f}小时。"
        "推理计时不包含人脸检测、图像读取和网页交互。额外分支增加了计算开销，其应用价值仍取决于具体指标要求及遮挡条件。")
    source = (ROOT / "docs/技术报告提交模板.md").read_text("utf-8")
    for name, value in values.items():
        source = source.replace("{{" + name + "}}", value)
    if re.search(r"\{\{.*?\}\}", source):
        raise ValueError("Unfilled submission report placeholder")
    return source.replace("−", "-")


def generate(destination):
    destination = Path(destination)
    staging = ROOT / ".cache/submission_report"
    staging.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUTPUT / "figures", staging / "figures", dirs_exist_ok=True)
    format_confusion_matrix(staging)
    source = render_source()
    from reportlab.pdfbase import pdfmetrics
    fonts()
    available = pdfmetrics.getFont("ReportSong").face.charWidths
    missing = {c for c in source if not c.isspace() and ord(c) not in available}
    if missing:
        raise ValueError(f"Report font cannot display characters: {missing}")
    body = source.split("# 参考文献")[0]
    chinese = len(re.findall(r"[\u4e00-\u9fff]", body))
    latin = len(re.findall(r"[A-Za-z0-9]+(?:[._+-][A-Za-z0-9]+)*", body))
    citations = sorted({int(n) for group in re.findall(r"\[([\d,]+)\]", body) for n in group.split(",")})
    if not 5000 <= chinese <= 8000 or not 5000 <= chinese + latin <= 8000:
        raise ValueError(f"Submission body length: Chinese={chinese}, with Latin/numeric tokens={chinese+latin}")
    if citations != list(range(1, 23)):
        raise ValueError(f"Missing citations: {citations}")
    forbidden = ["旧测试", "已有训练", "下载通道", "访问受限", "中断尝试", "旧ResNet", "交付版", "查重", "Git", "X1", "失败下载"]
    if any(term in source for term in forbidden):
        raise ValueError("Process-history text remains in submission")
    (staging / "技术报告.md").write_text(source, encoding="utf-8")
    word = word_report(source, staging, filename="技术报告.docx", subtitle="课题编号：A07")
    build_pdf(source, staging, subtitle="课题编号：A07")
    document = Document(word)
    word_text = "\n".join([p.text for p in document.paragraphs] + [c.text for t in document.tables for r in t.rows for c in r.cells])
    with fitz.open(staging / "技术报告.pdf") as pdf:
        pages = len(pdf)
        pdf_text = "\n".join(p.get_text() for p in pdf)
        assert all(p.get_text().strip() for p in pdf)
    for text in [word_text, pdf_text]:
        assert len(re.findall(r"[\u4e00-\u9fff]", text)) >= chinese
        assert not any(term in text for term in forbidden)
        for marker in ["33.81", "32.16", "19.04", "98.21", "0.0625", "参考文献"]:
            assert marker in text, marker
    assert len(document.inline_shapes) == 7 and len(document.tables) == 7
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for path in [word, staging / "技术报告.pdf"]:
        target = destination / path.name
        try:
            shutil.copy2(path, target)
        except PermissionError:
            from datetime import datetime
            target = target.with_name(f"{target.stem}-提交版-{datetime.now():%H%M%S}{target.suffix}")
            shutil.copy2(path, target)
        files.append({"path": str(target), "sha256": sha256(target), "bytes": target.stat().st_size})
    json_dump(staging / "核验记录.json", {"passed": True, "body_chinese": chinese, "body_chinese_plus_latin_tokens": chinese+latin,
              "citations": citations, "pages": pages, "figures": 7, "tables": 7,
              "scope": "Formal submission report; process history removed; frozen numerical results preserved.", "files": files})
    print(json.dumps({"body_chinese": chinese, "body_with_latin": chinese+latin, "pages": pages, "files": files}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination", default="D:/GPT Folder/X2")
    generate(parser.parse_args().destination)

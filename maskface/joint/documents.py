"""Generate the report and presentation directly from completed experiment records."""
from __future__ import annotations

import html
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from maskface.common import ROOT, json_dump

from .analysis import LABELS
from .data import OUTPUT, settings
from .evaluate import registered_runs


def read(path):
    return json.loads(Path(path).read_text("utf-8"))


def table(headers, rows):
    return "\n".join(["|" + "|".join(map(str, headers)) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
                     + ["|" + "|".join(map(str, row)) + "|" for row in rows])


def pm(values, multiplier=100, digits=2):
    values = np.asarray(values, dtype=float) * multiplier
    return f"{values.mean():.{digits}f}±{values.std(ddof=1):.{digits}f}"


def references():
    metadata = read(OUTPUT / "references_metadata.json")
    result = []
    conferences = {0, 2, 9, 12, 13, 14, 17}
    chapters = {1, 15, 16}
    for i, item in enumerate(metadata):
        authors = []
        for author in item["author"][:3]:
            initials = " ".join(x[0].upper() for x in re.findall(r"[A-Za-z]+", author.get("given", "")))
            authors.append(f"{author.get('family', '').upper()} {initials}".strip())
        names = ", ".join(authors) + (", et al" if len(item["author"]) > 3 else "")
        title = html.unescape(item["title"][0])
        year = item["published"]["date-parts"][0][0]
        container = html.unescape(item["container"][-1])
        genre = "C" if i in conferences else "M" if i in chapters else "J"
        separator = "//" if genre in {"C", "M"} else ". "
        tail = f", {item['volume']}" if item.get("volume") else ""
        if item.get("issue"):
            tail += f"({item['issue']})"
        if item.get("page"):
            tail += f": {item['page']}"
        result.append(f"[{i+1}] {names}. {title}[{genre}]{separator}{container}, {year}{tail}. DOI:{item['doi']}.")
    result.extend([
        "[20] HUANG G B, RAMESH M, BERG T, et al. Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments[R]. Amherst: University of Massachusetts, 2007. Technical Report 07-49.",
        "[21] ANWAR A, RAYCHOWDHURY A. MaskTheFace: mask templates and software repository[CP/OL]. (2020)[2026-11-27]. https://github.com/aqeelanwar/MaskTheFace. 模板版本与许可见交付来源记录。",
        "[22] ESLER T, contributors. facenet-pytorch: pretrained InceptionResnetV1 and MTCNN[CP/OL]. [2026-11-27]. https://github.com/timesler/facenet-pytorch. 本项目使用2.6.0版；预训练VGGFace2权重与复现协议另有哈希记录。"
    ])
    return "\n\n".join(result)


def content():
    cfg = settings()
    conclusions = read(OUTPUT / "conclusions.json")
    frame = pd.read_csv(OUTPUT / "results.csv")
    macro = pd.read_csv(OUTPUT / "macro_by_seed.csv")
    common = macro[macro.seed.isin(cfg["seeds"])]
    attrs = pd.DataFrame(read(OUTPUT / "attributes.json"))
    restoration = pd.read_csv(OUTPUT / "restoration.csv")
    restoration = restoration[restoration.seed.isin(cfg["seeds"])]
    identity = pd.read_csv(OUTPUT / "diagnostics/identity_preservation.csv")
    benchmark = read(OUTPUT / "standard_lfw/result.json")
    audit = read(OUTPUT / "data_and_environment_audit.json")
    coverage = read(OUTPUT / "coverage_audit.json")
    runs = [read(OUTPUT / "formal" / f"{v}_seed{s}/run.json") for v, s in registered_runs(cfg)]
    if len(runs) != 21 or not all(r["complete"] for r in runs):
        raise ValueError("Generate final documents only after all registered runs finish.")
    ci = conclusions["seed_mean_difference_t_interval_95_pp"]
    target_word = "达到" if conclusions["six_pp_target_met"] else "未达到"
    brief = (f"新测试集的六种子主比较中，基线平均TAR为{conclusions['baseline_mean_percent']:.2f}%，"
             f"联合模型为{conclusions['joint_mean_percent']:.2f}%，差值{conclusions['difference_pp']:+.2f}个百分点，"
             f"{target_word}预设六个百分点目标。")
    values = {"摘要结果": brief}
    values["数据表"] = table(["数据用途", "身份数", "原图数", "版本或条件"], [
        ["训练", 326, 1199, "九档构造；逐轮随机抽样"], ["验证", 105, 400, "九档；用于选择与校准"],
        ["旧测试（历史）", 103, 400, "保留前期结果"], ["新身份测试", 246, 682, "九档；正式模型冻结后评分"],
        ["真实MFR2外测", 53, 260, "原始真实佩戴/未佩戴图"]])
    values["数据表"] += (f"\n\n对预先固定的100张图、800个遮挡版本重建核查，缓存像素全部一致；"
                         f"目标与实测覆盖率的最大偏差为{coverage['maximum_error_pp']:.2f}个百分点，逐档统计另附。")
    real_protocol = audit["real_verification_protocol"]
    values["数据表"] += (f"真实身份验证使用同时具有佩戴和未佩戴图的{real_protocol['eligible_identities_with_both_classes']}人，"
                         f"共{real_protocol['positive_pairs']}正对和{real_protocol['negative_pairs']}负对；属性评价使用全部260张成功对齐图。")
    values["历史表"] = table(["阶段", "训练次数", "每次轮数", "结论或作用"], [
        ["早期轻量适配", 1, "实际12，最佳7", "特征适配与属性二分类"],
        ["CBAM稳定性预实验", 4, "2次12轮，2次2轮", "保留饱和失败及裁剪检查"],
        ["旧基线中断尝试", 1, "仅5轮日志", "seed3407；不计入完成训练数"],
        ["两模型正式对照", 6, 12, "2模型×3种子"], ["四模型九档消融", 12, 12, "4模型×3种子"],
        ["本轮验证试跑", 7, "6次4轮、1次16轮", "只用于训练/验证方法选择"],
        ["本轮联合正式实验", 21, 16, "5×3＋2×3；新增测试冻结后评分"]])
    values["训练设置表"] = table(["参数", "正式设置"], [
        ["输入与冻结前段", "112对齐图→160主干输入；896×8×8 FP16缓存"],
        ["优化器/批量/轮数", "AdamW / 16 / 16"], ["学习率/权重衰减/梯度裁剪", "0.0001 / 0.0001 / 1.0"],
        ["验证轮次", "0、4、8、12、16"],
        ["身份一致性/ArcFace权重", "1.0 / 0.002"], ["像素/区域/空间恢复权重", "1.0 / 0.2 / 0.2"],
        ["属性损失权重", "0.2；干净/遮挡类别等权"], ["ArcFace尺度/间隔", "32 / 0.3"],
        ["可训练/冻结部分", "新增适配、注意力、恢复、属性、ArcFace头 / 预训练主干"]])
    chosen = [read(OUTPUT / "evaluation" / f"{v}_seed{s}.json") for v, s in registered_runs(cfg)]
    initial_count = sum(row["epoch"] == 0 for row in chosen)
    initial_by_variant = [f"{LABELS[variant]}{sum(row['epoch'] == 0 for row in chosen if row['variant'] == variant)}个"
                          for variant in cfg["variants"]]
    values["模型选择说明"] = (f"二十一次训练均实际完成十六轮；最终有{initial_count}个验证选择停留在第0轮，分别为"
                             + "、".join(initial_by_variant) + "。第0轮是未更新新增参数的初始模型，不能把它说成训练带来的提升。"
                             "保留初始候选可防止以训练退化后的模型作为弱基线；完整选中轮次与耗时另附CSV。")
    baseline = macro[macro.variant == "baseline"]
    joint = macro[macro.variant == "joint"]
    values["主比较"] = (brief + f"基线与联合模型的种子均值±标准差分别为{pm(baseline.roc_tar_at_far)}%、"
        f"{pm(joint.roc_tar_at_far)}%。配对差的标准差为{conclusions['difference_sd_pp']:.2f}个百分点，"
        f"95%种子均值差区间为[{ci[0]:.2f}, {ci[1]:.2f}]个百分点，精确Wilcoxon p={conclusions['exact_paired_wilcoxon_p']:.4f}。"
        + ("在预设0.05水平下存在统计差异。" if conclusions["exact_paired_wilcoxon_p"] < .05 else "在预设0.05水平下未获得统计显著差异。")
        + "t区间与精确检验的假设和离散分辨率不同，显著性判断始终采用预先指定的Wilcoxon结果。"
        + "统计显著与达到六个百分点是两个不同条件。")
    values["总体指标解释"] = (f"六种子平均EER由{100*baseline.eer.mean():.2f}%变为{100*joint.eer.mean():.2f}%，"
        f"平衡准确率由{100*baseline.balanced_accuracy.mean():.2f}%变为{100*joint.balanced_accuracy.mean():.2f}%。"
        "EER关注误接受与误拒的平衡处，低FAR的TAR关注异人分数高端尾部；两者不能互相替代。")
    values["主比较"] += "\n\n" + values["总体指标解释"] + "下表仅使用五组共有的三个种子，以保持消融可比。"
    rows = []
    for variant in cfg["variants"]:
        a = common[common.variant == variant]
        real = frame[(frame.variant == variant) & (frame.dataset == "real") & frame.seed.isin(cfg["seeds"])]
        rows.append([LABELS[variant], pm(a.roc_tar_at_far), pm(a.eer), pm(a.balanced_accuracy), pm(real.roc_tar_at_far)])
    values["新结果表"] = table(["模型", "合成TAR %", "合成EER %", "合成BA %", "真实TAR %"], rows)
    pivot = common.pivot(index="seed", columns="variant", values="roc_tar_at_far")
    secondary = {"属性": (pivot.joint - pivot.attention_restoration) * 100,
                 "注意力": (pivot.attention_restoration - pivot.restoration) * 100,
                 "恢复": (pivot.attention_restoration - pivot.attention) * 100}
    high = frame[(frame.dataset == "fresh") & (frame.rate >= .5) & frame.variant.isin(["baseline", "joint"])]
    high = high.groupby(["variant", "seed"]).roc_tar_at_far.mean().unstack("variant")
    high_gain = float((high.joint - high.baseline).mean() * 100)
    high_test = next(row for row in conclusions["secondary_tests"]
                     if row["family"] == "high_occlusion" and row["improved"] == "joint")
    values["消融解释"] = ("按成对种子比较，增加属性、增加注意力、增加恢复的平均TAR变化分别为"
        + "、".join(f"{secondary[name].mean():+.2f}个百分点" for name in ["属性", "注意力", "恢复"])
        + "。这些差异对应三个不同的模块移除对照，不能相加得到总提升。"
        + ("属性任务在当前三种子比较中带来正向平均识别收益，但样本数仍小。" if secondary["属性"].mean() > 0 else
           "属性任务在当前三种子比较中没有带来正向平均识别收益；属性分类本身的高准确率不能证明辅助任务有效。")
        + "曲线中的阴影表示种子标准差，同一模型跨遮挡档属于重复测量。"
        + f"在50%—80%高遮挡区间，联合模型相对基线的六种子平均TAR差为{high_gain:+.2f}个百分点，"
          f"双侧精确检验原始p={high_test['raw_exact_wilcoxon_p']:.4f}，族内Holm校正p={high_test['holm_adjusted_p']:.4f}，"
        + ("支持该区间存在显著正向增益。" if high_test["significant_improvement"] else "未证实该区间存在显著正向增益。")
        + "三项模块消融均使用三个成对种子，双侧精确检验最小p为0.25；完整原始与校正p值见实验结果。"
        + "六种子高遮挡检验经两项Holm校正后的最小p为0.0625，当前统计分辨率不足以确认该项显著性；不显著不等同于没有作用。"
        + f"联合模型在合成测试的固定验证阈值下，实际FAR范围为{100*frame[(frame.variant=='joint') & (frame.dataset=='fresh')].actual_far.min():.3f}%—"
          f"{100*frame[(frame.variant=='joint') & (frame.dataset=='fresh')].actual_far.max():.3f}%，因此不能把固定阈值的TAR一律称作FAR恰好为0.001。")
    rec = restoration[restoration.variant == "joint"].groupby("seed").mean(numeric_only=True)
    ident = identity[identity.variant == "joint"].groupby("seed").mean(numeric_only=True)
    values["恢复解释"] = (f"联合模型八遮挡档等权平均全图PSNR为{pm(rec.restored_psnr,1)} dB，输入为{rec.input_psnr.mean():.2f} dB；"
        f"恢复SSIM为{pm(rec.restored_ssim,1,3)}，输入为{rec.input_ssim.mean():.3f}。变化区域PSNR为{pm(rec.restored_masked_psnr,1)} dB。"
        f"在预先固定的100图身份保持诊断中，输入、恢复图、平均脸填补的平均余弦相似度分别为"
        f"{ident.input_cosine.mean():.4f}、{pm(ident.restored_cosine,1,4)}、{pm(ident.mean_fill_cosine,1,4)}。"
        + ("恢复后同源身份相似度高于输入。" if ident.restored_cosine.mean() > ident.input_cosine.mean() else
           "恢复后同源身份相似度未高于输入，说明像素改善尚不能转换成身份恢复证据。")
        + "这里的身份诊断使用三个种子、同一批图像和同一冻结编码器，固定样例不按视觉好坏筛选。"
        + "空间注意力使用固定0—2色标，权重接近1时颜色相近，不对每张图单独拉伸色标制造明显热点。")
    values["恢复简表"] = (f"PSNR：{rec.input_psnr.mean():.2f} → {rec.restored_psnr.mean():.2f} dB\n"
                         f"SSIM：{rec.input_ssim.mean():.3f} → {rec.restored_ssim.mean():.3f}\n"
                         f"身份相似度：{ident.input_cosine.mean():.4f} → {ident.restored_cosine.mean():.4f}\n"
                         + ("身份相似度也有改善" if ident.restored_cosine.mean() > ident.input_cosine.mean() else "像素改善，身份保持尚未改善")
                         + "\n生成图像 ≠ 真实面部细节")
    attr_text = []
    for name, label in [("fresh", "合成测试"), ("real", "真实外测")]:
        a = attrs[attrs.dataset == name]
        meets = a.accuracy.mean() >= .95 and a.balanced_accuracy.mean() >= .95
        attr_text.append(f"{label}六种子的属性普通准确率为{pm(a.accuracy)}%，平衡准确率为{pm(a.balanced_accuracy)}%，"
                         f"宏F1为{pm(a.macro_f1,1,3)}，{'达到' if meets else '未达到'}普通与平衡准确率均95%的检查条件。")
    values["属性解释"] = "".join(attr_text) + "混淆矩阵给出种子42的实际计数，图中按真实类别归一化着色，完整六种子矩阵另附。"
    boundaries = read(OUTPUT / "boundary_analysis.json")
    item = next(x for x in boundaries if x["variant"] == "joint")
    values["边界解释"] = (f"联合模型三种子均值曲线的最大相邻TAR下降位于{item['largest_decline_interval'][0]:.0%}—"
        f"{item['largest_decline_interval'][1]:.0%}，下降{item['decline_pp']:.2f}个百分点。各种子区间计数为"
        + "、".join(f"{k}：{v}次" for k, v in item["seed_interval_counts"].items())
        + "。该区间是当前测试协议下的描述性最陡下降段，不是所有人脸的统一失效阈值。实验步长为10%，不能推断精确55%等未实测数值。")
    if item["largest_decline_interval"][0] == 0:
        values["边界解释"] += "0%—10%表示从无遮挡进入遮挡的首段损失，不等同于10%就无法识别。"
    perf = pd.read_csv(OUTPUT / "performance.csv")
    perf = perf[perf.seed.isin(cfg["seeds"])].groupby("variant").mean(numeric_only=True)
    values["效率解释"] = (f"CPU单张网络前向的中位延迟，直接输入约{perf.loc['baseline','median_ms']:.1f} ms，"
        f"联合模型约{perf.loc['joint','median_ms']:.1f} ms；联合模型约{perf.loc['joint','parameters']/1e6:.2f}百万参数。"
        f"二十一次正式训练累计记录{sum(r['seconds'] for r in runs)/3600:.2f}小时，包含周期验证，不含此前数据下载和缓存构建。"
        "延迟测量排除检测、读盘和网页操作，不能直接当成端到端帧率。辅助任务的开销是否值得，需结合上文实际识别差异判断。")
    attr_synthetic_met = bool(attrs[attrs.dataset == "fresh"].accuracy.mean() >= .95 and attrs[attrs.dataset == "fresh"].balanced_accuracy.mean() >= .95)
    attr_real_met = bool(attrs[attrs.dataset == "real"].accuracy.mean() >= .95 and attrs[attrs.dataset == "real"].balanced_accuracy.mean() >= .95)
    demo_record = Path(cfg["delivery_directory"]) / "过程与依据/演示实测/演示API核验.json"
    delivery_record = Path(cfg["delivery_directory"]) / "交付校验结果.json"
    delivery_checked = (demo_record.exists() and read(demo_record).get("passed", False)
                        and delivery_record.exists() and read(delivery_record).get("passed", False))
    checks = [
        ["公开基线复现±2个百分点", "完成", "99.28% vs 99.65%；差−0.37个百分点"],
        ["真实＋合成数据，合成≥60%", "完成", f"新研究数据构造占比{audit['constructed_synthetic_fraction_new_train_val_test_and_real']:.2%}；真实数据用于外测"],
        ["恢复实现与量化评价", "完成", "像素/空间恢复；PSNR、SSIM、身份保持及平均脸对照"],
        ["至少三组消融与三个种子", "完成", "五模型公共三种子；主比较六种子；21次正式训练"],
        ["0%及10%—80%，步长10%", "完成", "九档曲线、逐档数据、下降区间"],
        ["识别提升≥6个百分点", "达到" if conclusions["six_pp_target_met"] else "未达到", f"六种子主比较{conclusions['difference_pp']:+.2f}个百分点"],
        ["50%以上遮挡的显著增益", "达到" if high_test["significant_improvement"] else "未证实",
         f"50%—80%平均TAR差{high_gain:+.2f}个百分点；Holm校正p={high_test['holm_adjusted_p']:.4f}"],
        ["属性准确率≥95%", "部分达到" if attr_synthetic_met != attr_real_met else "达到" if attr_synthetic_met else "未达到",
         f"合成：{'达到' if attr_synthetic_met else '未达到'}；真实：{'达到' if attr_real_met else '未达到'}"],
        ["属性任务带来识别收益", "存在描述性收益" if secondary["属性"].mean() > 0 else "未证实",
         f"公共三种子TAR差{secondary['属性'].mean():+.2f}个百分点；不夸大显著性"],
        ["多指标、统计检验、失败分析", "完成", "TAR/EER/AUC/BA，六种子精确检验，失败配对"],
        ["报告、文献、PPT、演示、代码", "已完成并验收" if delivery_checked else "已生成，另做文件验收",
         "源稿与可编辑文件；22文献、8篇2024—2026年文献；验收结果与演示实测记录另附"],
        ["全过程Git与课程审批", "本轮已有真实记录；历史过程不能补造", "无虚构历史提交；教师评审、查重、分工由实际课程流程确认"]
    ]
    values["要求结论"] = ("要求核对表区分了已执行工作与效果验收。" + brief
        + f"属性目标在合成测试{'达到' if attr_synthetic_met else '未达到'}，在真实外测{'达到' if attr_real_met else '未达到'}。"
        "这些差异决定本报告不能笼统宣称全部性能目标均已实现。课程通用要求明确允许经过分析的负结果，本文据实提交证据和未达项。")
    values["参考文献"] = references()
    template = (ROOT / "docs/报告正文模板.md").read_text("utf-8")
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    if re.search(r"\{\{.+?\}\}", template):
        raise ValueError("Unfilled report placeholder.")
    context = {"conclusions": conclusions, "checks": checks, "secondary": {k: v.mean() for k, v in secondary.items()},
               "attr_synthetic_met": attr_synthetic_met, "attr_real_met": attr_real_met, "brief": brief,
               "attribute_mean_percent": (attrs.groupby("dataset").accuracy.mean() * 100).to_dict(),
               "benchmark": benchmark, "runs": runs, "boundaries": boundaries, "values": values}
    return template, context


def set_font(style, font, size):
    style.font.name = font
    style.font.size = Pt(size)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), font)


def word_report(markdown, destination, filename="技术报告-最终版.docx", subtitle="A07 · 完整实验与交付版"):
    doc = Document()
    section = doc.sections[0]
    section.page_height, section.page_width = Cm(29.7), Cm(21)
    section.top_margin, section.bottom_margin = Cm(2.3), Cm(2.1)
    section.left_margin, section.right_margin = Cm(2.5), Cm(2.2)
    set_font(doc.styles["Normal"], "宋体", 11)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.35
    doc.styles["Normal"].paragraph_format.space_after = Pt(5)
    for name, size in [("Title", 22), ("Heading 1", 15), ("Heading 2", 12.5)]:
        set_font(doc.styles[name], "黑体", size)
        doc.styles[name].font.color.rgb = RGBColor.from_string("193B50")
    title = doc.add_paragraph("《模式识别技术》课程技术报告", "Subtitle")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph("口罩遮挡条件下的人脸识别\n与恢复联合方法研究", "Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(subtitle)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for _ in range(3):
        doc.add_paragraph()
    for text in ["丁涛　12026215136", "李虎军　12026215144", "周国勇　12026215222", "2026年11月27日"]:
        p = doc.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    header = section.header.paragraphs[0]
    header.text = "A07　口罩遮挡条件下的人脸识别与恢复联合方法研究"
    header.style = doc.styles["Caption"]
    section.different_first_page_header_footer = True
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line:
            index += 1
            continue
        if line.startswith("|"):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                parts = [x.strip() for x in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-:]+", x) for x in parts):
                    block.append(parts)
                index += 1
            t = doc.add_table(rows=len(block), cols=len(block[0]))
            t.style = "Light Shading Accent 1"
            t.autofit = True
            for r, values in enumerate(block):
                for c, text in enumerate(values):
                    cell = t.cell(r, c)
                    cell.text = text
                    for p in cell.paragraphs:
                        p.paragraph_format.space_after = Pt(3)
                        p.paragraph_format.line_spacing = 1.1
                        for run in p.runs:
                            run.font.size = Pt(9)
                    if r == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
                row_properties = t.rows[r]._tr.get_or_add_trPr()
                row_properties.append(OxmlElement("w:cantSplit"))
            t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            doc.add_paragraph()
            continue
        image_match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
        if image_match:
            path = destination / image_match.group(2)
            if path.exists():
                from PIL import Image
                with Image.open(path) as img:
                    ratio = img.height / img.width
                width = min(16, 19 / ratio)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(str(path), width=Cm(width))
                p = doc.add_paragraph(image_match.group(1), "Caption")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"表\d+\s", line):
            p = doc.add_paragraph(line, "Caption")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
        elif line.startswith("## "):
            doc.add_heading(line[3:], 2)
        elif line.startswith("# "):
            doc.add_heading(line[2:], 1)
        else:
            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if not line.startswith("[") and not line.startswith("关键词"):
                p.paragraph_format.first_line_indent = Cm(.74)
            if line.startswith("["):
                p.paragraph_format.line_spacing = 1.05
                for run in p.runs:
                    run.font.size = Pt(9)
        index += 1
    path = destination / filename
    if path.exists():
        try:
            doc.save(path)
        except PermissionError:
            from datetime import datetime
            path = path.with_name(f"{path.stem}-{datetime.now():%H%M%S}{path.suffix}")
            doc.save(path)
    else:
        doc.save(path)
    return path


def generate():
    destination = Path(settings()["delivery_directory"])
    destination.mkdir(parents=True, exist_ok=True)
    markdown, context = content()
    shutil.copytree(OUTPUT / "figures", destination / "figures", dirs_exist_ok=True)
    from .report_figures import format_confusion_matrix
    format_confusion_matrix(destination)
    (destination / "技术报告.md").write_text(markdown, encoding="utf-8")
    document_path = word_report(markdown, destination)
    from .pdf_report import build_pdf
    build_pdf(markdown, destination)
    checks = "# 课题要求核对表\n\n以实际实验结果为准，完成实验不等于所有性能目标均达到。\n\n"
    checks += table(["要求", "状态", "依据与限制"], context["checks"])
    (destination / "要求核对表.md").write_text(checks + "\n", encoding="utf-8")
    rows = training_inventory()
    record_roots = {
        "artifacts/cbam_local/": "实验结果/CBAM失败预实验/",
        "artifacts/cbam_local_stability_pilot/": "实验结果/梯度裁剪预实验/",
        "artifacts/cbam_local_final/": "实验结果/两模型三种子/",
        "artifacts/ablation_step10_final/": "实验结果/四模型九档/",
        "artifacts/joint_completion/": "代码与演示/artifacts/joint_completion/"}
    for row in rows:
        source = row["record"].replace("\\", "/")
        row["delivered_record"] = "实验结果/早期轻量适配/training.json" if source == "artifacts/training.json" else next(
            target + source[len(prefix):] for prefix, target in record_roots.items() if source.startswith(prefix))
    pd.DataFrame(rows).to_csv(destination / "全部训练记录索引.csv", index=False, encoding="utf-8-sig")
    complete_count = sum(bool(r["complete"]) for r in rows)
    status = ("# 课题完成情况与下一步\n\n"
              f"已核查{len(rows)}条训练或试跑记录，其中{complete_count}条完整，1条旧基线仅有5轮日志。"
              "旧中断尝试保留为过程记录，后续稳定版本已经有完整基线训练。\n\n"
              "已完成：早期LFW轻量适配、两模型6次训练、四模型九档12次训练；新增恢复与属性联合21次正式训练，"
              "并完成独立新身份测试、真实MFR2外测、三类模块消融、六种子主比较、像素与身份保持评价。\n\n"
              + context["brief"] + "\n\n"
              + f"属性95%目标：合成测试{'达到' if context['attr_synthetic_met'] else '未达到'}，"
                f"真实外测{'达到' if context['attr_real_met'] else '未达到'}。"
              "属性任务是否改善识别、各项指标和限制，见《要求核对表.md》。恢复功能已经实现，不能将生成图当作真实长相。\n\n"
              "接下来用于提交：通读技术报告，按讲稿练习10分钟汇报，按运行说明完成5分钟演示；"
              "按实际情况确认成员分工、查重及教师审核。已有技术材料和代码均在本目录。\n\n"
              "如继续提升性能：优先增加身份互斥的真实口罩训练数据，保留新的外部测试身份；"
              "增加恢复图重新编码的对照与身份保持约束，再在固定预算下复验。"
              "当前负结果已保留，不需要为获得好看成绩改写本轮测试集或删除失败试验。\n")
    (destination / "课题完成情况与下一步.md").write_text(status, encoding="utf-8")
    shutil.copy2(ROOT / "docs/完整实验复现与演示.md", destination / "运行与复现说明.md")
    shutil.copy2(ROOT / "docs/训练与消融简明说明.md", destination / "训练与消融简明说明.md")
    body = markdown.split("# 参考文献")[0]
    count = len(re.findall(r"[\u4e00-\u9fff]", body))
    latin_words = len(re.findall(r"[A-Za-z0-9]+(?:[._+-][A-Za-z0-9]+)*", body))
    cited = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", body)))
    if not 5000 <= count <= 8000 or cited != list(range(1, 23)):
        raise ValueError(f"Report length or citations need review: Chinese={count}, cited={cited}")
    json_dump(destination / "报告字数与引用核对.json", {"body_chinese_characters_including_tables": count,
              "body_chinese_characters_plus_latin_numeric_tokens": count + latin_words,
              "nonspace_characters_including_latin_and_punctuation": len(re.sub(r"\s", "", body)),
              "counting_scope": "Abstract through conclusion including tables; excludes cover and bibliography. Chinese characters and Latin/numeric tokens counted separately. These are explicit script counts, not claimed to be Microsoft Word statistics.",
              "references": 22, "recent_2024_2026": 8, "cited_reference_numbers": cited})
    from .presentation import generate_slides
    presentation_path = generate_slides(destination, context)
    json_dump(destination / "交付文档入口.json", {
        "word_report": document_path.name, "pdf_report": "技术报告.pdf", "report_source": "技术报告.md",
        "presentation": presentation_path.name, "presentation_pdf": "答辩汇报.pdf",
        "note": "技术报告.docx与答辩汇报.pptx若存在，是较早生成且被其他程序占用的预览文件，已保留。请使用这里登记的最终版。"})
    print(f"Generated report, checklist and presentation in {destination}", flush=True)


def training_inventory():
    early = read(ROOT / "artifacts/training.json")
    rows = [{"stage": "早期轻量适配", "variant": "MaskAdapter", "seed": early["seed"], "complete": True,
             "epochs_logged": early["epochs_run"], "seconds": early["seconds"], "record": "artifacts/training.json"}]
    stages = [(ROOT / "artifacts/cbam_local", "旧稳定性尝试"),
              (ROOT / "artifacts/cbam_local_stability_pilot", "裁剪稳定性预实验"),
              (ROOT / "artifacts/cbam_local_final", "两模型三种子"),
              (ROOT / "artifacts/ablation_step10_final", "四模型九档")]
    stages += [(p, f"本轮验证试跑/{p.name}") for p in sorted(OUTPUT.glob("pilot*")) if p.is_dir()]
    stages += [(OUTPUT / "formal", "联合恢复正式实验")]
    for folder, label in stages:
        for history_path in sorted(folder.glob("*/history.json")):
            history = read(history_path)
            record_path = history_path.parent / "run.json"
            record = read(record_path) if record_path.exists() else {}
            variant, seed = history_path.parent.name.rsplit("_seed", 1)
            rows.append({"stage": label, "variant": variant, "seed": int(seed), "complete": record.get("complete", False),
                         "epochs_logged": len(history), "seconds": record.get("seconds", record.get("session_seconds")),
                         "record": str((record_path if record_path.exists() else history_path).relative_to(ROOT))})
    return rows


if __name__ == "__main__":
    generate()

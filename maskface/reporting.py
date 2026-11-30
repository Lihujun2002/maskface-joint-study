from __future__ import annotations

import base64
import csv
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

from .common import ROOT, json_dump, json_load, sha256
from .data import read_manifest


def report(cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from markdown_it import MarkdownIt
    from PIL import Image

    folder = cfg["paths"]["artifacts"]
    evaluation = json_load(folder / "evaluation.json")
    dataset = json_load(cfg["paths"]["prepared"] / "dataset.json")
    records, manifest = read_manifest(cfg)
    selection = evaluation["selection"]
    if selection["manifest_sha256"] != sha256(manifest) or selection["checkpoint_sha256"] != sha256(cfg["paths"]["checkpoint"]):
        raise ValueError("评估结果与当前数据或模型不匹配，请重新 evaluate。")
    rows = evaluation["verification"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for name, label, color in [("baseline", "Pretrained baseline", "#47617d"), ("adapted", "Lightweight adaptation", "#0f8e8c")]:
        subset = [row for row in rows if row["model"] == name]
        x = [row["occlusion_rate"] * 100 for row in subset]
        for axis, metric in zip(axes, ["accuracy", "eer"]):
            axis.plot(x, [row[metric] * 100 for row in subset], "o-", label=label, color=color)
            axis.grid(alpha=0.2)
            axis.set_xlabel("Synthetic occlusion / aligned crop (%)")
            axis.set_ylabel("Verification accuracy (%)" if metric == "accuracy" else "EER (%)")
            axis.set_xticks(x)
            axis.legend(fontsize=8)
    figure.suptitle("Identity-disjoint local test; single seed; synthetic masks")
    figure.savefig(folder / "occlusion_curve.png", dpi=170)
    plt.close(figure)
    with (folder / "training_history.csv").open(encoding="utf-8-sig") as handle:
        history = list(csv.DictReader(handle))
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label in [("train_loss", "Training"), ("val_loss", "Validation")]:
        axis.plot([int(r["epoch"]) for r in history], [float(r[key]) for r in history], label=label)
    axis.set(xlabel="Epoch", ylabel="Combined loss", title="Lightweight adapter training")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(folder / "training_curve.png", dpi=150)
    plt.close(figure)

    example_ids = []
    for row in records:
        if row["split"] == "test" and row["original_id"] not in example_ids:
            example_ids.append(row["original_id"])
        if len(example_ids) == 3:
            break
    rates = [0.0] + cfg["mask_rates"]
    figure, axes = plt.subplots(len(example_ids), len(rates), figsize=(8, 6), squeeze=False, constrained_layout=True)
    for i, original in enumerate(example_ids):
        for j, rate in enumerate(rates):
            row = next(r for r in records if r["original_id"] == original and r["rate"] == rate)
            axes[i, j].imshow(Image.open(ROOT / row["path"]))
            axes[i, j].set_title(f"{row['actual_rate']:.1%} coverage", fontsize=9)
            axes[i, j].axis("off")
    figure.savefig(folder / "occlusion_examples.png", dpi=150)
    plt.close(figure)

    with (folder / "predictions.csv").open(encoding="utf-8-sig") as handle:
        predictions = list(csv.DictReader(handle))
    failures = [row for row in predictions if row["model"] == selection["selected"] and row["correct"] == "False"][:6]
    if failures:
        figure, axes = plt.subplots(len(failures), 2, figsize=(5, len(failures) * 2.0), squeeze=False, constrained_layout=True)
        for i, row in enumerate(failures):
            for j, column in enumerate(["reference", "probe"]):
                axes[i, j].imshow(Image.open(ROOT / row[column]))
                axes[i, j].axis("off")
            axes[i, 0].set_title("Reference", fontsize=9)
            axes[i, 1].set_title(f"True same: {row['label']}; score {float(row['score']):.3f}\nOcclusion {float(row['rate']):.0%}", fontsize=9)
        figure.savefig(folder / "failure_cases.png", dpi=120)
        plt.close(figure)

    # Demonstration samples are public dataset images, not invented real-mask evidence.
    clean_test = [row for row in records if row["split"] == "test" and row["rate"] == 0]
    first = clean_test[0]
    second = next(row for row in clean_test if row["identity"] == first["identity"] and row["original_id"] != first["original_id"])
    different = next(row for row in clean_test if row["identity"] != first["identity"])
    masked = next(row for row in records if row["original_id"] == second["original_id"] and row["rate"] == cfg["mask_rates"][0])
    samples = folder / "demo_samples"
    samples.mkdir(exist_ok=True)
    for filename, row, key in [("reference.jpg", first, "source"), ("same_person.jpg", second, "source"),
                                ("different_person.jpg", different, "source"), ("synthetic_mask.png", masked, "path")]:
        shutil.copyfile(ROOT / row[key], samples / filename)
    masked_50 = next((r for r in records if r["original_id"] == second["original_id"] and r["rate"] == 0.5), None)
    if masked_50:
        shutil.copyfile(ROOT / masked_50["path"], samples / "synthetic_mask_50.png")
    working_path = samples / "working_example.json"
    if working_path.exists():
        working = json_load(working_path)
        if (ROOT / working["reference_source"]).exists() and (ROOT / working["mask_source"]).exists():
            shutil.copyfile(ROOT / working["reference_source"], samples / "working_reference.jpg")
            shutil.copyfile(ROOT / working["mask_source"], samples / "working_mask.png")
    json_dump(samples / "说明.json", {"reference.jpg": first["identity"], "same_person.jpg": second["identity"],
                                      "different_person.jpg": different["identity"],
                                      "synthetic_mask.png": "same_person 的另一种表示；合成口罩，不是真实佩戴照片"})

    mask = evaluation["mask_classification"]
    training = json_load(folder / "training.json")
    extraction = json_load(folder / "extraction.json")
    date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    val_baseline = selection["validation"]["baseline"]["balanced_accuracy"]
    val_adapted = selection["validation"]["adapted"]["balanced_accuracy"]
    delta = (val_adapted - val_baseline) * 100
    chosen = "轻量遮挡修正方法" if selection["selected"] == "adapted" else "预训练基础方法"
    lines = ["# 口罩遮挡下的人脸身份验证与轻量适配研究", "", f"实验报告初稿｜生成于 {date}（北京时间）", "",
             "## 摘要", "",
             "本课题研究未遮挡参考照片与另一张口罩遮挡照片之间的身份验证。使用公开 LFW 人脸数据构造可控合成遮挡，"
             "冻结 VGGFace2 预训练的 InceptionResnetV1，通过小型残差适配模块修正特征，并训练口罩状态分类头。"
             "实验按人物划分本项目的训练、验证和测试集，基础方法与改进方法使用相同测试配对。",
             f"验证集平衡准确率变化为 {delta:+.2f} 个百分点，因此演示默认选择**{chosen}**。"
             "以下数据来自实际运行，不代表真实口罩场景的部署性能。", "",
             "## 1. 问题与方法", "",
             "系统首先检测并对齐人脸，然后提取 512 维归一化特征。基础方法直接比较两张人脸的余弦相似度。"
             "改进方法使用 512→128→512 的残差模块，口罩分类头的输出控制修正幅度。"
             "训练时以同一原图的无遮挡特征为固定目标，最小化余弦距离与 0.1 倍口罩二分类损失。"
             "这属于特征适配，不生成被遮住的人脸，也未实现 CBAM、ArcFace 训练或生成式人脸恢复。", "",
             "## 2. 数据与实验协议", "",
             "| 划分 | 身份数 | 原图数 | 含合成图的总数 |", "|---|---:|---:|---:|"]
    for split, stats in dataset["statistics"].items():
        lines.append(f"| {split} | {stats['identities']} | {stats['originals']} | {stats['total_images']} |")
    lines.extend(["", f"合成图占比为 {dataset['synthetic_fraction']:.1%}。遮挡比例定义为不透明覆盖像素占整个对齐裁剪区域的比例。"
                  "高遮挡档位是人工压力测试，不能视为日常口罩的典型形态。", "",
                  "先按人物划分，再生成遮挡图；相同原图的所有版本留在同一组。最终同人配对使用两张不同原始照片。"
                  "每个模型只在验证集选择一次门槛，测试各遮挡档位不重新调整。配对中的人物可能重复，因此这些配对不是独立受试者。"
                  "这是自建协议，不是 LFW 官方标准成绩；预训练模型与评估人物的重叠未被排除。", "",
                  "合成实验先对齐无遮挡原图再叠加遮挡，测量的是已对齐人脸的匹配能力，不包含遮挡后人脸检测失败的损失。"
                  "网页会对上传照片重新检测与对齐，因此端到端效果与本表统计范围不同。", "",
                  "![遮挡样例](occlusion_examples.png)", "", "## 3. 训练设置", "",
                  f"随机种子 {evaluation['seed']}，CPU 运行，训练 {training['parameters_trained']:,} 个轻量参数，主干冻结。"
                  f"共运行 {training['epochs_run']} 轮，使用第 {selection['training_epoch']} 轮的最佳验证损失权重。"
                  f"轻量训练耗时 {training['seconds']:.1f} 秒；特征提取耗时 {extraction['total_seconds'] / 60:.1f} 分钟。", "",
                  "![训练曲线](training_curve.png)", "", "## 4. 独立测试结果", "",
                  "准确率在同人／不同人平衡的配对上计算。FAR 是把不同人误认为同一人的比例；FRR 是把同一人误判为不同人的比例。"
                  "EER 是 FAR 与 FRR 相等处的错误率，通过 ROC 线性插值估计；并非在演示门槛处计算。", "",
                  "| 方法 | 遮挡比例 | 准确率 | FAR | FRR | EER | 正／负配对数 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for row in rows:
        name = "基础" if row["model"] == "baseline" else "修正"
        lines.append(f"| {name} | {row['occlusion_rate']:.0%} | {row['accuracy']:.2%} | {row['far']:.2%} | {row['frr']:.2%} | {row['eer']:.2%} | {row['positive_pairs']}/{row['negative_pairs']} |")
    lines.extend(["", "![遮挡与性能曲线](occlusion_curve.png)", "",
                  f"口罩分类总体准确率 **{mask['accuracy']:.2%}**，平衡准确率 **{mask['balanced_accuracy']:.2%}**；"
                  f"戴口罩召回率 {mask['masked_recall']:.2%}，未戴口罩召回率 {mask['unmasked_recall']:.2%}。"
                  "这里的口罩照片为合成数据，类别比例不同，因此同时报告平衡准确率。", "",
                  "## 5. 结果分析与限制", "",
                  f"验证集基础方法平衡准确率为 {val_baseline:.2%}，修正方法为 {val_adapted:.2%}。"
                  f"最终方法选择在查看测试结果之前完成，默认使用{chosen}。", ""])
    for rate in cfg["mask_rates"]:
        base = next(r for r in rows if r["model"] == "baseline" and r["occlusion_rate"] == rate)
        adapted = next(r for r in rows if r["model"] == "adapted" and r["occlusion_rate"] == rate)
        lines.append(f"- {rate:.0%} 遮挡时，修正方法相对基础方法的测试准确率变化为 {(adapted['accuracy'] - base['accuracy']) * 100:+.2f} 个百分点，EER 变化为 {(adapted['eer'] - base['eer']) * 100:+.2f} 个百分点。")
    lines.extend(["", "上述变化只描述本次数据与种子下的观测，不能据此宣称统计显著。三个非零遮挡档位只能显示变化区间，"
                  "不足以精确确定失效临界点。特征相似度也不是经过校准的身份概率。", "",
                  "主要限制包括：仅一次随机种子训练；主要使用合成遮挡；未完成独立真实口罩数据验证；"
                  "数据人物、姿态及拍摄条件存在偏差；公开预训练权重的训练人物可能与本项目评估人物重叠。"
                  "本报告不使用小样本的 TAR@FAR=10⁻³ 作为核心结论。", ""])
    availability_path = folder / "mfr2_availability.json"
    if availability_path.exists() and not json_load(availability_path).get("available"):
        lines.extend(["已核验 MaskTheFace 原作者登记的 MFR2 下载来源，但本次访问下载地址失败，未取得可用数据。"
                      "具体来源及错误记录在 mfr2_availability.json，因此本报告没有真实口罩测试成绩。", ""])
    demo_check = folder / "demo_smoke.json"
    if demo_check.exists():
        checks = json_load(demo_check)["checks"]
        lines.extend(["### 网页功能与失败观察", "",
                      "网页通过本机 API 检查同人、不同人、方法切换、缺少输入、无脸和多脸提示。"
                      "成功的口罩演示样例选自验证集，只用于展示操作，不参与或改变上表的测试成绩。", ""])
        for case in checks:
            if case["case"] == "synthetic_mask.png" and "照片二：**未戴口罩**" in case.get("response", ""):
                lines.append("- 一个 30% 合成口罩样例的身份判断正确，但口罩状态被漏判为未戴口罩。")
            if case.get("observed_limitation"):
                lines.append(f"- {case['case']}：{case['observed_limitation']}")
            if case["case"] == "validation_mask_example_with_clean_false_positive":
                lines.append("- 另一个样例的无遮挡参考照片被误报为戴口罩，说明属性判断仍有局限。")
        lines.extend(["", "完整返回信息保存在 demo_smoke.json。功能检查通过表示流程与提示可用，不表示所有照片均能正确识别。", ""])
    if failures:
        lines.extend(["### 错误案例", "", "下图展示默认方法实际出现的错误，按结果清单顺序选取，未仅挑选成功截图。", "", "![错误案例](failure_cases.png)", ""])
    lines.extend(["## 6. 复现与交付", "", "按照项目 README 和《一步一步操作》依次运行 doctor、download、prepare、extract、train、evaluate、report。"
                  "依赖版本保存在 requirements.lock.txt，数据来源及校验值在 data/sources.json，逐对预测在 predictions.csv。"
                  "启动 demo 后上传两张单人人脸照片，可切换基础与修正方法。", "",
                  "## 参考来源", "", "- LFW：Gary B. Huang et al., Labeled Faces in the Wild, Technical Report 07-49, 2007.",
                  "- FaceNet：Florian Schroff et al., FaceNet: A Unified Embedding for Face Recognition and Clustering, CVPR 2015.",
                  "- VGGFace2：Qiong Cao et al., VGGFace2: A Dataset for Recognising Faces across Pose and Age, FG 2018.",
                  "- MTCNN：Kaipeng Zhang et al., Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks, IEEE SPL, 2016.",
                  "- 实现与预训练权重：https://github.com/timesler/facenet-pytorch", "",
                  "本文是依据当前实验自动整理的报告初稿；提交前需要按课程格式补充个人信息，并理解、核对正文。"])
    markdown = "\n".join(lines) + "\n"
    (folder / "课题实验报告.md").write_text(markdown, encoding="utf-8")
    html = MarkdownIt("commonmark").enable("table").render(markdown)
    for name in ["occlusion_curve.png", "training_curve.png", "occlusion_examples.png", "failure_cases.png"]:
        path = folder / name
        if path.exists():
            html = html.replace(f'src="{name}"', f'src="data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}"')
    style = "body{max-width:940px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#20303b}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6dc;padding:7px}h1,h2{color:#087b79}@media print{body{margin:0;font-size:11pt}h2{break-after:avoid}img{max-height:24cm;object-fit:contain}}"
    (folder / "课题实验报告.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>课题实验报告</title><style>{style}</style><body>{html}</body></html>', encoding="utf-8")
    slides = [("研究问题", "戴着口罩时，还能否判断两张照片属于同一个人？<br>输出：身份判断、口罩状态、相似度。"),
              ("数据与公平性", "LFW 原图 → 按人物划分 → 对齐 → 合成遮挡。<br>考试使用不同原图，验证集选门槛，测试集只评价。"),
              ("基础方法与改进", "基础：冻结的预训练人脸特征。<br>改进：小型残差修正＋口罩分类。<br>修正特征，不生成被遮住的脸。"),
              ("实际结果", f"验证集准确率变化：{delta:+.2f} 个百分点。<br>默认选择：{chosen}。<br>口罩分类平衡准确率：{mask['balanced_accuracy']:.2%}。"),
              ("现场演示", "启动本地网页 → 上传两张照片 → 比较身份与口罩状态 → 切换方法。<br>展示同人、不同人、遮挡和无脸提示。"),
              ("限制与后续", "当前主要是合成遮挡，只有一个训练种子。<br>后续：真实口罩测试、更多种子、更丰富遮挡、与其他方法比较。")]
    sections = "".join(f"<section><small>{i}/6 · 模式识别课题</small><h1>{title}</h1><p>{body}</p></section>" for i, (title, body) in enumerate(slides, 1))
    (folder / "答辩演示.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>课题答辩演示</title><style>body{margin:0;background:#edf5f4;font-family:system-ui;color:#20303b}section{box-sizing:border-box;min-height:100vh;padding:10vh 10vw;border-bottom:2px solid #badbd7;display:flex;flex-direction:column;justify-content:center}h1{font-size:48px;color:#087b79}p{font-size:28px;line-height:1.9}small{color:#567b78}@media print{section{min-height:0;height:100vh;break-after:page}}</style>' + sections + '</html>', encoding="utf-8")
    print(f"已生成报告、演示材料、图表和示例：{folder}", flush=True)

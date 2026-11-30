from __future__ import annotations

import base64
import html
import re
import zipfile
from datetime import date

import numpy as np
from PIL import Image, ImageDraw

from maskface.common import ROOT, json_dump, json_load, sha256, stable_seed

from .cache import style_for_row
from .data import load_manifest
from .images import STYLES, MaskRenderer
from .reporting import report


def render_probe(cfg, row, rate):
    with Image.open(cfg["paths"]["prepared"] / row["image_path"]) as source:
        face = source.convert("RGB")
    if rate == 0:
        return face
    seed = stable_seed(f"{row['split']}:{row['original_id']}:evaluation", cfg["augmentation_seed"])
    style = STYLES[style_for_row(cfg, row) - 1]
    return MaskRenderer(cfg["paths"]["assets"]).render(face, style, rate, seed)[0]


def examples(cfg, rows, evaluation):
    output = cfg["paths"]["output"]
    samples = output / "demo_samples"
    samples.mkdir(exist_ok=True)
    test = [r for r in rows if r["split"] == "test"]
    first = test[0]
    second = next(r for r in test if r["person"] == first["person"] and r["original_id"] != first["original_id"])
    different = next(r for r in test if r["person"] != first["person"])
    for name, row, rate in [("reference.png", first, 0), ("same_person.png", second, 0),
                            ("different_person.png", different, 0), ("synthetic_mask.png", second, .3)]:
        render_probe(cfg, row, rate).save(samples / name)
    json_dump(samples / "sources.json", {"selection": "first eligible held-out identity in fixed manifest, without consulting predictions",
              "reference": first, "same": second, "different": different, "mask": "synthetic, 30% crop coverage"})
    canvas = Image.new("RGB", (800, 260), "white")
    draw = ImageDraw.Draw(canvas)
    for column, rate in enumerate([0.0] + cfg["mask_rates"]):
        canvas.paste(render_probe(cfg, second, rate).resize((192, 192)), (column * 200 + 4, 4))
        draw.text((column * 200 + 5, 210), f"Coverage {rate:.0%}", fill="black")
    canvas.save(output / "local_occlusion_examples.png")
    protocol = "lfw_local_balanced_custom"
    seed = cfg["seeds"][0]
    pair_data = np.load(output / "pair_scores" / f"{protocol}_pairs.npz")
    pairs, labels = pair_data["pairs"], pair_data["labels"]
    cases = []
    for rate in cfg["mask_rates"]:
        result = next(r for r in evaluation["results"] if r["variant"] == "cbam" and r["seed"] == seed
                      and r["protocol"] == protocol and r["occlusion_rate"] == rate)
        scores = np.load(output / "pair_scores" / f"cbam_seed{seed}_{protocol}_rate{rate}.npz")["scores"]
        prediction = scores >= result["threshold"]
        for truth in [0, 1]:
            failures = np.flatnonzero((labels == truth) & (prediction != labels))
            if len(failures):
                index = int(failures[0])
                cases.append({"rate": rate, "truth": truth, "score": float(scores[index]),
                              "threshold": result["threshold"], "pair": pairs[index].tolist()})
    if cases:
        canvas = Image.new("RGB", (650, len(cases) * 170), "white")
        draw = ImageDraw.Draw(canvas)
        for index, case in enumerate(cases):
            a, b = case["pair"]
            canvas.paste(render_probe(cfg, rows[a], 0).resize((160, 160)), (0, index * 170))
            canvas.paste(render_probe(cfg, rows[b], case["rate"]).resize((160, 160)), (170, index * 170))
            draw.text((345, index * 170 + 40), f"Coverage {case['rate']:.0%}; true same={case['truth']}\n"
                      f"score={case['score']:.3f}; threshold={case['threshold']:.3f}\nCBAM seed={seed}, first failure by type", fill="black")
        canvas.save(output / "local_failure_cases.png")
    json_dump(output / "failure_cases.json", {"seed": seed, "cases": cases,
              "selection": "first false accept and false reject per masked rate; illustrative, not representative sampling"})


def export_word(markdown, destination, folder):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2)
    normal = document.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.25
    code = False
    lines = markdown.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("```"):
            code = not code
            index += 1
            continue
        if not line:
            index += 1
            continue
        picture = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line)
        if picture:
            path = folder / picture.group(2)
            if path.exists():
                with Image.open(path) as picture_image:
                    width_cm = min(16.5, 22 * picture_image.width / picture_image.height)
                document.add_picture(str(path), width=Cm(width_cm))
                document.add_paragraph(picture.group(1), style="Caption")
        elif line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                cells = [c.strip() for c in lines[index].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", cell) for cell in cells):
                    table_lines.append(cells)
                index += 1
            table = document.add_table(rows=0, cols=len(table_lines[0]))
            table.style = "Table Grid"
            for row_index, values in enumerate(table_lines):
                cells = table.add_row().cells
                for cell, value in zip(cells, values):
                    cell.text = re.sub(r"[*`]", "", value)
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8)
                if row_index == 0:
                    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
            continue
        elif line.startswith("#"):
            level = min(3, len(line) - len(line.lstrip("#")))
            document.add_heading(line.lstrip("# "), level=level)
        else:
            value = re.sub(r"[*`]", "", line)
            paragraph = document.add_paragraph(value[2:] if value.startswith("- ") else value,
                                               style="List Bullet" if value.startswith("- ") else None)
            if code:
                for run in paragraph.runs:
                    run.font.name = "Consolas"
                    run.font.size = Pt(9)
        index += 1
    document.save(destination)


def deliver(cfg):
    if cfg.get("protocol") != "lfw_identity_holdout_local":
        raise ValueError("本交付入口用于本机课程实验。")
    report(cfg)
    output = cfg["paths"]["output"]
    rows, metadata = load_manifest(cfg)
    evaluation = json_load(output / "evaluation.json")
    summary = json_load(output / "summary.json")
    examples(cfg, rows, evaluation)
    differences = [r for r in summary["paired_differences"]
                   if r["protocol"] == "lfw_local_balanced_custom" and r["variant"] != "baseline"]
    clean = {r["variant"]: r for r in summary["summary"] if r["protocol"] == "lfw_local_balanced_custom" and r["occlusion_rate"] == 0}
    clean_relation = "略差于" if clean["cbam"]["eer_mean"] > clean["baseline"]["eer_mean"] else "不高于"
    conclusions = []
    for row in differences:
        stats = row["balanced_accuracy"]
        direction = "提高" if stats["mean"] > 0 else "降低" if stats["mean"] < 0 else "不变"
        conclusions.append(f"- {row['variant'].upper()}，遮挡 {row['occlusion_rate']:.0%}：平均平衡准确率{direction} {abs(stats['mean']) * 100:.2f} 个百分点，"
                           f"配对差值的样本标准差为 {(stats['std'] or 0) * 100:.2f} 个百分点。")
    runs = [json_load(output / f"{v}_seed{s}" / "run.json") for s in cfg["seeds"] for v in cfg["variants"]]
    training_seconds = sum(r["session_seconds"] for r in runs)
    variant_text = "、".join(cfg["variants"])
    rate_text = "、".join(["0%"] + [f"{rate:.0%}" for rate in cfg["mask_rates"]])
    training_runs = len(cfg["variants"]) * len(cfg["seeds"])
    masked_rate_text = "、".join(f"{rate:.0%}" for rate in cfg["mask_rates"])
    front = f"""# 基于 CBAM 的口罩遮挡人脸验证研究

完成日期：{date.today().isoformat()}。作者、学号、学院、导师信息请在提交前按实际填写。

## 研究问题与完成范围

本课题比较：在相同图片、初始主干权重、训练轮数、随机种子和验证规则下，baseline、CA-only、SA-only 与完整 CBAM 对口罩遮挡人脸身份验证的影响。研究输出为人脸身份验证，不是口罩防护等级判定，也不是被遮挡人脸的恢复。

实际硬件为 Lenovo 82LM、AMD Ryzen 5 5500U（6 核 12 线程）、约 8GB 内存、AMD 集成显卡。当前 Python 使用 PyTorch 2.2.2+cpu，无可用 CUDA。原 CASIA＋GPU 全主干训练方案保留为扩展路线；本报告只描述已经在这台电脑完成的实验。

## 方法与数据流

原始人脸先按人物固定划分，再通过 MTCNN 检测和五点相似变换对齐。复用经过文件校验的干净人脸裁剪，缩放至 112×112。先划分后加口罩，避免同一人的原图和遮挡图进入不同集合。训练、验证、测试分别为 {metadata['images_by_split']['train']}、{metadata['images_by_split']['val']}、{metadata['images_by_split']['test']} 张原图，对应 {metadata['identities_by_split']['train']}、{metadata['identities_by_split']['val']}、{metadata['identities_by_split']['test']} 个互不重叠的人物标签。

主干使用 torchvision ResNet50 的 ImageNet1K V2 初始化，冻结卷积权重和主干 BatchNorm。通道注意力通过全局均值和最大值学习各特征通道权重；空间注意力根据通道均值和最大值学习各位置权重。CBAM 依次进行两种加权，分别作用于 layer3 的 1024×7×7 和 layer4 的 2048×4×4 特征图。池化后投影为 512 维并归一化，训练时接 ArcFace 分类头；验证、测试时比较两张不同原图的特征余弦相似度。

为适配本机计算能力，先缓存第一个 CBAM 之前的空间图，FP16 存储、FP32 读取计算。缓存保留空间结构，训练梯度仍通过第四阶段传回第一个 CBAM；两处注意力、投影和训练分类头均实际更新。基线使用同样的冻结主干和投影，仅去掉注意力模块。这是冻结主干的迁移学习对照，不是全主干微调。

## 合成规则与对照条件

采用 MaskTheFace 的公开 PNG 模板与本项目自研透明叠加算法，保持模板宽高比并搜索覆盖面积。布质、医用外观、N95 外观、KN95 外观的抽样权重为 4:4:1:1。覆盖率按整个对齐裁剪图中不透明像素所占面积计算，不是解剖学人脸面积比例。{max(cfg['mask_rates']):.0%} 会遮到眼睛，属于压力测试。

本机缓存为每张原图固定一款模板、位置和旋转；训练每轮按 50% 概率选干净图，否则从 {masked_rate_text} 覆盖率中确定性选择，并随机选择事先按输入图片计算的水平翻转版本。模板组合和图片顺序在同种子的各模型之间一致；缓存版不宣称每轮重新生成不同口罩。

![实际合成示例](local_occlusion_examples.png)

{variant_text} 四组模型各运行三个种子 {cfg['seeds']}，每次 {cfg['train']['epochs']} 轮、批大小 {cfg['train']['batch_size']}，共 {training_runs} 次正式训练。采用 SGD，初始学习率 {cfg['train']['learning_rate']}，动量 {cfg['train']['momentum']}，权重衰减 {cfg['train']['weight_decay']}，预热后余弦学习率；ArcFace scale={cfg['train']['arcface_scale']}、margin={cfg['train']['arcface_margin']}。训练、验证与保存记录合计约 {training_seconds / 60:.1f} 分钟，不包含预处理、缓存生成和最终测试时间。

正式比较前，训练/验证预实验发现未裁剪梯度的注意力权重饱和并出现验证退化。随后对所有组统一使用全局梯度范数上限 {cfg['train'].get('gradient_clip_norm')}，再从相同初始权重展开最终 {training_runs} 次训练。预实验没有计算测试成绩；失败记录和修正后的预实验另存，未混入最终均值。每轮最大裁剪前梯度范数与裁剪批次数记录在 history.json 中。

每轮仅使用验证身份配对选取平均 EER 最低的模型，判别阈值和目标 FAR 阈值也仅从验证集确定。全部 {training_runs} 个模型固定后再统一计算测试成绩。测试成绩不用于修改条件、选择种子或挑选演示模型。

## 实际结果的解释

下列变化均是同一个种子下各消融组减去 baseline，再对三个差值求平均。百分点与百分比相对增长不同；数值可以为负，不能预先认定任何注意力组合一定更好。

{chr(10).join(conclusions)}

详细指标、ROC、训练曲线和参数量见后文。三个种子仅反映本次训练随机性；它们不能替代更多人物、更多数据划分或真实口罩测试。

需要特别区分固定门槛的判断准确率与分数本身的排序能力。本实验将 {rate_text} 验证条件合在一起校准一个门槛，并固定用于测试。基线的干净照片分数分布与遮挡照片差异较大，因此同一个门槛在干净条件下容易产生很多误接受，平均准确率为 {clean['baseline']['accuracy_mean'] * 100:.2f}%，但其干净条件 EER 为 {clean['baseline']['eer_mean'] * 100:.2f}%，并非完全失去区分能力。不能据此解释为“戴口罩反而更容易识别”。

本次干净条件 CBAM 的平均 EER 为 {clean['cbam']['eer_mean'] * 100:.2f}%，{clean_relation}基线的 {clean['baseline']['eer_mean'] * 100:.2f}%。因此，不能仅用固定门槛准确率推出“所有指标全面提升”。遮挡条件的固定门槛准确率与 EER 变化应分别结合后文表格判断。实际部署还需根据真实场景预先设计验证集和门槛策略；本次没有根据测试成绩重新调门槛。

## 局限与后续改进

- 训练来源是 LFW 内部划分，没有完成 CASIA 大规模跨库实验；本报告没有采用 LFW 官方十折协议。
- 训练图片数量有限，人物通常只有少量照片；ImageNet 初始化不是成熟的人脸身份预训练，冻结主干限制了表征适应能力。不能据此排除充分训练的 CBAM 在其他条件下有效。
- 训练预算固定为 12 轮，未证明模型已充分收敛；本报告比较这一固定预算内的结果，后续可在独立预实验中研究更长训练。
- 测试划分曾在前期轻量适配器课题中使用，本次结论属于探索性课程研究，不声称是全新盲测。
- 合成模板不能代表真实口罩的立体贴合、光照、褶皱和拍摄差异；检测对齐后的合成实验也没有量化真实佩戴造成的检测失败。
- 低 FAR 下不同人配对数有限且共享图片/人物，结果波动大；更多配对不能代替更多独立人物。
- 后续应在具备可核验身份对应的数据上扩大训练规模、解冻主干，并预先设计 CA/SA 消融和真实口罩泛化测试。

## 固定失败样例

以下取固定种子模型在每种遮挡程度下最先出现的误接受、误拒绝各一例，仅用于解释错误，不用于代表总体发生比例。

![误接受与误拒绝样例](local_failure_cases.png)

## 运行与复现

直接双击项目根目录 start_cbam_demo.cmd，打开 http://127.0.0.1:7860；四组模型使用预先固定的种子 42。选择自带已对齐样例可以复核分数，普通照片则经过检测对齐。相似度不是正确概率，样例也可能误判。

完整命令和每一步的通俗说明见 docs/本机课题操作.md。复现资料包括 YAML、身份/原图清单、资源来源与哈希、核心代码哈希、每轮历史、十二个模型记录、固定配对和逐对分数。不得把旧轻量适配器的结果写入本次消融对照表。

## 参考来源

- He 等，Deep Residual Learning for Image Recognition，CVPR 2016。
- Woo 等，CBAM: Convolutional Block Attention Module，ECCV 2018。
- Deng 等，ArcFace: Additive Angular Margin Loss for Deep Face Recognition，CVPR 2019。
- Huang 等，Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments，2007。
- MaskTheFace 模板及 MIT 许可：https://github.com/aqeelanwar/MaskTheFace 。固定提交与文件哈希保存在资源来源记录中。
- torchvision ResNet50：https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html 。

"""
    content = front + (output / "research_report.md").read_text(encoding="utf-8")
    (output / "课题完成报告.md").write_text(content, encoding="utf-8")
    from markdown_it import MarkdownIt
    rendered = MarkdownIt("commonmark").enable("table").render(content)
    for picture in output.glob("*.png"):
        encoded = base64.b64encode(picture.read_bytes()).decode()
        rendered = rendered.replace(f'src="{picture.name}"', f'src="data:image/png;base64,{encoded}"')
    css = "body{font:16px/1.8 'Microsoft YaHei',sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#233240}h1,h2{color:#16656a}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #cbd5df;padding:8px}th{background:#eaf4f3}img{max-width:100%;height:auto}pre{white-space:pre-wrap;background:#f3f5f7;padding:16px}@media print{body{margin:0}img{max-height:750px}h2{break-after:avoid}}"
    (output / "课题完成报告.html").write_text(f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CBAM 课题完成报告</title><style>{css}</style><body>{rendered}</body></html>', encoding="utf-8")
    export_word(content, output / "课题完成报告.docx", output)
    slides = [
        ("研究问题", "在同样的训练条件下，CBAM 能否改善口罩遮挡人脸验证？"),
        ("实际完成路线", f"Ryzen 5 5500U / 约 8GB / CPU；LFW 人物隔离；冻结 ResNet50＋ArcFace；{variant_text} 四组消融，各三个种子。"),
        ("数据与防泄漏", "训练 326 人/1199 张，验证 105 人/400 张，测试 103 人/400 张。先按人物划分，再生成遮挡。"),
        ("模型衔接", "图片 → 冻结主干前三阶段 → CBAM → 第四阶段 → CBAM → 512 维特征。训练接 ArcFace，测试比较余弦相似度。"),
        ("实验公平性", f"同种子共享主干/投影/分类头初始化、图片次序、口罩与训练参数。验证选模和阈值；{training_runs} 个模型固定后统一测试。"),
        ("实际结果", "<br>".join(html.escape(line.removeprefix("- ")) for line in conclusions)),
        ("结果图", '<img src="lfw_local_balanced_custom.png" style="width:100%">'),
        ("局限与结论", "这是小规模、冻结主干、合成遮挡的探索性实验。真实结果可能没有提升；不能推广为真实佩戴或 CASIA 全量训练结论。"),
        ("演示", f"运行 start_cbam_demo.cmd，在本机 7860 页面同时查看 {variant_text} 的判断、分数与验证门槛。")]
    slide_html = "".join(f'<section><small>{i + 1}/{len(slides)}</small><h1>{title}</h1><p>{body}</p></section>' for i, (title, body) in enumerate(slides))
    (output / "答辩演示.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CBAM 课题答辩</title><style>body{margin:0;background:#e9f1f3;color:#173c43;font:24px/1.7 "Microsoft YaHei",sans-serif}section{box-sizing:border-box;min-height:100vh;padding:7vh 9vw;border-bottom:2px solid #9bb}h1{font-size:42px}small{color:#527}img{max-height:65vh;object-fit:contain}@media print{section{break-after:page}}</style>' + slide_html + '</html>', encoding="utf-8")
    print(f"完整报告、Word 文档、答辩页面与样例已生成：{output}", flush=True)


def package(cfg):
    output = cfg["paths"]["output"]
    required = [output / "课题完成报告.docx", output / "evaluation.json", output / "demo_smoke.json"]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"交付材料尚未完成：{path}")
    files = []
    for name in ["maskface", "configs", "docs", "tests", "lessons"]:
        files += [p for p in (ROOT / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for pattern in ["*.md", "*.txt", "*.cmd", "*.ps1", "pyproject.toml"]:
        files += list(ROOT.glob(pattern))
    files += [p for p in output.rglob("*") if p.is_file() and p.suffix != ".pt"]
    # Include the predeclared seed-42 demo checkpoints for every ablation group.
    files += [output / f"{variant}_seed{cfg['seeds'][0]}" / "best.pt" for variant in cfg["variants"]]
    files += list(cfg["paths"]["assets"].glob("*"))
    files += [cfg["paths"]["prepared"] / name for name in ["manifest.jsonl", "metadata.json"]]
    files += [ROOT / "artifacts" / "hardware_20261122.json", ROOT / "data" / "sources.json"]
    files = sorted({p for p in files if p.is_file()})
    destination = ROOT / "release" / "cbam-local-coursework.zip"
    destination.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT))
    manifest = {"file": destination.name, "bytes": destination.stat().st_size, "sha256": sha256(destination),
                "files": len(files), "demo_checkpoints": f"{', '.join(cfg['variants'])} seed42, predeclared",
                "included": "source, docs, final report/docx/slides, all twelve histories/metrics and pair scores, seed42 ablation checkpoints, templates and provenance",
                "excluded": "virtual environment, raw/prepared face images, large spatial cache, other seed checkpoints, ImageNet initialization",
                "reproduction": "All twelve checkpoint files remain in original project. Full rerun needs data preparation and resource downloads; demo works after installing dependencies."}
    json_dump(destination.with_suffix(".json"), manifest)
    print(f"交付压缩包：{destination}，{manifest['bytes'] / 1e6:.1f} MB", flush=True)

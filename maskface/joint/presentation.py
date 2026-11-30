"""Fourteen editable slides, timed to ten minutes, with speaker notes."""
from __future__ import annotations

import re

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from .data import FOLDER, OUTPUT

NAVY = "16364A"
INK = "203747"
MUTED = "536A78"
TEAL = "147D85"
LIGHT = "F1F6F8"


def box(slide, x, y, w, h, text, size=22, color=INK, bold=False, fill=None):
    if fill:
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(fill)
        shape.line.fill.background()
    else:
        shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(.12)
    tf.margin_right = Inches(.12)
    tf.margin_top = Inches(.08)
    for i, line in enumerate(text.split("\n")):
        paragraph = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        paragraph.text = line
        paragraph.space_after = Pt(12)
        paragraph.font.name = "Microsoft YaHei"
        paragraph.font.size = Pt(size)
        paragraph.font.bold = bold
        paragraph.font.color.rgb = RGBColor.from_string(color)
    return shape


def picture(slide, path, x, y, w, max_h):
    from PIL import Image
    with Image.open(path) as img:
        height = w * img.height / img.width
    if height > max_h:
        w *= max_h / height
        height = max_h
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(height))


def generate_slides(destination, context):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    c = context["conclusions"]
    times = [25, 35, 45, 40, 45, 50, 45, 45, 55, 55, 50, 50, 30, 30]
    script = ["# 十分钟答辩讲稿\n\n共14页，建议时长合计600秒；另按运行说明完成5分钟现场演示。\n"]

    def slide(title, note):
        item = prs.slides.add_slide(prs.slide_layouts[6])
        item.background.fill.solid()
        item.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
        box(item, .45, .25, 12.3, .75, title, 29, NAVY, True)
        strip = item.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.55), Inches(1.08), Inches(12.15), Inches(.035))
        strip.fill.solid()
        strip.fill.fore_color.rgb = RGBColor.from_string(TEAL)
        strip.line.fill.background()
        number = len(prs.slides)
        box(item, .5, 6.99, 10.5, .38, "A07 口罩遮挡下的人脸识别与恢复｜数据、图表与模型可核查", 10, MUTED)
        box(item, 11.65, 6.99, 1.1, .38, f"{number:02d} / 14", 10, MUTED)
        item.notes_slide.notes_text_frame.text = f"建议时长：{times[number-1]}秒\n{note}"
        script.append(f"## 第{number}页　{title}（{times[number-1]}秒）\n\n{note}\n")
        return item

    s = slide("口罩遮挡下的人脸识别与恢复联合方法研究", "本课题的核心问题是，口罩遮挡以后，模型能否仍然可靠地区分身份，以及恢复和属性任务是否真的有帮助。我们沿着前期轻量适配、注意力对照和新增联合恢复三条连续实验线开展工作。今天重点介绍实验设计、真实结果和适用边界。")
    box(s, .7, 1.55, 11.9, 1.2, "从已有训练出发，完成识别、恢复与属性联合验证", 32, NAVY, True)
    box(s, .8, 3.1, 11.5, 1.2, "丁涛 12026215136　李虎军 12026215144\n周国勇 12026215222", 24)
    box(s, .8, 5.0, 11.5, .9, "三种子消融 · 九档遮挡 · 六种子主比较 · 真实口罩外测", 23, TEAL, True)

    s = slide("研究目标与验收口径", "任务是一对一身份验证，不是训练身份分类。我们把六个百分点提升明确为八个遮挡档平均的低FAR指标，同时报告固定阈值下的实际误接受率。恢复需要像素质量和身份信息两方面证据；属性任务除了分类准确，还需要与没有属性分支的模型比较。流程完成和指标达标分开判断。")
    box(s, .7, 1.55, 12, 4.8, "1  识别：TAR@FAR≤0.001 相对直接输入提高≥6个百分点\n2  恢复：输出像素图，评价PSNR、SSIM和身份保持\n3  属性：准确率≥95%，核查对主任务的收益\n4  边界：0%及10%—80%，每10%一档", 25)

    s = slide("已有工作怎样接到本轮", "早期轻量适配训练的是小型特征残差和属性头，没有恢复图。中间完成四次稳定性预实验，另有一条只记录五轮的旧基线中断尝试；之后完成两模型乘三种子的六次训练。加入CA和SA以后，才变成四模型乘三种子的十二次训练。九档是每个模型的测试条件，不把训练次数乘九。本轮另外完成验证试跑和二十一次正式联合训练。历史成绩全部保留，但不同骨干和协议不能合并求平均。")
    box(s, .7, 1.55, 12, 4.95, "轻量适配：1次训练，实际12轮，最佳第7轮\n稳定性预实验：4次，保留饱和失败记录\nResNet50：两模型×3种子=6次；四模型×3种子=12次\n本轮：7次验证试跑；5×3＋2×3=21次正式训练", 24)

    s = slide("人物隔离与真实数据外测", "训练集和验证集沿用原有划分。由于旧测试集已经多次使用，我们另外抽取未参与历史研究的人物，得到246人682张的新测试集。MFR2从公开镜像获得，成功对齐260张，检测失败保留日志。新测试和真实外测都在模型冻结后评分。这里的新身份是相对本项目，预训练数据中是否存在同名人物仍不能完全排除。")
    rows = [("训练", "326人 / 1199图"), ("验证", "105人 / 400图"), ("新测试", "246人 / 682图"), ("真实MFR2", "53人 / 260图")]
    for i, (label, number) in enumerate(rows):
        x = .7 + i * 3.15
        box(s, x, 1.8, 2.95, 1.9, f"{label}\n{number}", 22, fill=LIGHT, bold=True)
    box(s, .8, 4.2, 11.8, 1.8, "真实外测为未佩戴参考图→真实佩戴探测图的自定义配对。\n合成测试、真实测试、官方LFW协议分别报告。", 23)

    s = slide("九档遮挡：只改变覆盖程度", "合成管道包含四类口罩模板，随机改变旋转、位置和亮度。同一原图跨档保持样式与随机条件一致，重点改变面积。每张原图九个版本，八个有遮挡，构造版本中的合成比例为88.89%。训练按约75%遮挡抽样。覆盖率按对齐区域测量，不是原始照片的检测框；80%是压力条件，不能认为现实口罩总有这种形态。")
    picture(s, FOLDER / "nine_rate_example.png", .7, 1.7, 12, 2)
    box(s, .8, 3.6, 11.8, 2.5, "0%、10%、20%、30%、40%、50%、60%、70%、80%\n面积口径：模板alpha≥128像素 / 112×112对齐区域\n合成版本占88.89%；原图的所有版本始终归属同一数据组", 23)

    s = slide("联合结构：恢复特征进入识别路径", "冻结的人脸主干先提取空间特征，注意力调整通道和空间权重，空间恢复器预测残差，再把修正特征交给身份后段。像素解码器同时预测RGB和软遮挡区域，得到可见的恢复图。属性头共享高层特征。推理只接收遮挡人脸，不输入干净目标或真实掩码。恢复图是估计，不是被遮住部位的真实长相。")
    for x, label in [(0.7, "遮挡图\n112×112"), (3.1, "冻结前段\n空间特征"), (5.5, "注意力\n＋空间恢复"), (8.1, "冻结后段\n身份嵌入")]:
        box(s, x, 1.7, 2.1, 1.3, label, 22, fill=LIGHT, bold=True)
    for x in [2.8, 5.2, 7.7]:
        box(s, x, 2.0, .4, .6, "→", 22, TEAL, True)
    box(s, 4.6, 3.55, 3.5, 1.2, "像素解码\nRGB＋预测区域", 20, fill=LIGHT)
    box(s, 8.4, 3.55, 3.5, 1.2, "共享属性头：佩戴概率", 20, fill=LIGHT)
    box(s, .8, 5.3, 11.8, .9, "干净目标只用于训练监督；部署不提供真值掩码。", 24, TEAL, True)

    s = slide("训练流程与随机种子", "一个种子固定初始化、样本顺序和遮挡抽样等随机过程。公共三个种子用于五组消融，主比较再增加三对种子，从而有六个成对差值做统计。正式训练每次十六轮，每四轮验证并把初始模型纳入选择。选择只看验证集，然后统一冻结配置和权重。我们还保留断点、逐轮损失和代码哈希，避免把运行成功当成实验可复现。")
    box(s, .7, 1.55, 12, 5, "5组：直接输入 / 注意力 / 恢复 / 注意力＋恢复 / 完整联合\n公共种子：42、3407、2026；主比较追加7、123、999\n每次16轮，批量16，AdamW；第0、4、8、12、16轮验证\n损失：身份一致性＋ArcFace＋像素/空间恢复＋属性\n训练完成→冻结模型与配置→新测试集评分", 23)

    s = slide("公开标准基线已复现", "标准基线使用官方LFW六千配对和十折协议。每折阈值由另外九折确定，预训练网络保持冻结。结果为99.28%，与公开实现99.65%相差约0.37个百分点，处于允许范围。这里使用的预处理、配对和任务条件与内部遮挡测试不同，因此这个高准确率不能作为联合模型遮挡性能，也不计入新增训练次数。")
    box(s, .85, 1.8, 5.6, 1.5, "99.28%", 58, TEAL, True)
    box(s, 6.8, 1.85, 5.5, 1.5, "公开参考 99.65%\n差值 −0.37 个百分点", 27, NAVY, True)
    box(s, .85, 4, 11.5, 1.8, "6000对全部有效 · 官方十折 · 阈值由其余九折确定\n满足±2个百分点核对范围；此处是无遮挡冻结基线。", 24)

    s = slide("主结果：报告实际提升和不确定性", context["brief"] + f"主比较的双侧精确Wilcoxon p值为{c['exact_paired_wilcoxon_p']:.4f}。"
              + context["values"]["总体指标解释"]
              + "统计显著与六个百分点目标是两个判断，不能互相替代。曲线使用五组共有的三个种子，阴影表示种子标准差。九个遮挡条件是同一批模型的重复测量，不能作为额外独立样本来缩小p值。")
    picture(s, destination / "figures/recognition_curves.png", .65, 1.45, 12, 4.35)
    box(s, .8, 5.8, 11.8, .9, f"六种子：{c['baseline_mean_percent']:.2f}% → {c['joint_mean_percent']:.2f}%  |  差 {c['difference_pp']:+.2f} pp  |  p={c['exact_paired_wilcoxon_p']:.4f}", 23, TEAL, True)

    s = slide("三类消融：分别检验模块贡献", "消融是保持其余条件尽量相同，只去掉或增加一个模块。完整联合与注意力加恢复的差别是属性头；注意力加恢复与仅恢复的差别是注意力；与仅注意力相比，则检验恢复。这里列出三种子成对平均TAR变化。即使属性分类很好，也只有主任务对照改善才能说明辅助监督有益。这些差值来自不同对照，不能简单相加。")
    for i, (name, desc) in enumerate([("属性", "完整联合 − 注意力＋恢复"), ("注意力", "注意力＋恢复 − 仅恢复"), ("恢复", "注意力＋恢复 − 仅注意力")]):
        box(s, .8, 1.6 + i * 1.48, 11.7, 1.23, f"{name}：{desc}\n平均TAR变化 {context['secondary'][name]:+.2f} 个百分点（3种子）", 23, fill=LIGHT)

    s = slide("恢复：像素指标与身份保持共同判断", context["values"]["恢复解释"] + "展示图按预先固定的样本编号选择，没有只挑最好看的结果。高PSNR可能来自平均化或模糊，需要和身份相似度、独立照片验证一起解释。")
    picture(s, destination / "figures/recovery_examples.png", .7, 1.4, 5.1, 5.35)
    box(s, 6.15, 1.65, 6.4, 4.9, context["values"]["恢复简表"], 24)

    s = slide("属性与真实外测：检验域差异", context["values"]["属性解释"] + "真实口罩的材质、光照和佩戴方式与合成模板不同，检测过程也不同。因此必须分别报告，不能把合成高分说成真实场景已经达标。混淆矩阵能够显示模型究竟漏掉哪一类，比只报一个总体准确率更有信息。")
    picture(s, destination / "figures/attribute_confusion.png", .7, 1.6, 9, 4.6)
    box(s, 9.9, 1.8, 2.65, 4.8, f"普通准确率\n\n合成 {context['attribute_mean_percent']['fresh']:.2f}%\n{'达到95%' if context['attr_synthetic_met'] else '未达到95%'}\n\n真实 {context['attribute_mean_percent']['real']:.2f}%\n{'达到95%' if context['attr_real_met'] else '未达到95%'}", 23, TEAL, True)

    s = slide("失败与边界：不只展示成功样例", context["values"]["边界解释"] + "此外，前期注意力饱和和验证试跑收益不足均保留为负结果。恢复可能减小像素误差，却填入相似的平均纹理；这些现象为下一步真实数据训练和身份约束提供依据。")
    boundary = next(x for x in context["boundaries"] if x["variant"] == "joint")
    first_loss = "首段遮挡损失，不等同于10%就无法识别\n" if boundary["largest_decline_interval"][0] == 0 else ""
    box(s, .8, 1.6, 11.8, 4.9, f"最大相邻下降区间：{boundary['largest_decline_interval'][0]:.0%}—{boundary['largest_decline_interval'][1]:.0%}\n{first_loss}10%步长只能报告区间，不能声称精确55%\n保留误拒、误接收、注意力饱和与未达标训练\n后续：独立真实训练集、身份保持约束、像素重编码对照", 25)

    s = slide("交付与结论", "本轮已把识别、恢复、属性、多种子消融、真实外测和可复现材料连成完整流程。具体性能目标按要求核对表逐项说明，不把未达到的指标写成完成。所有结果与原始配对分数可以核查。接下来用本地界面做五分钟演示，展示遮挡变化、恢复图和实际的通过或拒绝判断。")
    box(s, .8, 1.65, 11.8, 4.5, "技术报告 PDF / DOCX / 源稿\n14页PPT、十分钟讲稿、五分钟本地演示\n配置、权重、逐轮与逐种子数据、配对分数、真实Git记录\n最终目录：D:\\GPT Folder\\X1\n演示地址：http://127.0.0.1:7861", 24)
    path = destination / "答辩汇报-最终版.pptx"
    try:
        prs.save(path)
    except PermissionError:
        from datetime import datetime
        path = destination / f"答辩汇报-最终版-{datetime.now():%H%M%S}.pptx"
        prs.save(path)
    speech = "\n".join(script)
    (destination / "答辩讲稿.md").write_text(speech, encoding="utf-8")
    from maskface.common import json_dump
    json_dump(OUTPUT / "presentation_record.json", {"slides": len(prs.slides), "seconds_by_slide": times,
              "total_seconds": sum(times), "speaker_chinese_characters": len(re.findall(r"[\u4e00-\u9fff]", speech)),
              "notes_embedded": True, "presentation_file": path.name})
    return path

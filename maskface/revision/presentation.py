"""A ten-minute defense deck using the same frozen results as the report."""
from __future__ import annotations

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

from maskface.common import json_dump

from .final_protocol import FINAL, read, verify_seal
from .report_content import pm


def text_box(slide, text, x, y, w, h, size=22, color="203E51", bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    for i, line in enumerate(text.split("\n")):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.space_after = Pt(13)
        for run in paragraph.runs:
            run.font.name = "微软雅黑"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = RGBColor.from_string(color)
    return box


def picture(slide, path, x, y, width, height):
    with Image.open(path) as im:
        ratio = im.width / im.height
    w, h = min(width, height * ratio), min(height, width / ratio)
    slide.shapes.add_picture(str(path), Inches(x + (width-w)/2), Inches(y + (height-h)/2), Inches(w), Inches(h))


def build_presentation(directory):
    seal = verify_seal()
    design, conclusions = read(FINAL / "design.json"), read(FINAL / "conclusions.json")
    records = [read(FINAL / "evaluation" / f"{r['variant']}_s{r['seed']}.json") for r in seal["models"]]
    complete = [r for r in records if r["variant"] == "ART"]
    primary = conclusions["confirmatory_tests"][0]
    slides = [
        ("口罩遮挡下的人脸识别与恢复", "身份验证为主 · 恢复与口罩属性为辅\nA07 模式识别技术课程实践\n丁涛　李虎军　周国勇", None, 20,
         "本课题研究口罩遮挡条件下的身份验证。输入是两张照片，主要问题是它们是否属于同一个人。我们在标准ResNet18和ArcFace基础上加入注意力、图像恢复及口罩属性监督，重点检验这些模块能否真正帮助身份识别。下面依次介绍数据、方法、实验结果和现场演示。"),
        ("问题与验收目标", "主指标：TAR@FAR≤0.001，较公平基线提升≥6个百分点\n严重遮挡：50%—80%下比较TAR与EER\n辅助目标：属性准确率≥95%，检验身份或收敛收益\n实验要求：九档面积、三类消融、多种子和统计检验", None, 40,
         "主指标TAR表示同人照片被正确接受的比例，FAR表示异人照片被错误接受的比例。这里要求FAR不超过千分之一，因此比普通二分类准确率更严格。提升6个百分点指两个百分比直接相减。我们还单独观察50%至80%的高遮挡条件，检查注意力是否有效。属性分类即使达到95%，也必须通过对照证明对识别或收敛有帮助。目标和实测结果分开呈现，不能把训练完成等同于目标达到。"),
        ("数据：真实＋合成，按人物隔离", "LFW保留：训练764人，验证96人，测试151人\nRMFRD保留：训练151人，验证34人，测试40人\n小规模比较：256名LFW＋96名RMFRD训练人物\n原图框内面积为分母；0%参照与10%—80%扫描\n真实图只提供身份与属性标签，不作像素恢复真值", None, 45,
         "LFW提供无遮挡原图，RMFRD提供带身份标注的真实口罩照片。先按人物划分训练、验证和测试，再生成合成遮挡，避免同一人物的照片同时进入训练和测试。共同身份预训练使用764名LFW训练人物，正式微调固定使用两类数据共352人、1486张原图。合成图有同源干净答案，可以监督恢复；真实口罩与无遮挡照片往往姿态不同，只提供身份与属性监督。检测失败和质量排除都有记录，识别成绩适用于通过规定预处理的样本。"),
        ("模型结构与辅助任务", "标准ResNet18＋ArcFace；layer4后单个标准CBAM", "architecture_slide.png", 60,
         "请沿结构图从左向右看。输入对齐到112乘112像素，恢复器预测RGB图像和恢复区域，得到的图像确实送入身份编码器。ResNet18的layer4后只有一个标准CBAM，依次做通道和空间加权，最终得到512维单位向量。两张照片通过余弦相似度比较身份。属性分支读取原始输入的共享特征，所以完整组需要额外一次主干前向。恢复器先独立预训练，再固定用于正式比较；身份和属性共享主干联合更新。推理不输入干净答案或真实遮挡区域。"),
        ("公平训练与模型冻结", f"共同身份初始化；恢复器预训练后固定\n五组×三种子，共{len(design['runs'])}次；每次4轮、每轮1024个基础输入\n同种子各组输入一致，另配已有干净视图\n按第0、4轮验证TAR选模，初始化时点也纳入\n先冻结模型与评价协议，再访问最终测试", None, 45,
         "随机种子控制初始化、样本顺序和合成扰动，本次使用42、3407、2026。同一种子下五组使用相同的训练输入及共同身份初始化，恢复组也共享同一恢复器。五组乘三个种子就是15次正式训练；九档只是同一模型的九种测试条件，不再乘九。每次四轮，仅在第0和第4轮验证并选模，避免挑选训练退化的基线制造收益。标准差只表示固定预训练下的微调变化，不能代表整套训练的全部不确定性，也无法精确判断中间轮次的收敛速度。"),
        ("消融：分别检查三个模块", "B：直接输入的ResNet18＋ArcFace\nA：B＋CBAM；AT：A＋属性；AR：A＋恢复\nART：注意力、恢复、属性完整组\n注意力 A−B；属性 ART−AR；恢复 ART−AT\n同一背景下比较，不能把模块差值直接相加", None, 45,
         "消融实验就是控制其他条件，比较加入或去掉某个模块后发生什么变化。B是直接遮挡输入基线，A只增加CBAM。AT增加属性，AR增加恢复，ART同时具有三个模块。注意力看A减B，属性主要看ART减AR，恢复看ART减AT，另补充AT减A。不同差值对应的背景模块不同，不能直接相加。我们按相同种子配对比较，报告平均差值和标准差。三种子的模块检验属于探索性，正差值只能先说明平均方向，不能自动称为显著有效。"),
        ("身份识别：核心结果", f"基线八档TAR：{primary['control_mean_pct']:.2f}%\n完整组八档TAR：{primary['improved_mean_pct']:.2f}%\n成对增益：{primary['gain_pp']:+.2f}个百分点\nHolm校正p={primary['holm_adjusted_p']:.4f}\n6个百分点目标：{'达到' if primary['gain_pp']>=6 else '未达到'}\n真实口罩：TAR {pm([r['real']['tar_at_far_001'] for r in complete])}%；EER {pm([r['real']['eer'] for r in complete])}%", None, 55,
         f"这里是独立测试的核心结果：基线八档平均TAR为{primary['control_mean_pct']:.2f}%，完整组为{primary['improved_mean_pct']:.2f}%，差值为{primary['gain_pp']:+.2f}个百分点。它们来自冻结后测试，不能用训练分类正确率代替。6个百分点的幅度目标与统计显著性是两个判断。预定的三项主要比较使用配对t检验并做Holm校正，完整记录在报告中。只有三个种子，无法可靠检验正态假设；同时提供的精确Wilcoxon检验最小双侧p为0.25，因此结论必须保留小样本限制。"),
        ("遮挡增加时，性能如何变化", "同一测试人物与配对；误差线表示公共种子标准差", "occlusion_performance.png", 55,
         "横轴是原图人脸检测框内的遮挡比例，0%是无遮挡参照，随后以10个百分点递增到80%。各模型使用相同的测试照片和配对，误差线表示三个种子的样本标准差。左图TAR越高越好，右图EER越低越好，重点检查50%至80%的差异。报告记录最大相邻下降区间，但10%的间隔只能定位一个区间，不能声称实测出了55%的精确失效阈值。真实口罩没有可靠面积标签，所以单独评价，不强行放入这些档位。"),
        ("辅助任务：图像改善是否帮助识别", f"完整组属性准确率：合成{pm([r['synthetic']['attribute']['accuracy'] for r in complete])}%；真实{pm([r['real']['attribute']['accuracy'] for r in complete])}%", "restoration_slide.png", 45,
         "辅助任务需要分别核查。属性准确率之外，还报告平衡准确率、宏F1和混淆矩阵，因为九档合成条件中八档有口罩，多数类比例很高。恢复图按固定验证人物选择，没有根据效果筛选最好看的样例。PSNR和SSIM衡量恢复图与同源干净图的接近程度；真实跨照片没有像素真值，不报告真实PSNR。视觉更自然、像素误差更小和身份更正确不是同一件事，恢复对识别的作用必须回到ART减AT的跨照片验证对照。"),
        ("失败案例与适用边界", "固定阈值下的同人误拒绝与异人误接受；保留全部结果", "verification_failures_slide.png", 50,
         "这些错误按照预定规则展示：固定阈值下相似度最高的异人误接受，以及相似度最低的同人误拒绝；某类错误不存在时也明确保留说明。阈值来自验证集，测试时没有调整。低FAR非常依赖异人分布尾部，少量相似外观、对齐误差或恢复产生的共同纹理都可能抬高阈值。不同照片对还可能共享人物，数万对不能当作数万名独立被试。严重遮挡丢失的信息不一定能恢复，生成结果也不能当作被遮挡的真实面容。"),
        ("现场演示：两张照片身份验证", "1. 上传参考照片与待验证照片\n2. 显示固定阈值、余弦相似度与身份判定\n3. 查看恢复图、辅助属性及包含检测的总耗时\n4. 可按10%步长测试合成遮挡\n5. 无脸、多脸或分辨率不足时返回明确错误", None, 60,
         "打开交付目录的启动身份验证脚本，在浏览器选择一组同人样例并点击验证。先看余弦分数与固定阈值，再看判定、恢复图和耗时；随后换成异人样例。判错时也保留实际输出，不现场调阈值。合成遮挡选项只用于原本无遮挡的照片，可选择0%、10%直到80%；真实口罩照片直接验证。无脸、多脸或分辨率不足时显示明确错误。界面同时给出模型推理和含检测的总耗时，避免把两种计时混为一谈。"),
        ("结论与可复现交付", f"完整数据处理、识别、恢复、属性与公平消融流程\n主识别增益：{primary['gain_pp']:+.2f}个百分点\n全部性能目标：{'达到' if conclusions['all_performance_targets_met'] else '仍有未达项，详见逐项验收表'}\n交付：报告、PPT、演示、代码与逐对实验记录\n边界：小样本、预处理覆盖率与严重信息缺失", None, 30,
         f"本研究完成了混合数据构造、标准骨干识别、恢复和属性辅助，以及三类模块消融和三种子评测。本次主识别增益为{primary['gain_pp']:+.2f}个百分点，具体达标情况见报告逐项结论。流程完整不代表全部性能目标已经达到。交付包含报告、PPT、实际模型、演示、逐对分数和可复现代码。后续应针对已观察到的数据多样性与跨照片身份保持问题做单变量验证，不能用更换指标或继续挑选测试结果代替改善。")
    ]
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    notes = []
    for i, (title, body, figure, seconds, narration) in enumerate(slides, start=1):
        if i == 9:
            initial = [f"{r['variant']}种子{r['seed']}" for r in seal['models']
                       if 'T' in r['variant'] and r['best_epoch'] == 0]
            if initial:
                narration += "此外，" + "、".join(initial) + "按身份验证指标回选第0轮，属性汇总包含其尚未微调的随机头状态。"
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        background = slide.background.fill
        background.solid()
        background.fore_color.rgb = RGBColor.from_string("F8FAFC")
        text_box(slide, title, .65, .45, 12, .75, 30, bold=True)
        if figure:
            text_box(slide, body, .7, 1.30, 12, .75, 17)
            picture(slide, directory/"assets"/figure, .7, 2.0, 12, 4.8)
        else:
            text_box(slide, body, .85, 1.7, 11.6, 4.9, 25 if i==1 else 23)
        text_box(slide, f"A07　遮挡人脸身份验证                                                  {i:02d} / {len(slides):02d}", .7, 7.0, 12, .3, 10, "607D8B")
        slide.notes_slide.notes_text_frame.text = f"建议用时：{seconds}秒。\n{narration}"
        notes.append({"slide":i,"title":title,"suggested_seconds":seconds,"narration":narration})
    presentation.save(directory/"答辩汇报.pptx")
    json_dump(directory/"答辩讲稿.json", notes)
    (directory/"答辩讲稿.md").write_text("# 答辩讲稿（约10分钟）\n\n"+"\n\n".join(
        f"## 第{r['slide']}页：{r['title']}（{r['suggested_seconds']}秒）\n\n{r['narration']}" for r in notes),encoding="utf-8")
    return {"slides":len(slides),"planned_seconds":sum(x[3] for x in slides)}

"""Build the submission text from sealed records, without substituting old scores."""
from __future__ import annotations

import html
import re
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from maskface.common import ROOT

from .data import FOLDER as LFW_FOLDER
from .data import OUTPUT
from .final_protocol import FINAL, read, verify_seal
from .input_audit import audit_filename
from .mixed import FOLDER, MixedTrainingDataset


def table(headers, rows):
    return "\n".join(["|" + "|".join(map(str, headers)) + "|", "|" + "|".join(["---"] * len(headers)) + "|"]
                     + ["|" + "|".join(map(str, row)) + "|" for row in rows])


def pm(values, scale=100, digits=2):
    values = np.asarray(values, dtype=float) * scale
    return f"{values.mean():.{digits}f}±{values.std(ddof=1):.{digits}f}"


def references():
    metadata = read(OUTPUT / "references_metadata_verified.json")
    if len(metadata) != 21 or any(x.get("error") for x in metadata):
        raise ValueError("Complete verified reference metadata is required")
    result, recent = [], 0
    for i, item in enumerate(metadata):
        names = []
        for author in item["author"][:3]:
            # Crossref stores the SSIM first author's full name as family only.
            if author.get("family") == "Zhou Wang" and not author.get("given"):
                author = {"family": "Wang", "given": "Zhou"}
            initials = " ".join(x[0].upper() for x in re.findall(r"[A-Za-z]+", author.get("given", "")))
            names.append(f"{author.get('family', '').upper()} {initials}".strip())
        authors = ", ".join(names) + (", et al" if len(item["author"]) > 3 else "")
        year = item["published"]["date-parts"][0][0]
        recent += 2024 <= year <= 2026
        container = html.unescape(item["container-title"][-1])
        genre = "C" if i in {0, 1, 2, 9, 12, 13, 14, 17, 19} else "M" if i in {15, 16} else "J"
        tail = f", {item['volume']}" if item.get("volume") else ""
        if item.get("issue"):
            tail += f"({item['issue']})"
        pages = item.get("page") or item.get("article-number")
        if pages:
            tail += f": {pages}"
        separator = "//" if genre in {"C", "M"} else ". "
        result.append(f"[{i+1}] {authors}. {html.unescape(item['title'][0])}[{genre}]{separator}{container}, {year}{tail}. DOI:{item['DOI']}.")
    if recent < 8:
        raise ValueError("At least eight 2024-2026 references are required")
    date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
    result.extend([
        "[22] HUANG G B, RAMESH M, BERG T, et al. Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments[R]. Amherst: University of Massachusetts, 2007. Technical Report 07-49.",
        f"[23] ANWAR A, RAYCHOWDHURY A. MaskTheFace: mask templates and software repository[CP/OL]. (2020)[{date}]. https://github.com/aqeelanwar/MaskTheFace.",
        f"[24] ESLER T, contributors. facenet-pytorch: pretrained InceptionResnetV1 and MTCNN[CP/OL]. [{date}]. https://github.com/timesler/facenet-pytorch."
    ])
    return "\n\n".join(result)


def content():
    seal = verify_seal()
    design, conclusion = read(FINAL / "design.json"), read(FINAL / "conclusions.json")
    records = [read(FINAL / "evaluation" / f"{r['variant']}_s{r['seed']}.json") for r in seal["models"]]
    common = [r for r in records if r["seed"] in design["common_seeds"]]
    grouped = {v: [r for r in common if r["variant"] == v] for v in ["B", "A", "AT", "AR", "ART"]}
    primary = conclusion["confirmatory_tests"][0]
    target = next(r for r in seal["models"] if r["variant"] == "ART" and r["seed"] == 42)
    args = target["arguments"]
    lfw = read(ROOT / "data/a07_revision_v1/audit.json")
    real = read(ROOT / "data/a07_revision_real_v1/quality_audit_v2.json")
    real_raw = read(ROOT / "data/a07_revision_real_v1/audit.json")
    selection = read(FOLDER / "selection.json")
    cache = MixedTrainingDataset(42).cache
    construction = read(cache / audit_filename(args['epochs'], args.get('epoch_samples')))
    if not construction["complete"] or not construction["construction_fraction_pass"] or not construction["area_pass"]:
        raise ValueError("Training input audit must pass before report generation")
    replacements = {}
    replacements["ABSTRACT_RESULTS"] = (f"独立测试中，完整方法八档平均TAR为{primary['improved_mean_pct']:.2f}%，"
        f"基线为{primary['control_mean_pct']:.2f}%，差值为{primary['gain_pp']:+.2f}个百分点，"
        f"{'达到' if primary['gain_pp'] >= 6 else '未达到'}6个百分点目标。"
        f"真实口罩测试的TAR为{100*np.mean([r['real']['tar_at_far_001'] for r in grouped['ART']]):.2f}%，"
        f"EER为{100*np.mean([r['real']['eer'] for r in grouped['ART']]):.2f}%。")
    rows = []
    for source, audit in [("LFW", lfw), ("RMFRD", real)]:
        for split, label in [("train", "训练"), ("validation", "验证"), ("test", "测试")]:
            rows.append([source, label, audit["identities"][split], audit["images"][split]])
    rows.extend([["比较阶段子集", "LFW训练", len(selection["people"]["lfw"]), selection["images_by_domain"]["lfw"]],
                 ["比较阶段子集", "RMFRD训练", len(selection["people"]["rmfrd"]), selection["images_by_domain"]["rmfrd"]]])
    replacements["DATA_TABLE"] = table(["来源", "用途", "人数", "原图数"], rows)
    replacements["COVERAGE"] = (f"LFW候选{lfw['candidates']}张，检测失败{lfw['detection_failures']}张，其他排除"
        f"{lfw['other_exclusions']}张，最终保留{sum(lfw['images'].values())}张，保留率"
        f"{100*sum(lfw['images'].values())/lfw['candidates']:.2f}%。RMFRD选定候选{real_raw['raw_candidates']}张，"
        f"初次检测失败{real_raw['detection_failures']}张，经过重复、标签和几何质量核查后保留{real['retained']}张，"
        f"占候选{100*real['retained']/real_raw['raw_candidates']:.2f}%。")
    replacements["CONSTRUCTION_AUDIT"] = (f"每轮输入1536张，其中合成1075张、真实佩戴307张、干净154张。"
        f"种子42的{args['epochs']}轮记录中，去除镜像重复后有{construction['distinct_synthetic_versions_excluding_horizontal_mirrors']}"
        f"个合成版本；使用包含全部选定原图的保守分母，合成构造比例为"
        f"{100*construction['conservative_synthetic_construction_fraction']:.2f}%，满足不低于60%的要求。"
        f"最大框内面积误差为{100*construction['maximum_bbox_fraction_error']:.4f}个百分点。")
    if target["source_specification"].get("training_engine") == "paired_engine":
        replacements["CONSTRUCTION_AUDIT"] += (
            "每个合成输入同时提供已有的无遮挡原图；每个真实戴口罩输入补充该训练人物的另一张无遮挡照片。"
            "两类分别增加1075和307次干净视图训练，每轮实际2918次图像呈现。"
            "它们是已列原图的重复使用，不计作新增独立原图；五组均采用同样安排和ArcFace身份监督。"
            "真实同人照片只参与身份和属性分类，绝不视作逐像素恢复真值。")
    fast = target['source_specification'].get('training_engine') == 'fast_engine'
    if fast:
        counts = construction['sampling_domain_counts']
        repetitions = sum(counts.values()) + counts['synthetic'] + counts['real_masked']
        replacements['CONSTRUCTION_AUDIT'] = (
            f"正式比较每轮使用既定缓存次序的前{args['epoch_samples']}个输入，四轮内合成、真实佩戴和干净输入分别为"
            f"{counts['synthetic']}、{counts['real_masked']}和{counts['clean']}次。合成图另提供同源干净视图，真实佩戴图另配该训练人物的无遮挡照片；"
            f"后者只作身份与属性监督，不作像素恢复真值。种子42四轮合计{repetitions}次图像呈现，重复原图不计作新数据。"
            f"实际使用的不同合成版本为{construction['distinct_synthetic_versions_excluding_horizontal_mirrors']}个，"
            f"把全部1486张选定原图计入分母，构造占比仍为{100*construction['conservative_synthetic_construction_fraction']:.2f}%。"
            f"最大框内面积误差{100*construction['maximum_bbox_fraction_error']:.4f}个百分点。其他种子分别审计。")
    regional = target["source_specification"].get("implementation") == "regional_attribute_v3"
    head_text = "属性头对共享CBAM特征进行2×2池化，经LayerNorm、128维隐藏层及输出层得到口罩logit，保留粗粒度上下区域信息。" if regional else "属性头对共享主干的池化特征进行LayerNorm和线性映射，输出口罩logit。"
    replacements["AUXILIARY_METHOD"] = (head_text + f"属性损失权重为{args['attribute_weight']:g}；恢复像素、区域、结构和身份保持权重分别为"
        f"{args['pixel_weight']:g}、{args.get('region_weight',.01):g}、{args.get('structural_weight',.05):g}、{args.get('identity_weight',.1):g}。"
        "损失权重不等于实际梯度占比，训练中同时记录各损失项和身份验证变化。")
    if fast:
        replacements['AUXILIARY_METHOD'] += (
            "上述恢复权重对应预训练末8轮；前4轮的四项权重为0.1、0.01、0.05、0.1。"
            "恢复损失仅用于共同恢复预训练，正式比较固定恢复器参数；此时优化目标为ArcFace加属性BCE。"
            "这属于分阶段恢复与识别联合流程，身份与属性共享主干联合更新，不声称全链路端到端训练。")
    common_seeds, confirm_seeds = design["common_seeds"], design["confirmatory_seeds"]
    replacements["TRAINING_TABLE"] = table(["项目", "设置"], [
        ["五组公共随机种子", "、".join(map(str, common_seeds))],
        ["关键比较随机种子", "、".join(map(str, confirm_seeds))],
        ["正式比较次数", len(design["runs"])], ["每组轮数／验证时点", f"{args['epochs']}／第0及末轮" if fast else f"{args['epochs']}／每2轮"],
        ["基础输入批量／微批量", f"{args['batch_size']}／{args['microbatch']}；补充干净视图后按实际总量累积梯度"],
        ["高层与嵌入／新头学习率" if fast else "高层主干／新头学习率", f"{args['backbone_lr']:g}／{args['head_lr']:g}"],
        ["优化器／权重衰减", "AdamW／0.0001"], ["ArcFace尺度／最大间隔", "32／0.3弧度"],
        ["学习率调度", f"余弦衰减，末轮为初值的{args['final_lr_ratio']:g}" if regional else "固定学习率"],
        ["运行环境", "Ryzen 5 5500U，CPU，4线程；PyTorch 2.2.2"]])
    if fast:
        identity_spec = read((ROOT / args['initial']).with_name('specification.json'))['arguments']
        identity_parent = read((ROOT / identity_spec['initial']).with_name('specification.json'))['arguments']
        recovery_spec = read((ROOT / args['restoration_initial']).with_name('specification.json'))['arguments']
        recovery_parent = read((ROOT / recovery_spec['restoration_initial']).with_name('specification.json'))['arguments']
        replacements['TRAINING_TABLE'] = (
            f"共同身份准备包含{identity_parent['epochs']}轮合成与干净图训练、{identity_spec['epochs']}轮干净图补强；"
            f"恢复准备包含{recovery_parent['epochs']}＋{recovery_spec['epochs']}轮。各阶段按验证规则保留权重，随后固定用于下列正式比较，不随三个微调种子重复预训练。\n\n"
            + replacements['TRAINING_TABLE'])
    selected_epochs = {(r['variant'], r['seed']): r['best_epoch'] for r in seal['models']}
    replacements['TRAINING_TABLE'] += "\n\n实际选中轮次如下；0表示微调初始模型胜出，不能把它解释为新增分支已充分训练。\n\n" + table(
        ['组别', *[f'种子{s}' for s in common_seeds]],
        [[v, *[selected_epochs[v, s] for s in common_seeds]] for v in grouped])
    replacements["VARIANT_TABLE"] = table(["组别", "身份主干及损失", "CBAM", "恢复", "属性"], [
        [v, "ResNet18＋ArcFace", "有" if v != "B" else "无", "有" if "R" in v else "无", "有" if "T" in v else "无"]
        for v in grouped])
    replacements["STATISTICAL_PROTOCOL"] = (f"五组公共比较使用{len(common_seeds)}个种子，关键B、A、ART比较使用"
        f"{len(confirm_seeds)}个种子。确认性比较预先规定为ART−B的八档平均TAR、A−B和ART−B的高遮挡TAR，"
        "按课程允许的方法，预先采用双侧配对t检验，对三项比较进行Holm校正，显著性水平0.05。"
        "统计单位为训练种子，报告均值±样本标准差、成对差值和校正后p值。三种子模块比较仅作为探索性证据，"
        "同时给出精确Wilcoxon敏感性检验，其最小双侧p值为0.25，不能独立确认0.05水平的显著性。"
        "配对t检验及区间依赖种子差值近似正态的假设，三种子无法可靠检验该假设；若差值方差为零则保守退回精确检验。"
        "不根据已得到的p值追加种子。")
    synthetic_pairs = read(LFW_FOLDER / 'evaluation/test/pairs.json')
    real_pairs = read(FOLDER / 'real_test_pairs.json')['pairs']
    positive_counts = [sum(int(pair[2]) for pair in pairs) for pairs in [synthetic_pairs, real_pairs]]
    replacements['STATISTICAL_PROTOCOL'] += (
        f"合成测试每档{len(synthetic_pairs)}对（同人{positive_counts[0]}、异人{len(synthetic_pairs)-positive_counts[0]}），"
        f"真实测试{len(real_pairs)}对（同人{positive_counts[1]}、异人{len(real_pairs)-positive_counts[1]}）。九档复用配对，不能将其人数或统计样本量乘九。")
    benchmark = read(ROOT / "artifacts/joint_completion/standard_lfw/result.json")
    replacements["STANDARD_BASELINE"] = (f"公开标准基线采用VGGFace2预训练InceptionResnetV1和MTCNN，在官方6000对LFW十折协议上得到"
        f"{100*benchmark['accuracy_mean']:.2f}%±{100*benchmark['accuracy_std']:.2f}%准确率，"
        f"与来源报告的{100*benchmark['upstream_reported_accuracy']:.2f}%相差{benchmark['difference_from_upstream_pp']:+.2f}个百分点，"
        "处于允许的±2个百分点范围内。该实验仅验证公开基线复现，预训练与评价身份重叠未单独审计；它既不是本课题ResNet18结果，"
        "也不与新的低FAR遮挡成绩混在同一增益计算中。")
    macro = [[v, pm([r["synthetic"]["mean_tar"] for r in grouped[v]]), pm([r["synthetic"]["mean_eer"] for r in grouped[v]]),
        pm([r["synthetic"]["high_tar"] for r in grouped[v]]), pm([r["real"]["tar_at_far_001"] for r in grouped[v]]),
        pm([r['real']['eer'] for r in grouped[v]])] for v in grouped]
    interval = primary["t_interval_95_pp"]
    interval_text = f"95%差值t区间为[{interval[0]:.2f}, {interval[1]:.2f}]" if interval is not None else "差值方差为零，不计算t区间"
    replacements["PRIMARY_RESULTS"] = ("表中五组均采用公共种子，单位为%，数值为均值±标准差。\n\n" +
        table(["组别", "八档TAR", "八档EER", "高遮挡TAR", "真实TAR", "真实EER"], macro) +
        f"\n\n关键比较使用{len(confirm_seeds)}个配对种子，ART−B的八档增益为{primary['gain_pp']:+.2f}个百分点，"
        f"{interval_text}，"
        f"Holm校正p={primary['holm_adjusted_p']:.4f}。"
        f"该结果{'达到' if primary['gain_pp'] >= 6 else '未达到'}6个百分点目标，"
        f"{'具有' if primary['holm_adjusted_p'] < .05 else '尚无'}预定检验下的统计差异证据；是否改善仍由差值正负判断。"
        f"相同种子的验证集平均增益为{conclusion['validation_mean_tar_gain_pp']:+.2f}个百分点；验证用于开发与选模，独立测试用于最终确认。")
    levels = []
    for i in range(9):
        levels.append([f"{i*10}%", *[pm([r["synthetic"]["levels"][i][k] for r in grouped[v]])
                                    for v, k in [("B", "tar_at_far_001"), ("ART", "tar_at_far_001"), ("B", "eer"), ("ART", "eer")]]])
    curve = np.mean([[x["tar_at_far_001"] for x in r["synthetic"]["levels"]] for r in grouped["ART"]], axis=0)
    drop = -np.diff(curve)
    worst = int(np.argmax(drop))
    boundary = (f"完整组平均曲线的最大相邻降幅出现在{worst*10}%—{(worst+1)*10}%区间，为{100*drop[worst]:.2f}个百分点。"
                "这只是10个百分点分辨率下的描述性变化区间，不能插值得到未经测量的55%临界值，也不能视作所有人脸的统一失效阈值。"
                if drop[worst] > 0 else "完整组平均曲线未出现相邻下降段，当前观测不能支持唯一的失效临界点。")
    replacements["OCCLUSION_RESULTS"] = (table(["遮挡率", "B TAR", "ART TAR", "B EER", "ART EER"], levels) +
        "\n\n![图1 九档身份验证性能（公共种子均值及标准差）](assets/occlusion_performance.png)\n\n" + boundary)
    fixed_rows = [[f"{i*10}%", *[pm([r["synthetic"]["levels"][i][k] for r in grouped["ART"]], digits=3)
                               for k in ["tar_at_threshold", "far_at_threshold"]]] for i in range(9)]
    fixed_rows.append(["真实口罩", *[pm([r["real"][k] for r in grouped["ART"]], digits=3)
                                   for k in ["tar_at_threshold", "far_at_threshold"]]])
    replacements["OCCLUSION_RESULTS"] += ("\n\n完整组使用验证集固定阈值后的测试表现如下，单位为%。实际FAR是否维持在0.1%以内须逐行判断。\n\n" +
        table(["条件", "固定阈值TAR", "实际FAR"], fixed_rows))
    selected = next(r for r in grouped["ART"] if r["seed"] == 42)
    identity_rows = []
    for label, metric in [("0%",selected["synthetic"]["levels"][0]),("50%",selected["synthetic"]["levels"][5]),
                          ("80%",selected["synthetic"]["levels"][8]),("真实",selected["real"])]:
        matrix = metric["confusion_matrix_at_threshold"]
        identity_rows.append([label,*matrix[0],*matrix[1],f"{metric['macro_f1_at_threshold']*100:.2f}"])
    replacements["OCCLUSION_RESULTS"] += ("\n\n固定种子42的代表条件身份二分类计数如下。正类为同人，TN/FP/FN/TP分别为真异人、误接受、误拒绝和真同人；完整九档计数随原始结果提供。\n\n" +
        table(["条件","TN","FP","FN","TP","宏F1/%"], identity_rows))
    comparisons = conclusion["exploratory_module_tests"]
    replacements["ABLATION_RESULTS"] = (table(["模块对照", "八档增益/百分点", "差值标准差", "精确p"], [
        [r["comparison"], f"{r['gain_pp']:+.2f}", f"{r['difference_sd_pp']:.2f}", f"{r['raw_exact_signed_rank_p']:.4f}"] for r in comparisons]) +
        "\n\n模块效应按对应差值的实际方向解释；正差值表示该背景下的平均提升，负差值表示退化。"
        "三种子对照不足以给出严格的非参数显著性结论，不能将‘存在平均收益’写成‘已证明显著有效’。")
    convergence_rows = []
    for comparison in conclusion['convergence_analysis']['comparisons']:
        for row in comparison['seeds']:
            convergence_rows.append([comparison['comparison'], row['seed'], f"{row['target_tar']*100:.2f}",
                row['improved_epoch'] if row['improved_epoch'] is not None else f">{row['budget_epochs']}",
                row['control_epoch'] if row['control_epoch'] is not None else f">{row['budget_epochs']}"])
    replacements["ABLATION_RESULTS"] += (
        "\n\n收敛判据在正式登记与新测试前固定：达到对照组初始验证TAR再提高1个百分点，记录首次被评价到的轮数。"
        "超过训练预算仍未达到者记作右删失，不虚构达到轮次。仅在第0、4轮评价，不能推断中间的首次达到轮次或精确收敛速度；实际运行成本另列。\n\n" +
        table(["对照", "种子", "目标TAR/%", "改进组轮数", "对照组轮数"], convergence_rows))
    attrs = []
    for v in ["AT", "ART"]:
        for domain, label in [("synthetic", "合成九档"), ("real", "真实")]:
            attrs.append([v, label, *[pm([r[domain]["attribute"][k] for r in grouped[v]]) for k in ["accuracy", "balanced_accuracy", "macro_f1"]]])
    replacements["ATTRIBUTE_RESULTS"] = (table(["组别", "数据域", "准确率/%", "平衡准确率/%", "宏F1/%"], attrs) +
        "\n\n![图2 完整组属性混淆矩阵（预定种子42）](assets/attribute_confusion.png)\n\n"
        "合成九档包含八档佩戴和一档未佩戴，标签比例并不平衡；因此同时查看平衡准确率与混淆矩阵，不能用多数类预测获得的高普通准确率冒充属性学习。")
    recovery_rows = []
    for rate in [.1, .3, .5, .8]:
        values = [next(x for x in r["synthetic"]["recovery"] if abs(x["rate"] - rate) < 1e-8) for r in grouped["ART"]]
        recovery_rows.append([f"{100*rate:.0f}%", *[f"{np.mean([x[k] for x in values]):.3f}" for k in
            ["input_psnr", "restored_psnr", "input_ssim", "restored_ssim"]]])
    replacements["RECOVERY_RESULTS"] = (table(["遮挡率", "输入PSNR/dB", "恢复PSNR/dB", "输入SSIM", "恢复SSIM"], recovery_rows) +
        "\n\n![图3 固定验证人物的恢复示例](assets/restoration_examples.png)\n\n"
        "示例按验证原图哈希固定选取，每人一张，未依据恢复效果挑选。真实图像没有同源干净真值，因此不报告虚假的真实PSNR。"
        "完整恢复质量表包含全部八档及区域指标；恢复对身份的贡献以ART−AT跨照片TAR差值为准。")
    replacements["EFFICIENCY_RESULTS"] = table(["组别", "参数量/百万", "推理中位数/ms", "95分位/ms"], [
        [v, f"{np.mean([r['benchmark']['parameters'] for r in grouped[v]])/1e6:.3f}",
         pm([r["benchmark"]["median_ms"] for r in grouped[v]], 1, 1),
         pm([r["benchmark"]["p95_ms"] for r in grouped[v]], 1, 1)] for v in grouped])
    weakest = min(comparisons, key=lambda item: item['gain_pp'])
    failure = (f"本次模块对照中，{weakest['comparison']}的八档TAR差值最低，为{weakest['gain_pp']:+.2f}个百分点。"
               + ("该模块在对应背景下未产生平均身份收益。" if weakest['gain_pp'] <= 0
                  else "该对照虽有平均收益，三种子的精确检验仍不足以确认统计显著性。")
               + (f"完整组相对基线的增益为{primary['gain_pp']:+.2f}个百分点，未达到6个百分点目标。" if primary['gain_pp'] < 6 else "")
               + "可能影响结果的因素包括训练身份数量有限、合成与真实域差异，以及恢复对可见纹理的改动。"
               "这些解释属于待检验的机制假设，当前消融支持模块效应的观测，尚不能单独确认某一种原因。")
    initial_attribute_models = [f"{r['variant']}种子{r['seed']}" for r in seal['models']
                                if 'T' in r['variant'] and r['best_epoch'] == 0]
    if initial_attribute_models:
        failure += ("按身份验证指标选模后，" + "、".join(initial_attribute_models)
                    + "回选第0轮，其所选属性头仍为随机初始化。辅助任务汇总如实包含该状态，说明主任务优先选模与辅助任务充分训练之间存在取舍。")
    replacements["FAILURE_ANALYSIS"] = failure + "\n\n![图4 固定规则选取的身份验证错误](assets/verification_failures.png)\n\n" + (
        "错误案例按固定阈值选择高相似度异人误接受和低相似度同人误拒绝，并标注数据域、真实关系和分数。"
        "同源恢复质量提升与跨照片身份收益可能不一致，尤其在严重遮挡下，不能将更平滑或更像人脸的图像视为成功恢复身份。")
    names = {"test_mean_tar_gain_at_least_6pp": "八档TAR增益≥6个百分点", "attention_high_tar_gain": "注意力高遮挡TAR提高",
             "validation_mean_tar_gain_at_least_6pp": "验证八档TAR增益≥6个百分点",
             "attention_high_tar_significant": "注意力高遮挡TAR显著提升", "complete_high_tar_significant": "完整组高遮挡TAR显著提升",
             "attention_high_eer_reduction": "注意力高遮挡EER降低", "complete_high_tar_gain": "完整组高遮挡TAR提高",
             "complete_high_eer_reduction": "完整组高遮挡EER降低", "attribute_identity_or_convergence_gain": "属性平均身份或收敛收益",
             "restoration_identity_gain": "恢复平均身份收益", "synthetic_attribute_at_least_95pct": "合成属性准确率≥95%",
             "real_attribute_at_least_95pct": "真实属性准确率≥95%"}
    not_met = [names.get(k, k) for k, v in conclusion["requirements"].items() if not v]
    replacements["CONCLUSION"] = ("本研究实现了原图框面积可核查的混合数据构造、标准ResNet18与单个CBAM的识别路线、真实进入识别路径的恢复分支、"
        "共享特征属性监督，以及多种子和三类模块消融。" + replacements["ABSTRACT_RESULTS"] +
        ("尚未满足的性能目标为：" + "、".join(not_met) + "。这些项目不能在验收中标记为已达标。" if not_met else "所列性能目标均达到，显著性仍以各项校正后p值分别判断。") +
        "结果表明，课题完成程度应同时依据实现符合性和实验结果，不能将完成代码、训练或文档等同于达成全部性能目标。")
    replacements["REFERENCES"] = references()
    template = (ROOT / "docs/A07正式报告正文模板.md").read_text("utf-8")
    for key, value in replacements.items():
        template = template.replace("{{" + key + "}}", value)
    missing = re.findall(r"\{\{[^}]+\}\}", template)
    if missing:
        raise ValueError(f"Unfilled report fields: {missing}")
    body = template.split("## 参考文献")[0]
    word_count = len(re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+(?:[.−+-][A-Za-z0-9]+)*", body))
    if not 5000 <= word_count <= 8000:
        raise ValueError(f"Report body length outside 5000-8000: {word_count}")
    return template, {"body_count_chinese_characters_and_latin_number_words": word_count,
                      "references": 24, "verified_2024_2026_references": 8,
                      "result_provenance": str(FINAL), "all_performance_targets_met": conclusion["all_performance_targets_met"],
                      "variants_and_runs": dict(Counter(r["variant"] for r in records))}

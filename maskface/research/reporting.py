from __future__ import annotations

import csv
from collections import defaultdict

import matplotlib
import numpy as np

from maskface.common import json_dump, json_load, sha256

from .data import load_manifest
from .engine import check_provenance, provenance

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROTOCOLS = {
    "lfw_official_pairs_external_threshold": "LFW 官方配对清单＋外部验证阈值（非标准十折调阈值成绩）",
    "lfw_extended_impostors_custom": "LFW 扩展不同人配对（自定义协议）",
}
METRICS = ["accuracy", "balanced_accuracy", "eer", "auc", "tar_at_validation_far_threshold",
           "actual_test_far_at_validation_threshold", "empirical_test_roc_tar_at_far_leq_target"]


def protocol_labels(cfg):
    if cfg.get("protocol") == "lfw_identity_holdout_local":
        return {"lfw_local_balanced_custom": "LFW 内部身份隔离：自定义均衡配对",
                "lfw_local_extended_custom": "LFW 内部身份隔离：自定义扩展不同人配对"}
    return PROTOCOLS


def mean_std(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "runs": len(values)}


def aggregate(results):
    grouped = defaultdict(list)
    for row in results:
        grouped[(row["protocol"], row["occlusion_rate"], row["variant"])].append(row)
    summary = []
    for (protocol, rate, variant), group in sorted(grouped.items()):
        row = {"protocol": protocol, "occlusion_rate": rate, "variant": variant, "runs": len(group)}
        for metric in METRICS:
            stats = mean_std([r[metric] for r in group])
            row[f"{metric}_mean"] = stats["mean"]
            row[f"{metric}_std"] = stats["std"]
        summary.append(row)
    differences = []
    for (protocol, rate, variant), group in sorted(grouped.items()):
        if variant == "baseline":
            continue
        baseline = {row["seed"]: row for row in grouped.get((protocol, rate, "baseline"), [])}
        if set(baseline) != {row["seed"] for row in group}:
            raise ValueError("对照组和实验组的种子不匹配，不能生成配对差值。")
        record = {"protocol": protocol, "occlusion_rate": rate, "variant": variant,
                  "comparison": f"{variant} minus baseline"}
        for metric in METRICS:
            values = [row[metric] - baseline[row["seed"]][metric] for row in group]
            record[metric] = {**mean_std(values), "paired_differences": values}
        differences.append(record)
    return summary, differences


def percent(mean, std):
    return f"{mean * 100:.2f} ± {std * 100:.2f}" if std is not None else f"{mean * 100:.2f}（仅一次）"


def plot_results(cfg, evaluation, summary):
    output = cfg["paths"]["output"]
    for protocol in protocol_labels(cfg):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for variant in cfg["variants"]:
            rows = sorted([r for r in summary if r["protocol"] == protocol and r["variant"] == variant],
                          key=lambda r: r["occlusion_rate"])
            axes[0].errorbar([r["occlusion_rate"] * 100 for r in rows],
                             [r["balanced_accuracy_mean"] * 100 for r in rows],
                             yerr=[(r["balanced_accuracy_std"] or 0) * 100 for r in rows],
                             marker="o", capsize=3, label=variant)
            rate = max(cfg["mask_rates"])
            curves = [c for c in evaluation["curves"] if c["protocol"] == protocol
                      and c["variant"] == variant and c["rate"] == rate]
            grid = np.geomspace(1e-5, 1, 250)
            samples = []
            for curve in curves:
                # Vertical ROC segments: use their upper endpoint at each distinct FAR.
                unique, starts = np.unique(curve["fpr"], return_index=True)
                upper = np.maximum.reduceat(np.asarray(curve["tpr"]), starts)
                samples.append(np.interp(grid, unique, upper))
            if samples:
                axes[1].plot(grid, np.mean(samples, axis=0), label=variant)
        axes[0].set(xlabel="Covered pixels in aligned crop (%)", ylabel="Balanced accuracy (%)")
        axes[1].set(xlabel="False accept rate", ylabel="True accept rate", xscale="log",
                    title=f"Mean ROC across seeds, coverage={max(cfg['mask_rates']):.0%}")
        for axis in axes:
            axis.grid(alpha=0.25)
            axis.legend()
        fig.tight_layout()
        fig.savefig(output / f"{protocol}.png", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            history = json_load(output / f"{variant}_seed{seed}" / "history.json")
            x = [row["epoch"] for row in history]
            label = f"{variant}/{seed}"
            axes[0].plot(x, [r["train_loss"] for r in history], label=label)
            axes[1].plot(x, [r["validation_mean_eer"] for r in history], label=label)
            axes[2].plot(x, [np.mean([m["balanced_accuracy"] for m in r["validation_by_rate"].values()])
                             for r in history], label=label)
    for axis, title in zip(axes, ["Training loss", "Validation mean EER", "Validation mean balanced accuracy"]):
        axis.set(xlabel="Epoch", title=title)
        axis.grid(alpha=0.25)
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "training_validation_curves.png", dpi=180)
    plt.close(fig)


def report(cfg):
    output = cfg["paths"]["output"]
    path = output / "evaluation.json"
    if not path.exists():
        raise FileNotFoundError("没有正式测试结果。smoke/pilot 只检查程序和硬件，不能生成识别成绩报告。")
    evaluation = json_load(path)
    if evaluation.get("formal_training_completed") is not True:
        raise ValueError("只允许汇总正式训练完成后的测试结果。")
    _, metadata = load_manifest(cfg)
    check_provenance(evaluation, provenance(cfg, metadata))
    if evaluation["frozen_sha256"] != sha256(output / "frozen.json"):
        raise ValueError("测试结果与当前固定实验不一致。")
    expected = {(p, rate, variant, seed) for p in protocol_labels(cfg) for rate in [0.0] + cfg["mask_rates"]
                for variant in cfg["variants"] for seed in cfg["seeds"]}
    actual = [(r["protocol"], r["occlusion_rate"], r["variant"], r["seed"]) for r in evaluation["results"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("测试结果缺失或重复，不能只选有利的实验生成报告。")
    summary, differences = aggregate(evaluation["results"])
    json_dump(output / "summary.json", {"summary": summary, "paired_differences": differences})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    plot_results(cfg, evaluation, summary)
    coverage = evaluation["lfw_pair_coverage"]
    local = cfg.get("protocol") == "lfw_identity_holdout_local"
    lines = ["# ResNet50 + ArcFace / CBAM 正式实验报告", "",
             f"LFW 配对使用 {coverage['used_pairs']} / {coverage['official_pairs_total']} 对。"
             "缺失/检测失败导致的跳过配对见 evaluation.json；若不足全量，不得称为完整 LFW 成绩。", "",
             "各数值为不同训练种子的均值 ± 样本标准差（百分数）；标准差不等于置信区间。"
             "所有最终判别阈值均来自 CASIA 验证身份。ROC 是测试分数的描述性统计。", ""]
    if local:
        lines = ["# ResNet50 + ArcFace / 消融本机课程实验报告", "",
                 "本次是在 AMD Ryzen 5 5500U、约 8GB 内存、CPU PyTorch 上完成的真实训练对照。"
                 "采用 LFW 内部身份隔离的小规模划分，非 CASIA 训练、非 LFW 官方基准成绩。", "",
                 f"{len(cfg['variants'])} 组模型都冻结 ImageNet 预训练 ResNet50 主干及 BatchNorm，训练投影和 ArcFace；"
                 "CA/SA/CBAM 组按配置额外训练对应注意力模块。缓存的是注意力之前的 1024×7×7 空间图，"
                 "FP16 存储、FP32 计算；未使用旧模型的 512 维特征。", "",
                 f"有效图片：{metadata['images_by_split']}；独立身份：{metadata['identities_by_split']}。"
                 "保持原课程项目的固定身份划分，该测试划分曾用于另一模型，故属于探索性课程实验。", "",
                 f"均衡协议实际使用 {coverage['used_pairs']} 对，阈值只来自本次验证身份。"
                 "均值 ± 样本标准差来自三个训练种子，不等于置信区间。", ""]
    for protocol, label in protocol_labels(cfg).items():
        lines += [f"## {label}", "", "|遮挡|模型|准确率 %|平衡准确率 %|EER %|固定验证阈值 TAR %|对应实际测试 FAR %|", "|---|---|---|---|---|---|---|"]
        for row in summary:
            if row["protocol"] != protocol:
                continue
            fields = [percent(row[f"{m}_mean"], row[f"{m}_std"]) for m in
                      ["accuracy", "balanced_accuracy", "eer", "tar_at_validation_far_threshold",
                       "actual_test_far_at_validation_threshold"]]
            lines.append(f"|{row['occlusion_rate']:.0%}|{row['variant']}|" + "|".join(fields) + "|")
        lines += ["", "同种子各消融组 − baseline 的平衡准确率差值（百分点）：", ""]
        for row in differences:
            if row["protocol"] == protocol and row["variant"] != "baseline":
                stats = row["balanced_accuracy"]
                lines.append(f"- {row['variant']}，遮挡 {row['occlusion_rate']:.0%}：{percent(stats['mean'], stats['std'])} 个百分点；"
                             "正数表示该消融组高于 baseline，负数表示更低。")
        lines += ["", f"![ROC 与遮挡对比]({protocol}.png)", ""]
    low_far_note = ("本机均衡配对仅约 500 对不同人图片，FAR=0.001 小于其经验分辨率，因此不能据此作稳定低 FAR 结论。"
                    "扩展协议使用 10000 对不同人图片，仍共享图片/身份，观测之间相关。" if local else
                    "完整官方清单仅有 3000 对不同人图片，FAR=0.001 对应约 3 次误接受，低 FAR 结果不稳定。"
                    "扩展不同人配对可提高分辨率，但属于自定义协议，且共享身份使配对相关。")
    lines += ["## 低 FAR 指标与适用范围", "",
              "summary.csv 中 empirical_test_roc_tar_at_far_leq_target 是测试 ROC 上 FAR≤0.001 的最高 TAR，"
              "用于描述结果，不用于回调模型或部署阈值。固定验证阈值对应的实际测试 FAR 已单列，不能直接写成精确 TAR@FAR=0.001。", "",
              low_far_note + "三次训练种子重复不是数据抽样置信区间。", "",
              "合成使用 MaskTheFace 的外观模板及自研透明叠加算法，并非完整 MaskTheFace 几何拟合。"
              f"遮挡百分比按对齐后整张裁剪图的像素面积计算，{max(cfg['mask_rates']):.0%} 是强遮挡压力测试；这些结果不能替代真实佩戴口罩测试。", "",
              "## 参数与耗时", "", "|模型/种子|特征网络参数量|中位延迟 ms|设备|", "|---|---|---|---|"]
    for row in evaluation["benchmarks"]:
        lines.append(f"|{row['variant']}/{row['seed']}|{row['embedding_parameters']:,}|"
                     f"{row['median_inference_ms']:.3f}|{row['device']}|")
    lines += ["", "速度口径：batch=1、FP32、预热 10 次、测量 30 次；只测特征网络，排除检测、读盘和训练分类头。", "",
              "![训练及验证曲线](training_validation_curves.png)", "",
              "不能预先认定 CBAM 必然有效；应结合配对差值、波动、不同遮挡强度及计算开销陈述结论。"]
    destination = output / "research_report.md"
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"正式报告已生成：{destination}", flush=True)

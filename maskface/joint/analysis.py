"""Frozen-model diagnostics and original figures; never used for model selection."""
from __future__ import annotations

import argparse
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from maskface.common import ROOT, json_dump, seed_everything, sha256

from .data import FOLDER, OUTPUT, legacy_rows, settings
from .engine import load_compact
from .models import JointModel

LABELS = {"baseline": "直接输入", "attention": "+注意力", "restoration": "+恢复",
          "attention_restoration": "+注意力+恢复", "joint": "+注意力+恢复+属性"}
COLORS = ["#64748b", "#ca8a04", "#16a34a", "#7c3aed", "#dc2626"]


def register():
    """Deterministic sample before any trained-model test evaluation."""
    path = ROOT / "configs/joint_diagnostics.json"
    if path.exists():
        return
    rows = json.loads((FOLDER / "fresh/manifest.json").read_text("utf-8"))
    indices = sorted(np.random.default_rng(20261127).choice(len(rows), min(100, len(rows)), replace=False).tolist())
    json_dump(path, {"sample_seed": 20261127, "sample_indices": indices,
              "manifest_sha256": sha256(FOLDER / "fresh/manifest.json"),
              "seeds": [42, 3407, 2026], "variants": ["restoration", "attention_restoration", "joint"],
              "rates": list(range(1, 9)),
              "identity_metric": "Frozen native face embedding cosine against the same-image clean target; not verification TAR.",
              "control": "Training-set average clean face composited with exactly the model-predicted soft mask.",
              "visual_selection": "First three predetermined sample indices, seed42; failure panel from worst false rejects/accepts at validation threshold.",
              "boundary_rule": "Interval with largest adjacent decline in mean ROC TAR; report seed-level interval counts. No sub-step interpolation claim."})


def model_for(variant, seed):
    path = OUTPUT / "formal" / f"{variant}_seed{seed}" / "best.pt"
    frozen = json.loads((OUTPUT / "frozen.json").read_text("utf-8"))
    record = next(x for x in frozen["runs"] if x["variant"] == variant and x["seed"] == seed)
    if sha256(path) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint differs from frozen experiment.")
    saved = torch.load(path, weights_only=True)
    model = JointModel(variant, seed).eval()
    load_compact(model, saved["model"])
    return model, saved


def diagnostics():
    seed_everything(42)
    protocol = json.loads((ROOT / "configs/joint_diagnostics.json").read_text("utf-8"))
    frozen = json.loads((OUTPUT / "frozen.json").read_text("utf-8"))
    if frozen.get("diagnostics_protocol_sha256") != sha256(ROOT / "configs/joint_diagnostics.json"):
        raise ValueError("Supplementary evaluation protocol was not frozen.")
    if frozen.get("diagnostics_code_sha256") != sha256(ROOT / "maskface/joint/analysis.py"):
        raise ValueError("Supplementary evaluation implementation differs from frozen version.")
    if protocol["manifest_sha256"] != sha256(FOLDER / "fresh/manifest.json"):
        raise ValueError("Diagnostic sample manifest changed.")
    directory = OUTPUT / "diagnostics"
    directory.mkdir(exist_ok=True)
    indices = np.asarray(protocol["sample_indices"])
    pixels = np.load(FOLDER / "fresh/pixels.npy", mmap_mode="r")
    spatial = np.load(FOLDER / "fresh/face_spatial.npy", mmap_mode="r")
    teacher = JointModel("baseline", 42).eval()
    clean = torch.from_numpy(pixels[indices, 0].astype(np.float32) / 255)
    with torch.inference_mode():
        targets = torch.cat([teacher(x, x, cached=False)["embedding"] for x in clean.split(16)])
        raw_sim = {}
        for rate in protocol["rates"]:
            values = torch.from_numpy(pixels[indices, rate].astype(np.float32) / 255)
            emb = torch.cat([teacher(x, x, cached=False)["embedding"] for x in values.split(16)])
            raw_sim[rate] = (emb * targets).sum(1).numpy()
    train_indices = [i for i, row in enumerate(legacy_rows()) if row["split"] == "train"]
    training_pixels = np.load(FOLDER / "legacy_pixels.npy", mmap_mode="r")
    mean_face = torch.from_numpy(training_pixels[train_indices, 0].astype(np.float32).mean(0)[None] / 255)
    records = []
    for variant in protocol["variants"]:
        for seed in protocol["seeds"]:
            path = directory / f"identity_{variant}_{seed}.json"
            if path.exists():
                records.extend(json.loads(path.read_text("utf-8")))
                continue
            model, _ = model_for(variant, seed)
            rows = []
            with torch.inference_mode():
                for rate in protocol["rates"]:
                    repaired, controls = [], []
                    for start in range(0, len(indices), 16):
                        ids = indices[start:start+16]
                        x = torch.from_numpy(pixels[ids, rate].astype(np.float32) / 255)
                        s = torch.from_numpy(spatial[ids, rate].astype(np.float32))
                        out = model(s, x)
                        recovered = out["restored"]
                        mask = out["mask_logit"].sigmoid()
                        control = x * (1 - mask) + mean_face * mask
                        repaired.append(teacher(recovered, recovered, cached=False)["embedding"])
                        controls.append(teacher(control, control, cached=False)["embedding"])
                    similarity = (torch.cat(repaired) * targets).sum(1).numpy()
                    control_sim = (torch.cat(controls) * targets).sum(1).numpy()
                    rows.append({"variant": variant, "seed": seed, "rate": rate / 10, "images": len(indices),
                                 "input_cosine": float(raw_sim[rate].mean()), "restored_cosine": float(similarity.mean()),
                                 "mean_fill_cosine": float(control_sim.mean()),
                                 "fraction_improved_vs_input": float(np.mean(similarity > raw_sim[rate]))})
            json_dump(path, rows)
            records.extend(rows)
            print(f"Identity preservation audit {variant}/{seed} complete", flush=True)
    pd.DataFrame(records).to_csv(directory / "identity_preservation.csv", index=False, encoding="utf-8-sig")


def setup_figures():
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})
    folder = OUTPUT / "figures"
    folder.mkdir(exist_ok=True)
    return folder


def architecture():
    from matplotlib.patches import FancyBboxPatch
    figures = setup_figures()
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set(xlim=(0, 12), ylim=(0, 6.5))
    ax.axis("off")

    def block(x, y, w, h, label, face="#eef4f7", size=13):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                     edgecolor="#55758b", facecolor=face, linewidth=1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#147d85", "lw": 1.5})

    ax.text(.15, 6.12, "A  联合模型：主干冻结，新增分支训练", fontsize=15, weight="bold", color="#193b50")
    nodes = [(0.15, 1.3, "对齐输入\n112×112"), (1.8, 1.65, "冻结前段\n896×8×8"),
             (3.8, 1.8, "注意力①\n空间残差恢复"), (6.05, 1.75, "冻结后段\n注意力②"),
             (8.25, 1.75, "池化＋投影\n残差适配"), (10.45, 1.35, "512维身份\n余弦验证")]
    for x, w, label in nodes:
        block(x, 4.95, w, .78, label)
    for (x, w, _), (next_x, _, _) in zip(nodes, nodes[1:]):
        arrow((x + w + .06, 5.34), (next_x - .06, 5.34))
    block(3.8, 3.55, 2.9, .85, "像素解码：RGB＋软掩码\n输入混合→恢复图", "#eef7ed")
    arrow((4.7, 4.89), (4.7, 4.46))
    block(7.45, 3.55, 3.2, .85, "共享池化特征→属性头\n口罩佩戴概率", "#eef7ed")
    arrow((9.12, 4.89), (9.12, 4.46))
    ax.text(.15, 3.03, "B  注意力内部：沿用CBAM统计结构，门控改为2×sigmoid", fontsize=15, weight="bold", color="#193b50")
    block(.2, 1.52, 1.15, .83, "输入 F\nC×H×W")
    block(1.8, 1.28, 3.0, 1.3, "空间平均池化／最大池化\n共享两层1×1卷积→相加\n2×sigmoid→通道权重", size=13)
    block(5.25, 1.52, 1.25, .83, "逐通道相乘\nF′=F×Mc", size=12)
    block(6.95, 1.28, 3.0, 1.3, "通道平均池化／最大池化\n拼接→7×7卷积\n2×sigmoid→空间权重", size=13)
    block(10.4, 1.52, 1.4, .83, "逐位置相乘\nF″=F′×Ms", size=12)
    for left, right in [(1.41, 1.74), (4.86, 5.19), (6.56, 6.89), (10.01, 10.34)]:
        arrow((left, 1.93), (right, 1.93))
    ax.text(6, .65, "末层零初始化→初始权重为1；干净目标与真值掩码仅用于训练监督和评价", ha="center", fontsize=13, color="#536a78")
    fig.tight_layout()
    fig.savefig(figures / "architecture.png")
    plt.close(fig)


def plots():
    architecture()
    figures = setup_figures()
    frame = pd.read_csv(OUTPUT / "results.csv")
    common = frame[frame.seed.isin(settings()["seeds"])]
    fresh = common[common.dataset == "fresh"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for variant, color in zip(settings()["variants"], COLORS):
        values = fresh[fresh.variant == variant].groupby("rate")
        for ax, metric, label in zip(axes, ["roc_tar_at_far", "eer"], ["TAR@FAR≤0.001（%）", "EER（%）"]):
            mean, std = values[metric].mean() * 100, values[metric].std() * 100
            ax.plot(mean.index * 100, mean, "o-", color=color, label=LABELS[variant], markersize=4)
            ax.fill_between(mean.index * 100, mean - std, mean + std, color=color, alpha=.1)
            ax.set(xlabel="合成遮挡比例（%）", ylabel=label, xticks=np.arange(0, 81, 10))
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=10)
    fig.suptitle("新身份测试集：三种子均值与标准差")
    fig.tight_layout()
    fig.savefig(figures / "recognition_curves.png")
    plt.close(fig)
    boundaries = []
    for variant in settings()["variants"]:
        subset = fresh[fresh.variant == variant]
        mean = subset.groupby("rate").roc_tar_at_far.mean()
        drop = -mean.diff().dropna()
        end = float(drop.idxmax())
        counts = Counter()
        for _, group in subset.groupby("seed"):
            d = -group.sort_values("rate").set_index("rate").roc_tar_at_far.diff().dropna()
            upper = round(float(d.idxmax()), 1)
            counts[f"{upper-.1:.0%}–{upper:.0%}"] += 1
        boundaries.append({"variant": variant, "largest_decline_interval": [round(end - .1, 1), end],
                           "decline_pp": float(drop.max() * 100), "seed_interval_counts": dict(counts),
                           "scope": "Descriptive largest decline at 10-percentage-point resolution; not a universal failure threshold."})
    json_dump(OUTPUT / "boundary_analysis.json", boundaries)

    recovery = pd.read_csv(OUTPUT / "restoration.csv")
    recovery = recovery[recovery.seed.isin(settings()["seeds"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for variant, color in zip(["restoration", "attention_restoration", "joint"], COLORS[2:]):
        values = recovery[recovery.variant == variant].groupby("rate").mean(numeric_only=True)
        axes[0].plot(values.index * 100, values.restored_psnr, "o-", color=color, label=LABELS[variant])
        axes[1].plot(values.index * 100, values.restored_ssim, "o-", color=color, label=LABELS[variant])
    axes[0].plot(values.index * 100, values.input_psnr, "--", color=COLORS[0], label="遮挡输入")
    axes[1].plot(values.index * 100, values.input_ssim, "--", color=COLORS[0], label="遮挡输入")
    for ax, label in zip(axes, ["PSNR（dB）", "SSIM"]):
        ax.set(xlabel="遮挡比例（%）", ylabel=label, xticks=np.arange(10, 81, 10))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=10)
    fig.suptitle("像素恢复质量：三种子均值")
    fig.tight_layout()
    fig.savefig(figures / "restoration_curves.png")
    plt.close(fig)

    records = json.loads((OUTPUT / "attributes.json").read_text("utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name, title in zip(axes, ["fresh", "real"], ["合成测试", "真实 MFR2 外测"]):
        row = next(x for x in records if x["seed"] == 42 and x["dataset"] == name)
        matrix = np.asarray(row["confusion_matrix"])
        ax.imshow(matrix / matrix.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["未佩戴", "佩戴"], yticklabels=["未佩戴", "佩戴"],
               xlabel="预测", ylabel="真实标签", title=f"{title}（seed=42）")
    fig.tight_layout()
    fig.savefig(figures / "attribute_confusion.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for variant, color in zip(settings()["variants"], COLORS):
        history = json.loads((OUTPUT / "formal" / f"{variant}_seed42/history.json").read_text("utf-8"))
        initial = json.loads((OUTPUT / "formal" / f"{variant}_seed42/initial_validation.json").read_text("utf-8"))
        validated = [x for x in history if x["validation"] is not None]
        axes[0].plot([0] + [x["epoch"] for x in validated],
                     [initial["mean_masked_tar"] * 100] + [x["validation"]["mean_masked_tar"] * 100 for x in validated],
                     color=color, label=LABELS[variant])
        axes[1].plot([x["epoch"] for x in history], [x["train_loss"] for x in history], color=color)
    axes[0].set(xlabel="训练轮数", ylabel="验证平均遮挡 TAR（%）")
    axes[1].set(xlabel="训练轮数", ylabel="各自目标函数值（不跨模型比较绝对大小）")
    axes[0].legend(fontsize=10)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("训练与验证轨迹（seed=42；模型选择含第0轮）")
    fig.tight_layout()
    fig.savefig(figures / "training_curves.png")
    plt.close(fig)


def panels():
    seed_everything(42)
    figures = setup_figures()
    model, saved = model_for("joint", 42)
    protocol = json.loads((ROOT / "configs/joint_diagnostics.json").read_text("utf-8"))
    pixels = np.load(FOLDER / "fresh/pixels.npy", mmap_mode="r")
    spatial = np.load(FOLDER / "fresh/face_spatial.npy", mmap_mode="r")
    selected = protocol["sample_indices"][:3]
    fig, axes = plt.subplots(6, 5, figsize=(9, 11))
    examples = [(i, rate) for i in selected for rate in [3, 7]]
    with torch.inference_mode():
        for row, (i, rate) in enumerate(examples):
            image = torch.from_numpy(pixels[i:i+1, rate].astype(np.float32) / 255)
            features = torch.from_numpy(spatial[i:i+1, rate].astype(np.float32))
            attention = []
            handle = model.att3.spatial.register_forward_hook(lambda m, args, out: attention.append(2 * out.sigmoid()))
            result = model(features, image)
            handle.remove()
            values = [pixels[i, 0].transpose(1, 2, 0), pixels[i, rate].transpose(1, 2, 0),
                      result["restored"][0].permute(1, 2, 0).numpy(), result["mask_logit"][0, 0].sigmoid().numpy(),
                      attention[0][0, 0].numpy()]
            for col, value in enumerate(values):
                axes[row, col].imshow(value, cmap="gray" if col == 3 else "coolwarm" if col == 4 else None,
                                      vmin=0 if col >= 3 else None, vmax=2 if col == 4 else 1 if col == 3 else None)
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                if row == 0:
                    axes[row, col].set_title(["干净目标", "遮挡输入", "像素恢复", "预测区域", "空间注意力"][col])
            axes[row, 0].set_ylabel(f"样本{i}\n遮挡{rate*10}%")
    fig.suptitle("预先固定样例：恢复结果为估计，不代表真实面部细节")
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(figures / "recovery_examples.png")
    plt.close(fig)
    score_file = np.load(OUTPUT / "evaluation/pair_scores/fresh_joint_42.npz")
    pairs, labels = score_file["pairs"], score_file["labels"]
    threshold = saved["validation"]["thresholds"]["far"]
    failures = []
    for rate in [3, 5, 7]:
        scores = score_file[f"rate_{rate}"]
        for truth, name in [(1, "误拒"), (0, "误接收")]:
            ids = np.flatnonzero((labels == truth) & ((scores < threshold) if truth else (scores >= threshold)))
            if not len(ids):
                continue
            index = int(ids[np.argmin(scores[ids]) if truth else np.argmax(scores[ids])])
            failures.append({"type": name, "rate": rate, "pair": pairs[index].tolist(), "score": float(scores[index]),
                             "threshold": threshold})
    json_dump(OUTPUT / "failure_cases.json", failures)
    if failures:
        panel_rows = (len(failures) + 1) // 2
        fig, axes = plt.subplots(panel_rows, 4, figsize=(10, 2.5 * panel_rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for index, item in enumerate(failures):
            row, offset = index // 2, (index % 2) * 2
            a, b = item["pair"]
            for col, (i, rate) in enumerate([(a, 0), (b, item["rate"])]):
                axes[row, offset + col].imshow(pixels[i, rate].transpose(1, 2, 0))
            axes[row, offset].set_title(f"{item['type']} · 遮挡{item['rate']*10}%", fontsize=12)
            axes[row, offset + 1].set_title(f"分数{item['score']:.3f}\n阈值{threshold:.3f}", fontsize=11)
        fig.tight_layout()
        fig.savefig(figures / "failure_examples.png")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register", "diagnostics", "plots", "panels", "all"])
    args = parser.parse_args()
    if args.command == "all":
        diagnostics()
        plots()
        panels()
    else:
        globals()[args.command]()

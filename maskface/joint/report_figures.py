"""Document-only formatting of frozen results; evaluation artifacts stay intact."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from maskface.common import json_dump, sha256

from .data import OUTPUT


def format_confusion_matrix(destination):
    source = OUTPUT / "attributes.json"
    records = json.loads(source.read_text("utf-8"))
    with plt.rc_context({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 12, "savefig.dpi": 180}):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, name, title in zip(axes, ["fresh", "real"], ["合成测试", "真实 MFR2 外测"]):
            row = next(r for r in records if r["seed"] == 42 and r["dataset"] == name)
            matrix = np.asarray(row["confusion_matrix"])
            proportions = matrix / matrix.sum(1, keepdims=True)
            ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                            color="white" if proportions[i, j] > .5 else "black", weight="bold")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["未佩戴", "佩戴"], yticklabels=["未佩戴", "佩戴"],
                   xlabel="预测", ylabel="真实标签", title=f"{title}（seed=42）")
        fig.tight_layout()
        fig.savefig(destination / "figures/attribute_confusion.png")
        plt.close(fig)
    json_dump(destination / "过程与依据/图表排版记录.json", {
        "figure": "figures/attribute_confusion.png", "source_sha256": sha256(source),
        "scope": "Contrast-only document rendering: white counts on dark cells; identical seed42 confusion matrices and row normalization.",
        "original_evaluation_figure_preserved": str(OUTPUT / "figures/attribute_confusion.png")})

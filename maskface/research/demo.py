from __future__ import annotations

import time

import torch

from maskface.common import json_dump, json_load, seed_everything, sha256
from maskface.vision import FaceDetector, open_rgb

from .config import signature
from .images import to_tensor
from .models import build_experiment


class ResearchService:
    def __init__(self, cfg):
        seed_everything(42, threads=cfg["train"].get("threads", 4))
        self.cfg = cfg
        self.seed = cfg["seeds"][0]  # Prespecified demo seed; never selected by test accuracy.
        self.models, self.thresholds = {}, {}
        self.detector = None
        frozen = json_load(cfg["paths"]["output"] / "frozen.json")
        if frozen["config_signature"] != signature(cfg):
            raise ValueError("演示配置与已完成的实验不一致，请使用对应的配置文件。")
        for variant in cfg["variants"]:
            path = cfg["paths"]["output"] / f"{variant}_seed{self.seed}" / "best.pt"
            match = next(r for r in frozen["runs"] if r["variant"] == variant and r["seed"] == self.seed)
            if sha256(path) != match["checkpoint_sha256"]:
                raise ValueError("演示模型与已固定的实验模型不一致。")
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model, _ = build_experiment(cfg, variant, len(saved["class_ids"]), self.seed, load_pretrained=False)
            model.load_state_dict(saved["model"])
            model.eval().requires_grad_(False)
            self.models[variant] = model
            self.thresholds[variant] = saved["validation"]["threshold"]
            del saved

    def compare(self, first, second, input_mode="自动检测普通照片"):
        if first is None or second is None:
            raise ValueError("请先选择两张照片。")
        started = time.perf_counter()
        images = []
        for index, source in enumerate([first, second], 1):
            try:
                if input_mode == "已对齐的人脸样例":
                    image = open_rgb(source)
                else:
                    if self.detector is None:
                        self.detector = FaceDetector(.9)
                    image, _, _, _ = self.detector.face(source)
                images.append(image.resize((self.cfg["image_size"], self.cfg["image_size"])))
            except (ValueError, OSError) as error:
                raise ValueError(f"第 {index} 张图片：{error}") from error
        batch = torch.stack([to_tensor(image, self.cfg) for image in images])
        rows = []
        with torch.inference_mode():
            for variant, model in self.models.items():
                features = model(batch)
                score = float((features[0] * features[1]).sum().clamp(-1, 1))
                threshold = self.thresholds[variant]
                rows.append({"variant": variant, "similarity": score, "threshold": threshold,
                             "same_person": score >= threshold, "seed": self.seed})
        return images, {"predictions": rows, "seconds": time.perf_counter() - started,
                        "note": "相似度不是正确概率；各组分别使用自己在验证集上确定的门槛。"}


def build_app(cfg):
    import gradio as gr

    service = ResearchService(cfg)

    def predict(first, second, input_mode):
        try:
            aligned, result = service.compare(first, second, input_mode)
        except ValueError as error:
            raise gr.Error(str(error)) from error
        lines = ["|方法|判断|相似度|验证集门槛|", "|---|---|---|---|"]
        for row in result["predictions"]:
            names = {"baseline": "ResNet50 基线", "ca": "仅通道注意力",
                     "sa": "仅空间注意力", "cbam": "完整 CBAM"}
            name = names.get(row["variant"], row["variant"])
            decision = "同一人" if row["same_person"] else "不同人"
            lines.append(f"|{name}|{decision}|{row['similarity']:.4f}|{row['threshold']:.4f}|")
        lines += ["", f"本次耗时 {result['seconds']:.2f} 秒。相似度是比较分数，不是判断正确的概率。"]
        return aligned[0], aligned[1], "\n".join(lines), result

    with gr.Blocks(title="CBAM 口罩遮挡人脸验证", theme=gr.themes.Soft(primary_hue="teal")) as app:
        gr.Markdown("# 口罩遮挡下的人脸身份验证\n比较同一对照片，查看四组消融模型的判断。至少一张未戴口罩的正面照片更适合本实验。")
        with gr.Row():
            first = gr.Image(type="pil", sources=["upload"], label="参考照片", height=280)
            second = gr.Image(type="pil", sources=["upload"], label="待比较照片", height=280)
        mode = gr.Radio(["自动检测普通照片", "已对齐的人脸样例"], value="自动检测普通照片", label="图片类型")
        samples = cfg["paths"]["output"] / "demo_samples"
        if (samples / "reference.png").exists():
            gr.Examples([[str(samples / "reference.png"), str(samples / name), "已对齐的人脸样例"]
                         for name in ["same_person.png", "different_person.png", "synthetic_mask.png"]],
                        [first, second, mode], label="固定公开样例：同人、不同人、同人合成口罩（可能误判）", cache_examples=False)
        button = gr.Button("同时比较四种方法", variant="primary")
        result = gr.Markdown("选择两张照片后开始比较。")
        with gr.Row():
            left = gr.Image(label="实际比较的人脸一", height=200)
            right = gr.Image(label="实际比较的人脸二", height=200)
        raw = gr.JSON(visible=False)
        gr.Markdown("本演示使用本机真实训练的固定种子模型。研究基于小规模 LFW 身份隔离与合成口罩；真实佩戴、侧脸和模糊图片可能误判。")
        button.click(predict, [first, second, mode], [left, right, result, raw], api_name="compare", concurrency_limit=1)
    return app


def smoke_demo(cfg):
    service = ResearchService(cfg)
    samples = cfg["paths"]["output"] / "demo_samples"
    records = []
    for name in ["same_person.png", "different_person.png", "synthetic_mask.png"]:
        _, result = service.compare(samples / "reference.png", samples / name, "已对齐的人脸样例")
        if not all(-1 <= r["similarity"] <= 1 for r in result["predictions"]):
            raise ValueError("演示分数无效。")
        records.append({"sample": name, **result})
    json_dump(cfg["paths"]["output"] / "demo_smoke.json", records)
    print("四组模型的同人、不同人、合成口罩样例调用完成；结果记录于 demo_smoke.json。", flush=True)

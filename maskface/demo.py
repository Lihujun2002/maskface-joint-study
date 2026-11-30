from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import ImageDraw, ImageFont

from .common import json_load, sha256
from .model import restore_adapter
from .vision import FaceDetector, FaceEncoder


class VerificationService:
    def __init__(self, cfg):
        path = cfg["paths"]["artifacts"] / "selection.json"
        if not path.exists():
            raise FileNotFoundError("尚未完成验证，请先运行 train、evaluate，再启动演示。")
        self.selection = json_load(path)
        if self.selection["checkpoint_sha256"] != sha256(cfg["paths"]["checkpoint"]):
            raise ValueError("模型更新后需要重新 evaluate，才能使用匹配的判断门槛。")
        if self.selection["weights_sha256"] != sha256(cfg["paths"]["weights"]):
            raise ValueError("人脸模型与实验结果不匹配，请重新运行实验。")
        self.adapter, _ = restore_adapter(cfg)
        self.detector = FaceDetector(cfg["min_detection_probability"])
        self.encoder = FaceEncoder(cfg["paths"]["weights"])

    def predict(self, first, second, mode="自动选择"):
        if first is None or second is None:
            raise ValueError("请先上传两张照片。")
        started = time.perf_counter()
        observations = []
        for number, image in enumerate([first, second], 1):
            try:
                observations.append(self.detector.face(image))
            except (ValueError, OSError) as error:
                raise ValueError(f"第 {number} 张照片：{error}") from error
        features = self.encoder.encode([item[0] for item in observations])
        with torch.inference_mode():
            corrected, logits = self.adapter(torch.from_numpy(features))
        statuses = ["戴口罩" if p >= 0.5 else "未戴口罩" for p in logits.sigmoid().tolist()]
        model = {"基础方法": "baseline", "遮挡修正方法": "adapted"}.get(mode, self.selection["selected"])
        embeddings = features if model == "baseline" else corrected.numpy()
        score = float((embeddings[0] * embeddings[1]).sum().clip(-1, 1))
        threshold = self.selection["thresholds"][model]
        decision = "判断为同一人" if score >= threshold else "判断为不同人"
        elapsed = time.perf_counter() - started
        font_path = Path("C:/Windows/Fonts/msyh.ttc")
        font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
        annotated = []
        for (_, image, box, _), status in zip(observations, statuses):
            image = image.copy()
            draw = ImageDraw.Draw(image)
            draw.rectangle(box, outline=(15, 142, 140), width=3)
            label = status if font_path.exists() else ("Mask" if status == "戴口罩" else "No mask")
            draw.text((max(0, box[0]), max(0, box[1] - 25)), label, fill=(15, 142, 140), font=font,
                      stroke_width=1, stroke_fill="white")
            annotated.append(image)
        name = "基础方法" if model == "baseline" else "遮挡修正方法"
        text = (f"### {decision}\n\n照片一：**{statuses[0]}**　｜　照片二：**{statuses[1]}**\n\n"
                f"相似度 **{score:.3f}**　｜　判断门槛 **{threshold:.3f}**\n\n"
                f"使用{name}，本次耗时 {elapsed:.2f} 秒。\n\n"
                "相似度是比较分数，不是身份正确的概率。结果仅供本课题演示。")
        return annotated[0], annotated[1], text


def build_app(cfg):
    import gradio as gr

    service = VerificationService(cfg)

    def predict(first, second, mode):
        try:
            return service.predict(first, second, mode)
        except ValueError as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="口罩遮挡下的人脸身份验证", theme=gr.themes.Soft(primary_hue="teal")) as app:
        gr.Markdown("# 口罩遮挡下的人脸身份验证\n上传两张单人人脸照片，比较身份并查看口罩状态。建议至少一张照片未戴口罩。")
        with gr.Row():
            first = gr.Image(type="pil", label="照片一", sources=["upload"], height=300)
            second = gr.Image(type="pil", label="照片二", sources=["upload"], height=300)
        mode = gr.Radio(["自动选择", "基础方法", "遮挡修正方法"], value="自动选择", label="比较方法")
        samples = cfg["paths"]["artifacts"] / "demo_samples"
        if (samples / "reference.jpg").exists():
            examples = [
                [str(samples / "reference.jpg"), str(samples / "same_person.jpg"), "自动选择"],
                [str(samples / "reference.jpg"), str(samples / "different_person.jpg"), "自动选择"],
                [str(samples / "reference.jpg"), str(samples / "synthetic_mask.png"), "自动选择"],
            ]
            if (samples / "working_example.json").exists():
                examples.insert(0, [str(samples / "working_reference.jpg"), str(samples / "working_mask.png"), "自动选择"])
            gr.Examples(examples, [first, second, mode],
                        label="公开演示样例（包含合成口罩；样例可能出现误判）", cache_examples=False)
        button = gr.Button("开始判断", variant="primary")
        result = gr.Markdown("上传照片后点击“开始判断”。自动选择使用验证集表现较好的方法。")
        with gr.Row():
            output_first = gr.Image(label="照片一检测结果", height=300)
            output_second = gr.Image(label="照片二检测结果", height=300)
        gr.Markdown("本课题主要使用合成口罩训练与评估；真实口罩、严重侧脸或模糊照片可能出现误判。")
        button.click(predict, [first, second, mode], [output_first, output_second, result], api_name="verify", concurrency_limit=1)
    return app

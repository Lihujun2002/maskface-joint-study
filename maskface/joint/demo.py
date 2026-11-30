"""Local five-minute demonstration of the frozen, validation-selected joint model."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from maskface.common import ROOT, seed_everything, sha256
from maskface.research.images import STYLES, MaskRenderer
from maskface.vision import FaceDetector

from .data import OUTPUT
from .engine import load_compact
from .models import JointModel


@lru_cache(maxsize=1)
def runtime():
    seed_everything(42)
    if not (OUTPUT / "frozen.json").exists():
        raise RuntimeError("正式实验尚未冻结，请完成训练和评估后再运行演示。")
    frozen = json.loads((OUTPUT / "frozen.json").read_text("utf-8"))
    models = {}
    for variant in ["baseline", "joint"]:
        checkpoint = OUTPUT / "formal" / f"{variant}_seed42" / "best.pt"
        registered = next(row for row in frozen["runs"] if row["variant"] == variant and row["seed"] == 42)
        if sha256(checkpoint) != registered["checkpoint_sha256"]:
            raise RuntimeError("演示模型与冻结的实验模型不一致，请核查交付文件。")
        saved = torch.load(checkpoint, weights_only=True)
        model = JointModel(variant, 42).eval()
        load_compact(model, saved["model"])
        models[variant] = (model, saved["validation"]["thresholds"])
    return models, FaceDetector(), MaskRenderer(ROOT / "data/research/assets")


def align(image, detector):
    # Match fresh/real evaluation exactly: five-point 160 crop, then bilinear 112.
    crop, _, _, _ = detector.face(image)
    return crop.resize((112, 112), Image.Resampling.BILINEAR)


def tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy()[None] / 255)


def to_image(value):
    return Image.fromarray((value.detach().cpu().squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8))


def compare(reference, probe, rate=0, style="surgical"):
    if reference is None or probe is None:
        raise ValueError("请先提供参考照片和待验证照片。")
    models, detector, renderer = runtime()
    reference, probe = align(reference, detector), align(probe, detector)
    measured = 0.
    if rate:
        probe, measured = renderer.render(probe, style, float(rate) / 100, 20261127)
    a, b = tensor(reference), tensor(probe)
    results, attention = {}, []
    for variant, (model, thresholds) in models.items():
        handle = None
        if variant == "joint":
            handle = model.att3.spatial.register_forward_hook(
                lambda module, inputs, output: attention.append((2 * output.sigmoid()).detach()))
        try:
            with torch.inference_mode():
                first = model(a, a, cached=False)
                second = model(b, b, cached=False)
        finally:
            if handle:
                handle.remove()
        score = float((first["embedding"] * second["embedding"]).sum())
        results[variant] = {"score": score, "threshold": thresholds["far"],
                            "decision": "通过同一人验证" if score >= thresholds["far"] else "未通过同一人验证"}
        if variant == "joint":
            restored = to_image(second["restored"])
            probability = float(second["attribute"].sigmoid())
            mask = second["mask_logit"].sigmoid()
            mask_image = Image.fromarray((mask.squeeze().numpy() * 255).round().astype(np.uint8))
    heat = attention[-1].squeeze().numpy()
    # Fixed [0,2] scale retains comparability across images.
    heat = np.asarray(Image.fromarray(heat.astype(np.float32)).resize((112, 112), Image.Resampling.BILINEAR)) / 2
    color = np.stack([heat, np.zeros_like(heat), 1 - heat], -1)
    overlay = Image.fromarray(np.uint8(np.clip(.6 * np.asarray(probe) + .4 * color * 255, 0, 255)))
    lines = [f"口罩属性：{'佩戴' if probability >= .5 else '未佩戴'}；模型概率 {probability:.1%}。",
             f"直接输入：相似度 {results['baseline']['score']:.4f}；{results['baseline']['decision']}。",
             f"联合模型：相似度 {results['joint']['score']:.4f}；{results['joint']['decision']}。",
             f"联合模型阈值：{results['joint']['threshold']:.4f}（在验证集按 FAR≤0.001 校准）。",
             "恢复图是模型生成的估计，不能证明被遮住部分的真实长相。真实照片上的误接受率见实验报告。"]
    if rate:
        lines.insert(0, f"合成目标 {rate:.0f}%；实际覆盖对齐区域 {measured:.1%}。")
    return reference, probe, restored, mask_image, overlay, "\n\n".join(lines), results


def build_app():
    import gradio as gr

    with gr.Blocks(title="A07 口罩人脸识别与恢复") as app:
        gr.Markdown("# 口罩遮挡下的人脸识别与恢复\n上传两张照片，比较直接输入与联合模型。遮挡比例可按 10% 步长调整。")
        with gr.Row():
            reference = gr.Image(type="pil", label="参考照片")
            probe = gr.Image(type="pil", label="待验证照片")
        with gr.Row():
            rate = gr.Slider(0, 80, value=0, step=10, label="额外合成遮挡比例（真实口罩照片设为 0）")
            style = gr.Dropdown(list(STYLES), value="surgical", label="合成口罩类型")
        button = gr.Button("识别并恢复", variant="primary")
        with gr.Row():
            ref_crop = gr.Image(label="对齐后的参考人脸")
            input_crop = gr.Image(label="实际输入")
            restored = gr.Image(label="模型恢复结果")
        with gr.Row():
            mask = gr.Image(label="预测遮挡区域（白色较高）")
            attention = gr.Image(label="空间注意力（红色权重高、蓝色低）")
        report = gr.Markdown()
        detail = gr.JSON(label="验证分数与阈值")
        button.click(compare, [reference, probe, rate, style],
                     [ref_crop, input_crop, restored, mask, attention, report, detail], api_name="compare")
        samples = ROOT / "demo_samples"
        if (samples / "reference.jpg").exists():
            gr.Examples([[str(samples / "reference.jpg"), str(samples / "same_person.jpg"), 50, "surgical"],
                         [str(samples / "reference.jpg"), str(samples / "different_person.jpg"), 50, "surgical"]],
                        [reference, probe, rate, style], label="演示样例：同一人 / 不同人")
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        paths = ROOT / "demo_samples"
        output = compare(Image.open(paths / "reference.jpg"), Image.open(paths / "same_person.jpg"), 50)
        print(json.dumps(output[-1], ensure_ascii=False, indent=2))
    else:
        build_app().queue().launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False, show_error=True)

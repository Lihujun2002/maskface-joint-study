"""Two-photo identity verification using the sealed A07 model and threshold."""
from __future__ import annotations

import argparse
import time

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageOps

from maskface.common import ROOT, sha256

from .data import ASSETS, OUTPUT
from .final_evaluation import fixed_threshold, model_from_record
from .final_protocol import read, verify_seal
from .geometry import BBoxMaskRenderer, align, alignment_matrix


class Verifier:
    def __init__(self, development=None, bundle=None):
        # Third-party MTCNN implementation: facenet-pytorch 2.6.0, MIT.
        # https://github.com/timesler/facenet-pytorch ; see revision/attribution.py.
        from facenet_pytorch import MTCNN

        torch.set_num_threads(4)
        self.examples = []
        if development and bundle:
            raise ValueError("Choose either a development model or a frozen bundle")
        if bundle:
            payload = read(bundle)
            if payload.get("status") != "exported_from_sealed_final_model":
                raise ValueError("The demo bundle is not a sealed final export")
            record = payload["model"]
            if sha256(ROOT / record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError("The bundled model checksum does not match")
            self.status = "正式冻结模型：完整组 ART，固定种子 42；实验指标见技术报告。"
            self.examples = [[str(ROOT / row[0]), str(ROOT / row[1]), row[2]] for row in payload.get("examples", [])]
        elif development:
            folder = OUTPUT / "small_development" / development
            spec = read(folder / "specification.json")
            checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            if "mean_tar" not in checkpoint["validation"]:
                raise ValueError("Recovery preparation alone is not an identity verification checkpoint")
            record = {"checkpoint": str((folder / "best.pt").relative_to(ROOT)),
                      "variant": spec["arguments"]["variant"], "seed": spec["arguments"]["seed"],
                      "source_specification": spec, "validation": checkpoint["validation"]}
            self.status = f"开发验证模型（{record['variant']}组）：用于检查界面与计算流程，尚非最终验收结果。"
        else:
            records = verify_seal()["models"]
            # Fixed before test scores: never choose a lucky seed on the test set.
            record = next(r for r in records if r["variant"] == "ART" and r["seed"] == 42)
            self.status = "正式冻结模型：完整组 ART，固定种子 42。"
        self.model = model_from_record(record)
        self.threshold = fixed_threshold(record["validation"])
        self.checkpoint_sha256 = sha256(ROOT / record["checkpoint"])
        self.detector = MTCNN(keep_all=True, device="cpu", min_face_size=20)
        self.renderer = BBoxMaskRenderer(ASSETS)

    def detect(self, source):
        if source is None:
            raise ValueError("请先提供一张参考照片和一张待验证照片。")
        original = ImageOps.exif_transpose(source).convert("RGB")
        if min(original.size) < 32:
            raise ValueError("照片尺寸过小，请使用包含完整人脸的原图。")
        scale = min(max(1., 160 / min(original.size)), 512 / max(original.size))
        image = original.resize(tuple(round(x * scale) for x in original.size), Image.Resampling.BILINEAR)
        boxes, probabilities, points = self.detector.detect(image, landmarks=True)
        valid = [] if boxes is None else np.flatnonzero(np.asarray(probabilities) >= .9)
        if len(valid) != 1:
            raise ValueError(f"需要恰好一张清晰人脸，当前检测到 {len(valid)} 张。请更换照片。")
        i = valid[0]
        scales = np.asarray(image.size) / np.asarray(original.size)
        box = (boxes[i].reshape(2, 2) / scales).reshape(-1)
        landmarks = points[i] / scales
        if min(box[2:] - box[:2]) < 32 or np.linalg.norm(landmarks[1] - landmarks[0]) < 8:
            raise ValueError("原图中的有效人脸过小，无法可靠对齐。请换用更清晰的照片。")
        matrix = alignment_matrix(landmarks)
        source_coverage = float((np.asarray(align(Image.new("L", original.size, 255), matrix)) >= 128).mean())
        if source_coverage < .5:
            raise ValueError("对齐后有效原图区域不足，请使用包含完整人脸的照片。")
        return original, box, landmarks, matrix

    def verify(self, reference, probe, synthetic_rate=0):
        started = time.perf_counter()
        left = self.detect(reference)
        right = self.detect(probe)
        reference_face = align(left[0], left[3])
        image, box, landmarks, matrix = right
        synthetic_rate = int(synthetic_rate)
        if synthetic_rate not in range(0, 81, 10):
            raise ValueError("合成遮挡只能选择 0%、10% 至 80%。")
        measured = None
        if synthetic_rate:
            image, _, area = self.renderer.render(image, box, landmarks, synthetic_rate / 100, 20261128)
            measured = area["measured_bbox_rate"]
        probe_face = align(image, matrix)
        batch = torch.from_numpy(np.stack([np.asarray(reference_face), np.asarray(probe_face)]).transpose(0, 3, 1, 2).astype(np.float32) / 255)
        inference_started = time.perf_counter()
        with torch.inference_mode():
            result = self.model(batch)
        inference_ms = (time.perf_counter() - inference_started) * 1000
        similarity = float((result["embedding"][0] * result["embedding"][1]).sum())
        verdict = "判为同一人" if similarity >= self.threshold else "未通过同一人验证"
        restored = result["restoration"]
        restored_image = Image.fromarray((restored["image"][1].clamp(0, 1).numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)) if restored is not None else probe_face
        attribute = "当前对照组未启用属性分支。"
        if result["attribute"] is not None:
            probability = float(result["attribute"][1].sigmoid())
            attribute = f"口罩属性：{'佩戴' if probability >= .5 else '未佩戴'}；输出概率 {probability:.3f}。"
        area_text = f"合成遮挡：目标 {synthetic_rate}%，原图检测框内实测 {measured * 100:.2f}%。" if measured is not None else "使用输入照片；未估计真实口罩的面积比例。"
        detail = (f"### {verdict}\n\n余弦相似度 **{similarity:.4f}**；固定验证阈值 **{self.threshold:.4f}**。"
                  f"\n\n{attribute}\n\n{area_text}\n\n两张照片模型推理 {inference_ms:.0f} ms；"
                  f"含检测总耗时 {(time.perf_counter() - started) * 1000:.0f} ms。"
                  "\n\n阈值由独立验证集确定；相似度不是身份正确概率。恢复图仅是模型预测，不代表真实被遮挡面容。")
        return detail, reference_face, probe_face, restored_image


def build_ui(verifier):
    with gr.Blocks(title="A07 · 遮挡人脸身份验证") as app:
        gr.Markdown("# 遮挡人脸身份验证\n上传两张照片，验证是否为同一人；恢复图与口罩属性作为辅助展示。")
        gr.Markdown(verifier.status)
        with gr.Row():
            reference = gr.Image(type="pil", label="参考照片（建议清晰无遮挡）")
            probe = gr.Image(type="pil", label="待验证照片")
        with gr.Accordion("合成遮挡实验（请使用原本无遮挡的待验证照片）", open=False):
            rate = gr.Slider(0, 80, value=0, step=10, label="目标遮挡比例（%，0 表示不添加）")
            gr.Markdown("比例以原始人脸检测框面积计算。真实口罩照片直接验证即可。")
        button = gr.Button("开始身份验证", variant="primary")
        if verifier.examples:
            with gr.Accordion("选择验证集样例",open=False):
                gr.Examples(verifier.examples, inputs=[reference,probe,rate], cache_examples=False,
                            label="选择规则和真实关系见演示样例说明")
        result = gr.Markdown()
        with gr.Row():
            left = gr.Image(label="参考人脸", interactive=False)
            right = gr.Image(label="待验证人脸", interactive=False)
            restored = gr.Image(label="恢复结果（送入身份识别）" if verifier.model.restorer is not None else "未启用恢复（直接输入）", interactive=False)

        def callback(*args):
            try:
                return verifier.verify(*args)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        button.click(callback, inputs=[reference, probe, rate], outputs=[result, left, right, restored], concurrency_limit=1)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", help="Explicit validation-only checkpoint for interface checks")
    parser.add_argument("--bundle", help="Portable model manifest exported from the final seal")
    parser.add_argument("--port", type=int, default=7863)
    args = parser.parse_args()
    build_ui(Verifier(args.development, args.bundle)).queue().launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False)

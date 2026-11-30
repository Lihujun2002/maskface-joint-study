from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys

from .common import ROOT, json_dump, load_config, seed_everything


def main():
    parser = argparse.ArgumentParser(description="口罩遮挡人脸验证：逐步运行课程实验")
    parser.add_argument("--config", default=None, help="自定义 YAML 配置路径")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [("doctor", "检查环境"), ("download", "下载公开数据及预训练权重"),
                            ("prepare", "划分身份、对齐人脸、生成遮挡图"), ("extract", "缓存人脸特征"),
                            ("train", "训练轻量模块"), ("evaluate", "验证集选型与独立测试"),
                            ("report", "生成真实结果报告和图表"), ("package", "打包代码、模型与实验成果")]:
        sub.add_parser(name, help=help_text)
    demo = sub.add_parser("demo", help="启动本地演示网页")
    demo.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"], cfg["threads"])
    if args.command == "doctor":
        import torch

        packages = {name: importlib.metadata.version(name) for name in
                    ["torch", "torchvision", "facenet-pytorch", "numpy", "Pillow", "scikit-learn", "gradio"]}
        info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                "torch_cuda_available": torch.cuda.is_available(), "device_used": "cpu",
                "threads": torch.get_num_threads(), "dependencies": packages}
        json_dump(cfg["paths"]["artifacts"] / "environment.json", info)
        for key, value in info.items():
            print(f"{key}: {value}")
        print(f"项目目录：{ROOT}")
    elif args.command == "download":
        from .download import download
        download(cfg)
    elif args.command in {"prepare", "extract"}:
        from . import data
        getattr(data, args.command)(cfg)
    elif args.command == "train":
        from .training import train
        train(cfg)
    elif args.command == "evaluate":
        from .evaluation import evaluate
        evaluate(cfg)
    elif args.command == "report":
        from .reporting import report
        report(cfg)
    elif args.command == "package":
        from .packaging import package
        package(cfg)
    elif args.command == "demo":
        from .demo import build_app
        build_app(cfg).launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"操作未完成：{error}", file=sys.stderr)
        sys.exit(2)

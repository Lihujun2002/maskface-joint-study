from __future__ import annotations

import argparse
import sys

from .config import load_config


def main():
    parser = argparse.ArgumentParser(description="口罩遮挡人脸验证：ResNet50 + ArcFace / CBAM 正式实验")
    parser.add_argument("--config", help="配置 YAML 路径；放在子命令前")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ["assets", "identity-template", "audit", "freeze", "report", "status", "prepare-local", "cache", "benchmark-local", "deliver", "demo-smoke", "package-local"]:
        commands.add_parser(name)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--detector-device", choices=["cpu", "cuda"], default="cpu")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--device", default="cpu")
    preview = commands.add_parser("preview", help="查看四类模板在不同遮挡比例下的实际外观")
    preview.add_argument("--image", required=True, help="一张原始人脸照片路径")
    pilot = commands.add_parser("pilot", help="用真实训练批次测耗时和显存，不生成正式模型成绩")
    pilot.add_argument("--device", default="cuda")
    pilot.add_argument("--steps", type=int, default=20)
    train = commands.add_parser("train")
    train.add_argument("--variant", required=True, choices=["baseline", "ca", "sa", "cbam"])
    train.add_argument("--seed", required=True, type=int)
    train.add_argument("--device", default="cuda")
    train.add_argument("--resume", action="store_true")
    run = commands.add_parser("run", help="数据准备和 GPU 试跑完成后，按配置依次训练、固定、测试、出报告")
    run.add_argument("--device", default="cuda")
    run.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--device", default="cuda")
    demo = commands.add_parser("demo")
    demo.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
        if args.command == "assets":
            from .assets import download_assets
            download_assets(cfg)
        elif args.command == "prepare-local":
            from .local_data import prepare_local
            prepare_local(cfg)
        elif args.command in {"cache", "benchmark-local"}:
            from .cache import benchmark, prepare_cache
            if args.command == "cache":
                prepare_cache(cfg)
            else:
                benchmark(cfg)
        elif args.command == "identity-template":
            from .protocol import identity_template
            identity_template(cfg)
        elif args.command == "audit":
            from .protocol import audit
            audit(cfg)
        elif args.command == "prepare":
            from .data import prepare
            prepare(cfg, args.detector_device)
        elif args.command in {"smoke", "pilot", "status", "preview"}:
            from . import checks
            if args.command == "smoke":
                checks.smoke(cfg, args.device)
            elif args.command == "pilot":
                checks.pilot(cfg, args.device, args.steps)
            elif args.command == "preview":
                checks.preview(cfg, args.image)
            else:
                checks.status(cfg)
        elif args.command == "report":
            from .reporting import report
            report(cfg)
        elif args.command == "deliver":
            from .delivery import deliver
            deliver(cfg)
        elif args.command == "package-local":
            from .delivery import package
            package(cfg)
        elif args.command in {"demo", "demo-smoke"}:
            from .demo import build_app, smoke_demo
            if args.command == "demo":
                build_app(cfg).launch(server_name="127.0.0.1", server_port=args.port, inbrowser=False, share=False)
            else:
                smoke_demo(cfg)
        else:
            from . import engine
            if args.command == "train":
                engine.train(cfg, args.variant, args.seed, args.device, args.resume)
            elif args.command == "freeze":
                engine.freeze(cfg)
            elif args.command == "evaluate":
                engine.evaluate(cfg, args.device)
            elif args.command == "run":
                if not (cfg["paths"]["output"] / "frozen.json").exists():
                    for seed in cfg["seeds"]:
                        for variant in cfg["variants"]:
                            existing = cfg["paths"]["output"] / f"{variant}_seed{seed}" / "last.pt"
                            engine.train(cfg, variant, seed, args.device, args.resume and existing.exists())
                engine.freeze(cfg)
                engine.evaluate(cfg, args.device)
                from .reporting import report
                report(cfg)
    except (ValueError, FileNotFoundError) as error:
        print(f"尚不能继续：{error}", file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""WSL2、开发机共用的比赛入口。"""
import argparse
import fcntl
import json
import math
from pathlib import Path

import torch

from track1 import lexical
from track1.data import read, test_rows, write
from track1.experiment import augmentation_options, blind, sources, train_suite
from track1.ensemble import build_ensemble
from track1.evaluation import exposure_scenarios
from track1.freeze import freeze, frozen, frozen_eval_batch, predict_target
from track1.network import QWEN_B_FAMILIES
from track1.train import training_batch

CANDIDATES = ["linear", "xlm-A", "xlm-B", "qwen-A", "qwen-B", "qwen-C", "qwen-D"]


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("请输入正整数")
    return n


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    exposure = sub.add_parser("phase2-exposure", help="根据 native、ru 和 es 的混淆矩阵计算总体 Macro-F1")
    exposure.add_argument("--confusions", type=Path, required=True, help="含 native、ru、es 三个 3×3 混淆矩阵的 JSON")
    exposure.add_argument("--unequal-ru-share", type=float, default=.20, help="25%% 不均衡场景中的俄语总体份额，默认 0.20")
    for name in ("prepare", "run", "predict", "freeze", "blind", "ensemble", "check-gpu", "smoke"):
        cmd = sub.add_parser(name)
        if name != "smoke":
            cmd.add_argument("--work", type=Path, default=Path("work"))
        if name in ("run", "predict", "freeze", "blind", "ensemble"):
            if name in ("predict", "freeze"):
                cmd.add_argument("--eval-batch", type=positive, help="神经网络每批篇数，沿用冻结记录，无记录时默认 1")
            else:
                cmd.add_argument("--eval-batch", type=positive, default=1, help="神经网络评估或推理每批篇数，默认 1")
        if name == "run":
            cmd.add_argument("--models", nargs="+", choices=[*CANDIDATES, "xlm-large-A", "xlm-large-B", "bge-m3-A",
                             "bge-m3-B", "mdeberta-A", "mdeberta-B", "qwen3-A", "qwen3-B", *lexical.CANDIDATES,
                             *(f"{family}-B" for family in QWEN_B_FAMILIES)],
                             help="Qwen3.5 和 Qwen4 的带参数量候选固定使用 1536 连续 token、多尺度改写目标、秩 16 和 1 轮训练")
            cmd.add_argument("--seeds", nargs="+", type=int, default=[41, 73])
            for key, default in (("epochs", 1), ("tokens", 96), ("batch", 1), ("accum", 8), ("save-steps", 100)):
                cmd.add_argument("--" + key, type=positive, default=default)
            cmd.add_argument("--micro-batch", type=positive,
                             help="每次神经网络前向的篇数，须整除 --batch × --accum；省略时沿用 --batch")
            cmd.add_argument("--layout", choices=["windows", "contiguous", "head_tail"], default="windows")
            cmd.add_argument("--lr", type=float)
            cmd.add_argument("--warmup-ratio", type=float, default=0.)
            cmd.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
            cmd.add_argument("--lora-rank", type=positive, help="Qwen 默认秩 16，BGE-M3 默认全量微调")
            cmd.add_argument("--lora-targets", choices=["default", "extended"], default="default")
            cmd.add_argument("--grad-checkpointing", action="store_true", help="对神经网络主干启用非重入梯度检查点")
            cmd.add_argument("--ple-cpu-offload", action="store_true",
                             help="将 Qwen4 的 PLE n-gram 查找表保留在 CPU 内存；FP8 候选默认启用")
            cmd.add_argument("--edit-target", choices=["ngram3", "multiscale"], default="ngram3",
                             help="改写监督使用字符 1–3 元组等权距离或 1–7 元组按阶数加权距离")
            cmd.add_argument("--aug-train", type=Path, action="append", help="训练用 A1 或 A2 生成 JSON，可重复指定")
            cmd.add_argument("--aug-mode", choices=["append", "substitute"], default="append",
                             help="追加增强文本，或用 A1 改写替换同组的原生 HLT")
            cmd.add_argument("--aug-share", type=float, help="每轮增强篇数占比 [0, 1)，省略时每篇增强文本使用一次")
            cmd.add_argument("--aug-loss-weight", type=float, default=1., help="增强样本的损失权重")
            cmd.add_argument("--aug-edit-mode", choices=["mask", "computed"], default="mask",
                             help="屏蔽 A1 改写目标或按同语种人类原稿计算；A2 始终屏蔽")
        if name in ("freeze", "blind"):
            choice = cmd.add_mutually_exclusive_group()
            choice.add_argument("--run-dir", type=Path)
            choice.add_argument("--ensemble", "--ensemble-spec", type=Path, help="版本 1 全局融合或版本 2 语种路由 JSON")
        if name == "ensemble":
            cmd.add_argument("--run-dirs", nargs="+", type=Path, required=True)
            cmd.add_argument("--folds", type=positive, default=5)
            cmd.add_argument("--fold-map", type=Path, help="含 near_duplicate_pairs 和可选 fold_by_cluster 的开发集审计 JSON")
            cmd.add_argument("--bootstrap-draws", type=positive, help="配对抽样次数，审计折叠默认 10000，其余默认 1000")
            cmd.add_argument("--calibrate-bias", action="store_true", help="按来源簇折外拟合三类对数偏置，支持单个 run")
            cmd.add_argument("--output", type=Path)
        if name == "predict":
            cmd.add_argument("--input", type=Path, required=True, help="含 id、text 和可选官方 lang 的 JSON 数组")
            cmd.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "phase2-exposure":
        matrices = read(args.confusions)
        if not isinstance(matrices, dict) or matrices.keys() != {"native", "ru", "es"}:
            cli.error("混淆矩阵 JSON 须含 native、ru、es")
        print(json.dumps(exposure_scenarios(**matrices, unequal_ru_share=args.unequal_ru_share)))
        return
    if args.action == "run":
        if args.models is None:
            args.models = [m for m in CANDIDATES if m != "linear"] if args.aug_train else CANDIDATES
        try:
            augmentation_options(args)
            training_batch(args.batch, args.accum, args.micro_batch)
        except ValueError as exc:
            cli.error(str(exc))
    if args.action == "run" and (not 0 <= args.warmup_ratio <= 1 or
                                 (args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0))):
        cli.error("学习率须为正有限值，预热比例应在 [0, 1] 范围")
    if args.action == "smoke":
        from track1.smoke import smoke
        smoke()
        return
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.action == "check-gpu":
        from track1.smoke import check_gpu
        check_gpu(device)
        return
    if args.action == "predict":
        if args.input.resolve() == args.output.resolve():
            cli.error("输入、输出需要使用不同的文件名")
        rows = test_rows(args.input)
        target, fingerprint = frozen(work, device=device, eval_batch=args.eval_batch)
        probs = predict_target(work, target, rows, device, eval_batch=frozen_eval_batch(fingerprint))
        write(args.output, [dict(id=r["id"], label=int(p.argmax())) for r, p in zip(rows, probs, strict=True)])
        key = "ensemble_sha256" if "ensemble" in fingerprint else "weights_sha256"
        print(f"已生成 {len(rows)} 项预测，指纹 {fingerprint.get('inference_sha256', fingerprint[key])}")
        return
    with (work / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error("同一工作目录已有训练或评测进程")
        if args.action == "ensemble":
            fold_map = None
            if args.fold_map is not None:
                fold_map = read(args.fold_map)
                if not isinstance(fold_map, dict):
                    cli.error("开发集审计 JSON 须为含 near_duplicate_pairs 的对象")
            result = build_ensemble(work, work / "raw/train.json", work / "split.json", args.run_dirs,
                                    args.output or work / "ensemble.json", args.folds, calibrate_bias=args.calibrate_bias,
                                    fold_map=fold_map, bootstrap_draws=args.bootstrap_draws, eval_batch=args.eval_batch)
            print(json.dumps(result["metrics"], ensure_ascii=False))
            return
        if args.action == "freeze":
            _, fingerprint = freeze(work, args.run_dir, args.ensemble, device, eval_batch=args.eval_batch)
            print(json.dumps(fingerprint, ensure_ascii=False))
            return
        if args.action == "blind":
            print(json.dumps(blind(work, device, args.run_dir, args.ensemble, eval_batch=args.eval_batch), ensure_ascii=False))
            return
        if args.action == "run" and device.type != "cuda" and set(args.models) - {"linear", *lexical.CANDIDATES}:
            cli.error("正式神经网络训练需要 WSL2 中可访问的 CUDA GPU。本机可运行 smoke 或选择 "
                      + "、".join(("linear", *lexical.CANDIDATES)))
        source, split = sources(work, require_split=bool(getattr(args, "aug_train", None)))
        if args.action == "prepare":
            print(json.dumps({k: v for k, v in read(split).items() if k not in ("groups", "near_matches")}, ensure_ascii=False))
        else:
            if args.tokens < 4 or len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
                cli.error("每窗至少 4 token，模型和种子列表应各自唯一")
            train_suite(work, source, split, args, device)


if __name__ == "__main__":
    main()

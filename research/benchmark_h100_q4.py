"""用相同的正式数据样本预检 H100 神经网络训练和批量推理。"""

import argparse
import gc
import hashlib
import importlib
import json
import math
import random
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Q4_RUN = "qwen4-35b-fp8-B-41-ea955c2f495d"
EFFECTIVE_BATCH = 8
PROMOTION_DOCS_PER_SECOND = 2.30
GIB = 1024 ** 3


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def clean_cuda(device):
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def peaks(device):
    import torch

    return dict(peak_allocated_gib=torch.cuda.max_memory_allocated(device) / GIB,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / GIB)


def measure(device, operation, docs):
    import torch

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    value = operation()
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    return value, dict(seconds=seconds, docs=docs, docs_per_second=docs / seconds, **peaks(device))


def kernel_availability():
    result = {}
    for name, distribution in (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d"),
                               ("triton", "triton"), ("torch", "torch"), ("transformers", "transformers")):
        try:
            installed = version(distribution)
        except PackageNotFoundError:
            installed = None
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            result[name] = dict(available=False, version=installed, error=f"{type(exc).__name__}: {exc}")
        else:
            result[name] = dict(available=True, version=getattr(module, "__version__", None) or installed)
    return result


def warm_kernel_dispatch(operation):
    """在计时之外观察实际执行的 FLA / PyTorch 路径。"""
    observed = set()

    def trace(frame, event, _):
        if event != "call":
            return
        module, name = frame.f_globals.get("__name__", ""), frame.f_code.co_name
        if "gated_delta_rule" in name and module.startswith(("fla.", "transformers.models.qwen")):
            observed.add(f"{module}.{name}")
        elif (module.startswith("causal_conv1d.") and "causal_conv1d" in name
              or module.startswith("transformers.models.qwen") and name == "causal_conv1d_fn"):
            observed.add(f"{module}.{name}")

    previous = sys.getprofile()
    sys.setprofile(trace)
    try:
        operation()
    finally:
        sys.setprofile(previous)
    return dict(fla_gated_delta_rule_called=any(path.startswith("fla.") for path in observed),
                causal_conv1d_called=any(path.startswith("causal_conv1d.") for path in observed),
                observed_calls=sorted(observed))


def count_tokens(group):
    return sum(len(window) for item in group for window in item["tokens"])


def stress_group(items, limit, prefix_size):
    """扩满每个 token 窗，保留起止 token 并使用训练样本中的有效 token。"""
    donor = next(window[prefix_size] for item in items for window in item["tokens"]
                 if len(window) > prefix_size + 1)
    body_size = limit - prefix_size - 1
    result = []
    for item in items:
        windows = []
        for window in item["tokens"]:
            body = window[prefix_size:-1] or [donor]
            filled = (body * math.ceil(body_size / len(body)))[:body_size]
            windows.append(window[:prefix_size] + filled + window[-1:])
        result.append(dict(item, tokens=windows))
    return result


def train_case(cfg, groups, stress, pad, micro_batch, args, device, total_updates):
    import torch

    from track1.network import Detector, batch, training_loss
    from track1.train import amp, auxiliary_scales, step_lr, training_batch

    size, accum = training_batch(EFFECTIVE_BATCH, 1, micro_batch)
    variant = cfg["variant"]
    rescale_aux = size != cfg["batch"] and variant in ("B", "C", "D")
    aug_weight = cfg.get("augmentation", {}).get("aug_loss_weight", 1.)
    result = dict(micro_batch=size, accumulation_steps=accum, promotion_status="FAIL")
    phase = "model_load"
    try:
        torch.manual_seed(cfg["seed"])
        model = Detector(cfg, device, local_files_only=args.local_files_only).train()
        if args.no_grad_checkpointing and getattr(model.core, "is_gradient_checkpointing", False):
            model.core.gradient_checkpointing_disable()
        result["grad_checkpointing"] = bool(getattr(model.core, "is_gradient_checkpointing", False))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=not torch.cuda.is_bf16_supported())
        lr_step = 0

        def update_many(update_groups):
            nonlocal lr_step
            for group in update_groups:
                scales = auxiliary_scales(group, cfg["batch"], variant) if rescale_aux else None
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, len(group), size):
                    part = group[start:start + size]
                    with amp(device):
                        loss = training_loss(model(*batch(part, pad, device)), part, variant, aug_weight,
                                             aux_scales=None if scales is None else scales[start:start + size])
                        loss = loss * (len(part) / len(group))
                    scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                for params in optimizer.param_groups:
                    params["lr"] = step_lr(cfg, lr_step, total_updates)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    lr_step += 1

        phase = "warmup"
        update_many(groups[:args.warmup_updates])
        timed = groups[args.warmup_updates:]
        phase = "warm"
        _, warm = measure(device, lambda: update_many(timed), len(timed) * EFFECTIVE_BATCH)
        tokens = sum(map(count_tokens, timed))
        warm.update(optimizer_update_groups=len(timed), valid_tokens=tokens,
                    valid_tokens_per_second=tokens / warm["seconds"],
                    threshold_status="PASS" if warm["docs_per_second"] >= PROMOTION_DOCS_PER_SECOND else "FAIL")
        result["warm"] = warm

        phase = "max_length_stress"
        _, stress_stats = measure(device, lambda: update_many([stress]), EFFECTIVE_BATCH)
        tokens = count_tokens(stress)
        result[phase] = dict(stress_stats, status="PASS", optimizer_update_groups=1, valid_tokens=tokens,
                             valid_tokens_per_second=tokens / stress_stats["seconds"])
        result["promotion_status"] = warm["threshold_status"]
    except torch.cuda.OutOfMemoryError as exc:
        result[phase] = dict(status="OOM", message=str(exc), **peaks(device))
    return result


def train_mb(args, cfg, device):
    from track1.data import dataset
    from track1.network import DECODERS, encode, shuffled_targets, tokenizer
    from track1.train import epoch_indices

    if args.no_grad_checkpointing:
        cfg = dict(cfg, grad_checkpointing=False)
    rows = dataset(args.work / "raw/train.json", args.work / "split.json", "train")
    count = (args.warmup_updates + args.timed_updates) * EFFECTIVE_BATCH
    if len(rows) < count:
        raise ValueError(f"训练基准需要 {count} 篇可用的 train 样本")
    indices = epoch_indices(list(range(len(rows))), [], 0, cfg["seed"])[:count]
    sample = [rows[index] for index in indices]
    long_rows = sorted(rows, key=lambda row: len(row["text"]), reverse=True)[:EFFECTIVE_BATCH]
    tok = tokenizer(cfg, local_files_only=args.local_files_only)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    items = encode(tok, sample, cfg)
    if cfg["variant"] == "D":
        items = shuffled_targets(items, cfg["seed"])
    groups = [items[i:i + EFFECTIVE_BATCH] for i in range(0, len(items), EFFECTIVE_BATCH)]
    stress = stress_group(encode(tok, long_rows, cfg), cfg["tokens"], int(cfg["family"] not in DECODERS))
    total = cfg["epochs"] * math.ceil(len(rows) / EFFECTIVE_BATCH)
    ordered_ids = [row["id"] for row in sample]
    results = []
    for size in sorted(set(args.micro_batch)):
        clean_cuda(device)
        results.append(train_case(cfg, groups, stress, pad, size, args, device, total))
    clean_cuda(device)
    return dict(partition="train", effective_batch=EFFECTIVE_BATCH, warmup_updates=args.warmup_updates,
                no_grad_checkpointing=args.no_grad_checkpointing,
                timed_updates=args.timed_updates, promotion_docs_per_second=PROMOTION_DOCS_PER_SECOND,
                optimizer_update_group_ids=[ordered_ids[i:i + EFFECTIVE_BATCH]
                                            for i in range(0, len(ordered_ids), EFFECTIVE_BATCH)],
                stress=dict(ids=[row["id"] for row in long_rows], docs=len(stress),
                            windows_per_doc=len(stress[0]["tokens"]), tokens_per_window=cfg["tokens"]),
                results=results)


def parity(reference, candidate):
    if reference.shape != candidate.shape or not np.isfinite(candidate).all():
        raise ValueError("推理结果形状不一致或包含非有限概率")
    agree = reference.argmax(axis=1) == candidate.argmax(axis=1)
    return dict(max_probability_abs_diff=float(np.max(np.abs(reference - candidate))),
                label_agreement_rate=float(agree.mean()), labels_identical=bool(agree.all()),
                probabilities_identical=bool(np.array_equal(reference, candidate)))


def resident_scores(args, run_dir, cfg, device, rows, results):
    import torch

    from track1.network import Detector, QWEN_B_FAMILIES, encode, tokenizer
    from track1.train import restore, score

    clean_cuda(device)
    try:
        tok = tokenizer(cfg, local_files_only=args.local_files_only)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        items = encode(tok, rows, cfg, supervised=False)
        model = Detector(cfg, device, local_files_only=args.local_files_only)
        restore(model, torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True))
    except torch.cuda.OutOfMemoryError as exc:
        for result in results:
            result["resident_score"] = dict(status="OOM", phase="model_load", message=str(exc), **peaks(device))
        return None

    dispatch = reference = reference_seconds = None
    for result in results:
        size = result["eval_batch"]
        try:
            clean_cuda(device)
            warmup = items[:size]
            if size == 1 and cfg["family"] in QWEN_B_FAMILIES:
                dispatch = warm_kernel_dispatch(lambda: score(model, warmup, pad, device, size))
            else:
                score(model, warmup, pad, device, size)
            probs, stats = measure(device, lambda: score(model, items, pad, device, size), len(items))
            if probs.shape != (len(rows), 3) or not np.isfinite(probs).all():
                raise ValueError("score 须为每篇样本返回三个有限概率")
            if size == 1:
                reference, reference_seconds = probs, stats["seconds"]
            result["resident_score"] = dict(status="OK", **stats)
            if reference is not None:
                result["resident_score"].update(speedup_vs_batch_1=reference_seconds / stats["seconds"],
                                                parity_vs_batch_1=parity(reference, probs))
        except torch.cuda.OutOfMemoryError as exc:
            result["resident_score"] = dict(status="OOM", message=str(exc), **peaks(device))
    return dispatch


def eval_batch(args, run_dir, cfg, device):
    import torch

    from track1.data import dataset
    from track1.train import predict_rows

    dev = dataset(args.work / "raw/train.json", args.work / "split.json", "dev")
    if len(dev) < args.docs:
        raise ValueError(f"推理基准需要 {args.docs} 篇可用的 Dev 样本")
    rows = random.Random(cfg["seed"]).sample(dev, args.docs)
    reversed_rows = rows[::-1]
    warmup_rows = [min(rows, key=lambda row: len(row["text"]))]
    results = []
    base_probs = base_seconds = None
    for size in sorted({1, *args.eval_batch}):
        result = dict(eval_batch=size)
        results.append(result)
        phase = "warmup" if size == 1 else "forward_order"
        try:
            clean_cuda(device)
            if size == 1:
                # 先加载一次模型，计时只包含后续 predict_rows 调用自身的加载和编码。
                predict_rows(run_dir, warmup_rows, device, eval_batch=1, local_files_only=args.local_files_only)
                clean_cuda(device)
            phase = "forward_order"
            probs, stats = measure(device, lambda: predict_rows(run_dir, rows, device, eval_batch=size,
                                                                local_files_only=args.local_files_only), len(rows))
            if probs.shape != (len(rows), 3) or not np.isfinite(probs).all():
                raise ValueError("predict_rows 须为每篇样本返回三个有限概率")
            if size == 1:
                base_probs, base_seconds = probs, stats["seconds"]
            result[phase] = dict(status="OK", **stats)
            if base_probs is not None:
                result["speedup_vs_batch_1"] = base_seconds / stats["seconds"]
                result["parity_vs_batch_1"] = parity(base_probs, probs)
            phase = "reversed_order"
            clean_cuda(device)
            reversed_probs, stats = measure(device, lambda: predict_rows(run_dir, reversed_rows, device,
                                                                         eval_batch=size,
                                                                         local_files_only=args.local_files_only), len(rows))
            result[phase] = dict(status="OK", **stats, **parity(probs, reversed_probs[::-1]))
        except torch.cuda.OutOfMemoryError as exc:
            result[phase] = dict(status="OOM", message=str(exc), **peaks(device))
    dispatch = resident_scores(args, run_dir, cfg, device, rows, results)
    clean_cuda(device)
    return dict(partition="dev", timing_scope="predict_rows_after_warmup_including_model_load_and_encoding",
                resident_timing_scope="warm_score_only_excluding_model_load_and_encoding",
                linear_attention_dispatch=dispatch, sample_ids=[row["id"] for row in rows], results=results)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train-mb", help="比较有效批大小为 8 的训练吞吐与满长压力更新")
    train.add_argument("--micro-batch", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    train.add_argument("--warmup-updates", type=positive, default=3)
    train.add_argument("--timed-updates", type=positive, default=20)
    train.add_argument("--no-grad-checkpointing", action="store_true", help="关闭本次训练压测的梯度检查点")
    evaluate = commands.add_parser("eval-batch", help="比较 Dev 批量推理吞吐与输出一致性")
    evaluate.add_argument("--eval-batch", type=int, choices=(1, 4, 8, 16, 32), nargs="+", default=[1, 4, 8])
    evaluate.add_argument("--docs", type=positive, default=128)
    for command in (train, evaluate):
        command.add_argument("--work", type=Path, default=Path("work"))
        command.add_argument("--run-dir", type=Path, help="含 config.json 的神经网络运行目录，默认 Wave 5 Q4")
        command.add_argument("--device", type=int, default=0, help="CUDA 设备编号")
        command.add_argument("--local-files-only", action="store_true", help="只使用已缓存的模型文件")
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)

    import torch

    if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
        parser.error("基准测试需要可用的 CUDA 设备")
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    run_dir = args.run_dir or args.work / "runs" / Q4_RUN
    config_bytes = (run_dir / "config.json").read_bytes()
    cfg = json.loads(config_bytes)
    if cfg["family"] in ("linear", "lexical"):
        parser.error("请选择神经网络运行目录")

    kernels = kernel_availability()
    if args.command == "train-mb":
        result = train_mb(args, cfg, device)
    else:
        result = eval_batch(args, run_dir, cfg, device)
    print(json.dumps(dict(command=args.command, run_dir=str(run_dir), model=cfg["model"], seed=cfg["seed"],
                          config_sha256=hashlib.sha256(config_bytes).hexdigest(), torch=str(torch.__version__),
                          kernels=kernels,
                          device=str(device), gpu=torch.cuda.get_device_name(device),
                          total_vram_gib=torch.cuda.get_device_properties(device).total_memory / GIB,
                          **result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

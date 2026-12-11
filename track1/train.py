"""训练、断点恢复和独立单篇预测。"""
import math
import random
import time

import numpy as np
import torch

from track1 import lexical, linear
from track1.data import atomic, digest, metrics, read, write
from track1.evaluation import evaluate, format_metrics, format_probabilities
from track1.runs import verify_weights, weight_file
from track1.network import (Detector, QWEN_B_FAMILIES, batch, encode, shuffled_targets, tokenizer, training_loss,
                            validate_aug_loss_weight)


def save_state(path, state):
    atomic(path, lambda tmp: torch.save(state, tmp))


def trainable(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def restore(model, state):
    expected = {k for k, v in model.named_parameters() if v.requires_grad}
    if set(state) != expected:
        raise ValueError("检查点参数和当前模型不一致")
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name in expected:
                value.copy_(state[name])


def amp(device):
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda")


def training_batch(size, accum, micro_batch):
    if micro_batch is None:
        return size, accum
    effective = size * accum
    if type(micro_batch) is not int or micro_batch <= 0 or effective % micro_batch:
        raise ValueError(f"--micro-batch 须为正整数且整除有效批大小 {effective}（--batch × --accum）")
    return micro_batch, effective // micro_batch


def inference_batch(cfg, single=False):
    # 固定单篇形状，让新底座在开发、盲评和提交时逐位复现同一篇的概率。
    return 1 if single or cfg["family"] in ("bge-m3", "mdeberta", "qwen3", *QWEN_B_FAMILIES) else cfg["batch"]


@torch.inference_mode()
def score(model, items, pad, device, size):
    model.eval()
    parts = []
    for part in linear.chunks(items, size):
        with amp(device):
            logits, _, _ = model(*batch(part, pad, device))
        parts.extend(logits.float().softmax(-1).cpu().tolist())
    return np.array(parts).reshape(-1, 3)


def save_probabilities(path, rows, probs):
    write(path, [dict(id=r["id"], p=v) for r, v in zip(rows, probs.tolist(), strict=True)])


def save_format_report(folder, rows, probs, normalized, result):
    path = folder / "dev_format_predictions.json"
    save_probabilities(path, rows, normalized)
    result["format_sha256"] = digest(path)
    result.setdefault("slices", {})["format_normalized"] = format_metrics(rows, probs, normalized)


def save_dev_metrics(folder, result):
    config_path = folder / "config.json"
    if config_path.is_file():
        result.update(config_sha256=digest(config_path), dev_sha256=digest(folder / "dev_predictions.json"),
                      weights_sha256=digest(weight_file(folder, read(config_path))))
    write(folder / "metrics.json", result)


def report(folder, rows, probs, slices=None, references=None, format_predict=None):
    result = evaluate(rows, probs, slices, references)
    dev_path = folder / "dev_predictions.json"
    save_probabilities(dev_path, rows, probs)
    if format_predict is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        format_predict = lambda items: predict_rows(folder, items, device)
    normalized = format_probabilities(rows, probs, format_predict)
    save_format_report(folder, rows, probs, normalized, result)
    save_dev_metrics(folder, result)
    return result


def step_lr(cfg, step, total):
    # step 从 0 起；在优化器更新前设定，断点恢复后使用相同的更新编号。
    warm = math.ceil(total * cfg.get("warmup_ratio", 0.))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    if cfg.get("lr_schedule", "constant") == "cosine":
        progress = (step - warm) / max(1, total - warm)
        return cfg["lr"] * .5 * (1 + math.cos(math.pi * progress))
    return cfg["lr"]


def augmentation_draws(native_count, aug_count, share):
    return aug_count if share is None else round(native_count * share / (1 - share))


def epoch_indices(native, augmented, draws, seed):
    rng = random.Random(seed)
    indices = native.copy()
    if augmented:
        cycles, extra = divmod(draws, len(augmented))
        indices.extend(augmented * cycles)
        indices.extend(rng.sample(augmented, extra))
    rng.shuffle(indices)
    return indices


def auxiliary_scales(items, size, variant):
    # 原损失先按旧批内的有效标注数取均值，再按旧批篇数加权。
    scales = []
    use_order = variant in ("C", "D")
    for part in linear.chunks(items, size):
        edit = sum(item["extent"] >= 0 for item in part)
        order = sum(value >= 0 for item in part for value in item["order"]) if use_order else 0
        scales.extend([(len(part) / max(1, edit), len(part) / max(1, order))] * len(part))
    return scales


def fit_neural(folder, cfg, items, dev, dev_rows, pad, device, stop_at=None, slices=None, references=None, *,
               micro_batch=None):
    seed, variant = cfg["seed"], cfg["variant"]
    size, accum = training_batch(cfg["batch"], cfg["accum"], micro_batch)
    rescale_aux = size != cfg["batch"] and variant in ("B", "C", "D")
    aug = cfg.get("augmentation", {})
    weight = aug.get("aug_loss_weight", 1.)
    validate_aug_loss_weight(weight)
    eval_size = inference_batch(cfg)
    torch.manual_seed(seed)
    model = Detector(cfg, device)
    opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    resume, best_path = folder / "resume.pt", folder / "best.pt"
    epoch, offset, updates, best, seconds = 0, 0, 0, -1., 0.
    native, augmented = [], []
    for i, item in enumerate(items):
        (augmented if "aug_kind" in item else native).append(i)
    draws = augmentation_draws(len(native), len(augmented), aug.get("aug_share"))
    # 此类旧断点可能已经用未抽中行的标签更新过权重。
    order_protocol = {"order_shuffle_pool": "drawn_epoch_rows"} if cfg["variant"] == "D" and draws < len(augmented) else {}
    epoch_size = len(native) + draws
    total = cfg["epochs"] * math.ceil(epoch_size / (size * accum))
    scheduled = cfg.get("warmup_ratio", 0.) > 0 or cfg.get("lr_schedule") == "cosine"
    lr_steps = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        can_resume = all(state.get(k) == v for k, v in order_protocol.items())
        if state["best"] >= 0:
            try:
                verify_weights(best_path, cfg)
            except ValueError:
                can_resume = False
        if can_resume:
            lr_steps = state.get("lr_steps", state["updates"])
            restore(model, state["weights"])
            opt.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            epoch, offset, updates, best, seconds = (state[k] for k in ("epoch", "offset", "updates", "best", "seconds"))
            torch.set_rng_state(state["rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda_rng"], device)
        else:
            print("断点权重或顺序目标协议不匹配，从头训练", flush=True)
        del state
    start = time.monotonic()
    docs_seen = tokens_seen = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint():
        save_state(resume, dict(weights=trainable(model), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                epoch=epoch, offset=offset, updates=updates, lr_steps=lr_steps, best=best, rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                                seconds=seconds + time.monotonic() - start, **order_protocol))

    while epoch < cfg["epochs"]:
        model.train()
        indices = epoch_indices(native, augmented, draws, seed + epoch)
        epoch_items = shuffled_targets(items, seed, indices) if cfg["variant"] == "D" else items
        while offset < len(indices):
            group = indices[offset:offset + size * accum]
            group_items = [epoch_items[i] for i in group]
            scales = auxiliary_scales(group_items, cfg["batch"], variant) if rescale_aux else None
            opt.zero_grad(set_to_none=True)
            for start_at in range(0, len(group), size):
                sub = group_items[start_at:start_at + size]
                with amp(device):
                    loss = training_loss(model(*batch(sub, pad, device)), sub, variant, weight,
                                         aux_scales=None if scales is None else scales[start_at:start_at + size])
                    loss = loss * (len(sub) / len(group))
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if scheduled:
                for group_params in opt.param_groups:
                    group_params["lr"] = step_lr(cfg, lr_steps, total)
                scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scheduled and scaler.get_scale() >= scale:
                lr_steps += 1
            offset += len(group)
            updates += 1
            docs_seen += len(group)
            tokens_seen += sum(len(window) for i in group for window in items[i]["tokens"])
            if updates in (1, 5) or updates % cfg["save_steps"] == 0:
                elapsed = max(time.monotonic() - start, .001)
                print(f"{folder.name} 第 {updates} 步，{docs_seen/elapsed:.2f} 篇/秒，"
                      f"{tokens_seen/elapsed:.0f} 有效 token/秒", flush=True)
            if updates % cfg["save_steps"] == 0 or updates == stop_at:
                checkpoint()
                print(f"{folder.name} 轮 {epoch + 1} 篇 {offset}/{epoch_size} 更新 {updates}", flush=True)
            if updates == stop_at:
                return
        probs = score(model, dev, pad, device, eval_size)
        value = metrics(dev_rows, probs)["macro_f1"]
        if value > best:
            best = value
            save_state(best_path, trainable(model))
        print(f"{folder.name} 轮 {epoch + 1} 开发 Macro-F1 {value:.5f}", flush=True)
        epoch += 1
        offset = 0
        checkpoint()

    restore(model, torch.load(best_path, map_location="cpu", weights_only=True))
    write(folder / "runtime.json", dict(seconds=seconds + time.monotonic() - start, updates=updates,
                                        device=str(device), torch=str(torch.__version__),
                                        peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                                        **order_protocol))
    def score_normalized(rows):
        normalized = encode(tokenizer(cfg), rows, cfg, supervised=False)
        return score(model, normalized, pad, device, eval_size)

    report(folder, dev_rows, score(model, dev, pad, device, eval_size), slices, references, score_normalized)
    resume.unlink(missing_ok=True)


def predict_rows(folder, rows, device, *, single=False, local_files_only=False):
    cfg = read(folder / "config.json")
    if cfg["family"] == "linear":
        return linear.predict(rows, folder / "linear.joblib", size=1 if single else 32)
    if cfg["family"] == "lexical":
        return lexical.predict(rows, weight_file(folder, cfg))
    if cfg["quantized"] and device.type != "cuda":
        raise RuntimeError(f"正式 Qwen {cfg.get('quantization', 'nf4').upper()} 推理需要 CUDA")
    tok = tokenizer(cfg, local_files_only=local_files_only)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = Detector(cfg, device, local_files_only=local_files_only)
    restore(model, torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    result = []
    for part in linear.chunks(rows, 128):
        result.extend(score(model, encode(tok, part, cfg, supervised=False), pad, device, inference_batch(cfg, single)))
    return np.array(result).reshape(-1, 3)

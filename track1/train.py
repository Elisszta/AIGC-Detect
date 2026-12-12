"""训练、断点恢复和独立单篇预测。"""
import hashlib
import json
import math
import random
import time

import numpy as np
import torch

from track1 import lexical, linear
from track1.data import atomic, digest, metrics, read, write
from track1.evaluation import evaluate, format_metrics, format_probabilities
from track1.runs import verify_weights, weight_file
from track1.network import (DECODERS, Detector, batch, encode, shuffled_targets, tokenizer, training_loss,
                            validate_aug_loss_weight)

EVAL_CHUNK = 128


def save_state(path, state):
    def save(tmp):
        # 归档指纹只取决于状态内容，临时文件名不进入归档。
        with tmp.open("wb") as file:
            torch.save(state, file)
    atomic(path, save)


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


def inference_batch(eval_batch=1):
    if type(eval_batch) is not int or eval_batch < 1:
        raise ValueError("--eval-batch 须为正整数")
    return eval_batch


@torch.inference_mode()
def score(model, items, pad, device, eval_batch=1):
    size = inference_batch(eval_batch)
    model.eval()
    left_padding = size > 1 and model.family in DECODERS
    probs = np.empty((len(items), 3))
    for offset in range(0, len(items), EVAL_CHUNK):
        indices = range(offset, min(offset + EVAL_CHUNK, len(items)))
        if size > 1:
            indices = sorted(indices, key=lambda i: max(map(len, items[i]["tokens"])))
        for group in linear.chunks(indices, size):
            inputs = batch([items[i] for i in group], pad, device, left_padding=left_padding)
            with amp(device):
                logits, _, _ = model(*inputs)
            probs[list(group)] = logits.float().softmax(-1).cpu().numpy()
    return probs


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


def report(folder, rows, probs, slices=None, references=None, format_predict=None, *, eval_batch=1,
           reuse_unchanged=False):
    result = evaluate(rows, probs, slices, references)
    dev_path = folder / "dev_predictions.json"
    save_probabilities(dev_path, rows, probs)
    if format_predict is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        format_predict = lambda items: predict_rows(folder, items, device, eval_batch=eval_batch)
        reuse_unchanged = True
    # 自定义回调默认接收完整评估批，兼容按整批提供诊断结果的调用方。
    normalized = format_probabilities(rows, probs, format_predict, reuse_unchanged=reuse_unchanged)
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
               micro_batch=None, eval_batch=1):
    seed, variant = cfg["seed"], cfg["variant"]
    size, accum = training_batch(cfg["batch"], cfg["accum"], micro_batch)
    rescale_aux = size != cfg["batch"] and variant in ("B", "C", "D")
    aug = cfg.get("augmentation", {})
    weight = aug.get("aug_loss_weight", 1.)
    validate_aug_loss_weight(weight)
    eval_size = inference_batch(eval_batch)
    dev_content = [(row["id"], row["text"]) for row in dev_rows]
    dev_content_digest = hashlib.sha256(json.dumps(dev_content, ensure_ascii=False).encode("utf-8")).digest()
    dev_fingerprint = torch.tensor(list(dev_content_digest), dtype=torch.uint8)
    torch.manual_seed(seed)
    model = Detector(cfg, device)
    opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    resume, best_path = folder / "resume.pt", folder / "best.pt"
    pending_best = folder / "best.pending.pt"
    epoch, offset, updates, best, seconds = 0, 0, 0, -1., 0.
    best_dev = None
    native, augmented = [], []
    substitute = aug.get("aug_mode") == "substitute"
    for i, item in enumerate(items):
        (augmented if "aug_kind" in item and not substitute else native).append(i)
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
        cached = state.get("best_dev")
        if state["best"] >= 0:
            try:
                recorded = bytes(cached["weights_sha256"].tolist()).hex() if cached else None
                if recorded and pending_best.is_file() and digest(pending_best) == recorded:
                    verify_weights(pending_best, cfg, recorded)
                    pending_best.replace(best_path)
                else:
                    verify_weights(best_path, cfg, recorded)
            except ValueError:
                can_resume = False
        if can_resume:
            lr_steps = state.get("lr_steps", state["updates"])
            recorded_content = cached.get("dev_content_sha256") if cached else None
            # 旧断点的十六进制字符串可读，重新保存时统一为张量。
            same_dev = (torch.equal(recorded_content, dev_fingerprint) if isinstance(recorded_content, torch.Tensor)
                        else recorded_content == dev_content_digest.hex())
            if (cached and same_dev
                    and 1 <= cached["epoch"] <= state["epoch"] and cached["probs"].shape == (len(dev_rows), 3)):
                best_dev = dict(cached, dev_content_sha256=dev_fingerprint)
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
                                seconds=seconds + time.monotonic() - start, best_dev=best_dev, **order_protocol))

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
        improved = value > best
        if improved:
            best = value
            # 先提交带哈希的恢复断点，再替换旧最佳权重。中断后可按断点选回对应的文件。
            save_state(pending_best, trainable(model))
            fingerprint = torch.tensor(list(bytes.fromhex(digest(pending_best))), dtype=torch.uint8)
            best_dev = dict(epoch=epoch + 1, weights_sha256=fingerprint, dev_content_sha256=dev_fingerprint,
                            probs=torch.from_numpy(probs))
        print(f"{folder.name} 轮 {epoch + 1} 开发 Macro-F1 {value:.5f}", flush=True)
        epoch += 1
        offset = 0
        checkpoint()
        if improved:
            pending_best.replace(best_path)

    restore(model, torch.load(best_path, map_location="cpu", weights_only=True))
    write(folder / "runtime.json", dict(seconds=seconds + time.monotonic() - start, updates=updates,
                                        device=str(device), torch=str(torch.__version__),
                                        peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                                        **order_protocol))
    def score_normalized(rows):
        normalized = encode(tokenizer(cfg), rows, cfg, supervised=False)
        return score(model, normalized, pad, device, eval_size)

    probs = best_dev["probs"].numpy() if best_dev is not None else score(model, dev, pad, device, eval_size)
    report(folder, dev_rows, probs, slices, references, score_normalized, reuse_unchanged=True)
    pending_best.unlink(missing_ok=True)
    resume.unlink(missing_ok=True)


def predict_rows(folder, rows, device, *, single=False, local_files_only=False, eval_batch=1):
    size = inference_batch(eval_batch)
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
    for part in linear.chunks(rows, EVAL_CHUNK):
        result.append(score(model, encode(tok, part, cfg, supervised=False), pad, device, size))
    return np.concatenate(result) if result else np.empty((0, 3))

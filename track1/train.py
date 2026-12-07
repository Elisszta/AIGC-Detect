"""训练、断点恢复和独立单篇预测。"""
import random
import time

import numpy as np
import torch

from track1 import linear
from track1.data import atomic, metrics, read, write
from track1.network import Detector, batch, encode, shuffled_targets, tokenizer, training_loss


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


@torch.inference_mode()
def score(model, items, pad, device, size):
    model.eval()
    parts = []
    for part in linear.chunks(items, size):
        with amp(device):
            logits, _, _ = model(*batch(part, pad, device))
        parts.extend(logits.float().softmax(-1).cpu().tolist())
    return np.array(parts).reshape(-1, 3)


def report(folder, rows, probs):
    result = metrics(rows, probs)
    write(folder / "dev_predictions.json", [dict(id=r["id"], p=v) for r, v in zip(rows, probs.tolist())])
    write(folder / "metrics.json", result)
    return result


def fit_neural(folder, cfg, items, dev, dev_rows, pad, device, stop_at=None):
    seed, size, accum = cfg["seed"], cfg["batch"], cfg["accum"]
    torch.manual_seed(seed)
    model = Detector(cfg, device)
    opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not torch.cuda.is_bf16_supported())
    if cfg["variant"] == "D":
        items = shuffled_targets(items, seed)
    resume, best_path = folder / "resume.pt", folder / "best.pt"
    epoch, offset, updates, best, seconds = 0, 0, 0, -1., 0.
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        restore(model, state["weights"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        epoch, offset, updates, best, seconds = (state[k] for k in ("epoch", "offset", "updates", "best", "seconds"))
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    start = time.monotonic()
    docs_seen = tokens_seen = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint():
        save_state(resume, dict(weights=trainable(model), optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                                epoch=epoch, offset=offset, updates=updates, best=best, rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                                seconds=seconds + time.monotonic() - start))

    while epoch < cfg["epochs"]:
        model.train()
        indices = list(range(len(items)))
        random.Random(seed + epoch).shuffle(indices)
        while offset < len(indices):
            group = indices[offset:offset + size * accum]
            opt.zero_grad(set_to_none=True)
            for micro in linear.chunks(group, size):
                sub = [items[i] for i in micro]
                with amp(device):
                    loss = training_loss(model(*batch(sub, pad, device)), sub, cfg["variant"])
                    loss = loss * (len(sub) / len(group))
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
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
                print(f"{folder.name} 轮 {epoch + 1} 篇 {offset}/{len(items)} 更新 {updates}", flush=True)
            if updates == stop_at:
                return
        probs = score(model, dev, pad, device, size)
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
                                        peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0))
    report(folder, dev_rows, score(model, dev, pad, device, size))
    resume.unlink(missing_ok=True)


def predict_rows(folder, rows, device):
    cfg = read(folder / "config.json")
    if cfg["family"] == "linear":
        return linear.predict(rows, folder / "linear.joblib")
    if cfg["quantized"] and device.type != "cuda":
        raise RuntimeError("正式 Qwen NF4 推理需要 CUDA")
    tok = tokenizer(cfg)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = Detector(cfg, device)
    restore(model, torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    result = []
    for part in linear.chunks(rows, 128):
        result.extend(score(model, encode(tok, part, cfg, supervised=False), pad, device, cfg["batch"]))
    return np.array(result).reshape(-1, 3)

"""单篇文本布局、训练期原稿监督及检测模型。"""
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from track1.data import PAIRS, extent, normalize

MODELS = {
    "qwen": ("Qwen/Qwen3.5-4B-Base", "1001bb4d826a52d1f399e183466143f4da7b741b"),
    "xlm-large": ("FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389"),
    "xlm": ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
}


def tokenizer(cfg, *, local_files_only=False):
    source = dict(revision=cfg["revision"], local_files_only=local_files_only)
    tok = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True, **source)
    config = AutoConfig.from_pretrained(cfg["model"], **source).get_text_config()
    limit = config.max_position_embeddings
    if cfg["family"] != "qwen":
        limit -= config.pad_token_id + 1  # XLM-R 的位置编号从 padding_idx + 1 开始。
    limit = min(limit, tok.model_max_length)
    minimum = 2 if cfg["family"] == "qwen" else 3
    if not minimum <= cfg["tokens"] <= limit:
        raise ValueError(f"输入 token 上限须在 [{minimum}, {limit}] 范围内")
    return tok


def windows(tok, text, limit, family, layout="windows"):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    start_token = [tok.bos_token_id] if family != "qwen" else []
    end_token = [tok.eos_token_id]
    room = limit - len(start_token) - len(end_token)
    if room < 1:
        raise ValueError("每窗 token 上限太小")
    if layout == "windows":
        tokens, visible = [], []
        for j in range(4):
            lo, hi = len(ids) * j // 4, len(ids) * (j + 1) // 4
            extra = max(0, hi - lo - room)
            lo += extra if j == 3 else 0 if j == 0 else extra // 2
            hi = min(hi, lo + room)
            tokens.append(start_token + ids[lo:hi] + end_token)
            visible.append(text[offsets[lo][0]:offsets[hi - 1][1]] if hi > lo else "")
        return tokens, visible
    if layout not in ("contiguous", "head_tail"):
        raise ValueError(f"未知文本布局 {layout}")
    used = min(len(ids), room)
    head = used // 2
    tail = used - head
    start = len(ids) - tail if layout == "head_tail" else head
    ranges = [(0, head // 2), (head // 2, head), (start, start + tail // 2), (start + tail // 2, start + tail)]
    spans = [text[offsets[a][0]:offsets[b-1][1]] if a < b else "" for a, b in ranges]
    return [start_token + ids[:head] + ids[start:start + tail] + end_token], spans


def reference_index(h):
    index = {}
    for i in range(len(h) - 8):
        key = h[i:i + 9]
        index[key] = i if key not in index else -1
    return index


def order_targets(h, idx, spans):
    centers, coverage = [], []
    for span in spans:
        s = normalize(span)
        starts = range(0, len(s) - 8, 4)
        hits = [p for j in starts if (p := idx.get(s[j:j+9], -1)) >= 0]
        coverage.append(len(hits) / max(len(starts), 1))
        pts = sorted(set(hits))
        if len(pts) < 4:
            centers.append(None)
            continue
        q1, med, q3 = np.quantile(pts, [.25, .5, .75]) / max(len(h), 1)
        centers.append(float(med) if q3 - q1 <= .30 else None)
    targets = []
    for a, b in PAIRS:
        l, r = centers[a], centers[b]
        targets.append(-1 if l is None or r is None or abs(l-r) < .06 else int(l < r))
    return targets, float(np.mean(coverage))


def encode(tok, rows, cfg, supervised=True):
    result = []
    prev, h, idx = None, "", {}
    for r in rows:
        ts, spans = windows(tok, r["text"], cfg["tokens"], cfg["family"], cfg.get("layout", "windows"))
        item = {"tokens": ts}
        if supervised:
            y = r["label"]
            if r["group"] != prev:
                prev, h = r["group"], normalize(r["original"])
                idx = reference_index(h)
            val = float(y) if y in (0, 1) else extent(h, normalize(r["text"]))
            if not h or not r["text"].strip() or (y == 2 and h == normalize(r["text"])):
                val = -1.
            order, coverage = order_targets(h, idx, spans) if y else ([-1]*6, 0.)
            item.update(label=y, lang=r["lang"], extent=val, order=order, coverage=coverage)
        result.append(item)
    return result


def shuffled_targets(items, seed):
    rng = np.random.default_rng(seed)
    pooled = defaultdict(list)
    result = [dict(v, order=v["order"].copy()) for v in items]
    for i, item in enumerate(items):
        for j, value in enumerate(item["order"]):
            if value >= 0:
                pooled[(item["label"], item["lang"], min(int(item["coverage"]*10), 9), j)].append(i)
    for (*_, j), ids in pooled.items():
        if len(ids) > 1:
            perm = rng.permutation(ids)
            for dst, src in zip(perm, np.roll(perm, 1)):
                result[dst]["order"][j] = items[src]["order"][j]
    return result


def batch(items, pad, device):
    seqs = [s for v in items for s in v["tokens"]]
    length = max(map(len, seqs))
    ids = torch.tensor([s + [pad]*(length-len(s)) for s in seqs], device=device)
    mask = torch.arange(length, device=device)[None, :] < torch.tensor(list(map(len, seqs)), device=device)[:, None]
    return ids, mask.long()


class Detector(nn.Module):
    def __init__(self, cfg, device, *, local_files_only=False):
        super().__init__()
        model = cfg["model"]
        source = dict(revision=cfg["revision"], local_files_only=local_files_only)
        kwargs = dict(source, output_loading_info=True)
        if cfg["family"] == "qwen":
            config = AutoConfig.from_pretrained(model, **source).get_text_config()
            config.use_cache = False
            if cfg["quantized"]:
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                kwargs.update(dtype=dtype, device_map={"": device.index or 0},
                              quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                     bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
            loaded, info = Qwen3_5ForCausalLM.from_pretrained(model, config=config, **kwargs)
            if cfg["quantized"]:
                if not getattr(loaded, "is_loaded_in_4bit", False):
                    raise RuntimeError("Qwen 底座未按 NF4 加载")
                loaded = prepare_model_for_kbit_training(loaded, gradient_checkpointing_kwargs={"use_reentrant": False})
            targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj", "up_proj", "down_proj", "gate_proj"]
            if cfg.get("lora_targets") == "extended":
                targets.extend(["in_proj_a", "in_proj_b", "in_proj_z"])
            rank = cfg.get("lora_rank", 16)
            adapters = LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=.05, target_modules=targets)
            # NF4 加载标记在外层模型上，先用它选择 PEFT 量化层与梯度检查点，再取已注入的文本主干。
            adapted = get_peft_model(loaded, adapters)
            core = adapted.get_base_model().model
            del adapted, loaded
        else:
            core, info = AutoModel.from_pretrained(model, add_pooling_layer=False, **kwargs)
            if device.type == "cuda":
                core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        missing = [k for k in info["missing_keys"] if "pooler" not in k and "lm_head" not in k]
        if missing or info.get("mismatched_keys"):
            raise RuntimeError(f"底座权重未完整加载：{missing[:4]} {info.get('mismatched_keys')}")
        self.core = core if cfg["quantized"] else core.to(device)
        hidden = core.config.hidden_size
        self.project = nn.Linear(hidden, 128).to(device)
        self.classifier = nn.Linear(4*128, 3).to(device)
        self.edit = nn.Linear(4*128, 1).to(device)
        self.pair = nn.Sequential(nn.Linear(256, 64), nn.Tanh(), nn.Linear(64, 1)).to(device)
        self.family = cfg["family"]
        self.layout = cfg.get("layout", "windows")

    def forward(self, ids, mask):
        hidden = self.core(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        if self.layout == "windows":
            index = mask.sum(-1)-1 if self.family == "qwen" else torch.zeros_like(mask[:, 0])
            pooled = hidden[torch.arange(len(ids), device=ids.device), index].reshape(-1, 4, hidden.shape[-1])
        else:
            # 同一次注意力计算覆盖全部可见 token，四段各取末位供原有分类头和顺序头使用。
            start = int(self.family != "qwen")
            used = mask.sum(-1) - start - 1
            mid = used // 2
            ends = torch.stack([mid // 2, mid, mid + (used-mid)//2, used], dim=1)
            positions = (start + ends - 1).clamp_min(0)
            pooled = hidden[torch.arange(len(ids), device=ids.device)[:, None], positions]
        pos = torch.tanh(self.project(pooled.float()))
        flat = pos.flatten(1)
        pairs = torch.stack([torch.cat([pos[:, a], pos[:, b]], -1) for a, b in PAIRS], 1)
        return self.classifier(flat), self.edit(flat).flatten(), self.pair(pairs).squeeze(-1)


def training_loss(outputs, items, variant):
    logits, edit, order = outputs
    device = logits.device
    y = torch.tensor([v["label"] for v in items], device=device)
    loss = F.cross_entropy(logits.float(), y)
    if variant in ("B", "C", "D"):
        target = torch.tensor([v["extent"] for v in items], device=device, dtype=torch.float32)
        valid = target >= 0
        if valid.any():
            loss = loss + .5 * F.smooth_l1_loss(edit[valid].float().sigmoid(), target[valid])
    if variant in ("C", "D"):
        target = torch.tensor([v["order"] for v in items], device=device, dtype=torch.float32)
        valid = target >= 0
        if valid.any():
            loss = loss + .2 * F.binary_cross_entropy_with_logits(order[valid].float(), target[valid])
    return loss

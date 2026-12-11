"""从同一切分的已完成产物重建候选表，兼容第一版 run 目录。"""
import json
import os
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import SGDClassifier
from transformers import (AutoConfig, DebertaV2Config, DebertaV2Model, Qwen3Config, Qwen3Model,
                          XLMRobertaConfig, XLMRobertaModel)

from track1 import lexical, linear
from track1.data import digest, read
from track1.evaluation import bootstrap, difference
from track1.network import MODELS, QWEN_B_FAMILIES, bge_lora, qwen_lora


def run_path(work, value):
    path = Path(value)
    relative = work / path
    if relative.exists() or not path.exists():
        return relative.resolve()
    return path.resolve()


def weight_file(folder, cfg):
    if cfg["family"] in ("linear", "lexical"):
        return folder / f"{cfg['family']}.joblib"
    return folder / "best.pt"


def verify_backbone(state, cfg, hidden):
    family = cfg["family"]
    # 固定发布版本的参数维度，离线校准机器无需下载底座。
    if (cfg["model"], cfg["revision"]) != MODELS[family]:
        config = AutoConfig.from_pretrained(cfg["model"], revision=cfg["revision"], local_files_only=True)
    elif family == "qwen3":
        config = Qwen3Config(hidden_size=2560, num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8,
                             head_dim=128, intermediate_size=9728, vocab_size=151936)
    elif family == "mdeberta":
        config = DebertaV2Config(hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                                 vocab_size=251000, relative_attention=True, position_buckets=256, share_att_key=True,
                                 norm_rel_ebd="layer_norm", pos_att_type=["p2c", "c2p"], position_biased_input=False)
    else:
        width, layers, heads = (768, 12, 12) if family == "xlm" else (1024, 24, 16)
        config = XLMRobertaConfig(hidden_size=width, num_hidden_layers=layers, num_attention_heads=heads,
                                  intermediate_size=4*width, vocab_size=250002, type_vocab_size=1,
                                  max_position_embeddings=8194 if family == "bge-m3" else 514)
    with torch.device("meta"):
        if family == "qwen3":
            backbone = qwen_lora(Qwen3Model(config), cfg)
        elif family == "mdeberta":
            backbone = DebertaV2Model(config)
        else:
            backbone = XLMRobertaModel(config, add_pooling_layer=False)
            if family == "bge-m3" and cfg.get("lora_rank"):
                backbone = bge_lora(backbone, cfg["lora_rank"])
    expected = {f"core.{k}": v.shape for k, v in backbone.named_parameters() if v.requires_grad}
    actual = {k: v.shape for k, v in state.items() if k.startswith("core.")}
    if config.hidden_size != hidden or actual != expected:
        architecture = {"mdeberta": "DeBERTa-v2", "qwen3": "Qwen3 LoRA"}.get(family, "XLM-R")
        raise ValueError(f"{architecture} 底座参数名或形状与模型配置不一致")


def verify_weights(path, cfg, recorded_hash=None):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"{path} 缺少完整权重")
    if recorded_hash is not None and digest(path) != recorded_hash:
        raise ValueError(f"{path} 权重指纹不一致")
    try:
        if cfg["family"] == "linear":
            idf, estimator = joblib.load(path)
            width = linear.VECTORIZER.n_features
            if (not isinstance(estimator, SGDClassifier) or estimator.loss != "log_loss"
                    or estimator.n_features_in_ != width or not np.array_equal(estimator.classes_, [0, 1, 2])
                    or idf.shape != (width,) or estimator.coef_.shape != (3, width) or estimator.intercept_.shape != (3,)
                    or not all(np.isfinite(v).all() for v in (idf, estimator.coef_, estimator.intercept_))):
                raise ValueError("TF-IDF 或三分类器参数无效")
        elif cfg["family"] == "lexical":
            lexical.verify(path, cfg)
        else:
            # 旧版没有文件哈希，流式校验归档 CRC。
            if recorded_hash is None:
                with zipfile.ZipFile(path) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("归档 CRC 不一致")
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) and v.layout == torch.strided
                                                       and v.is_floating_point() and v.numel() for v in state.values()):
                raise ValueError("需要非空稠密浮点权重张量")
            hidden = state["project.weight"].shape[1]
            shapes = {"project.weight": (128, hidden), "project.bias": (128,), "classifier.weight": (3, 512),
                      "classifier.bias": (3,), "edit.weight": (1, 512), "edit.bias": (1,),
                      "pair.0.weight": (64, 256), "pair.0.bias": (64,), "pair.2.weight": (1, 64), "pair.2.bias": (1,)}
            if any(tuple(state[k].shape) != shape for k, shape in shapes.items()):
                raise ValueError("检测头参数形状无效")
            if (cfg["family"] in ("bge-m3", "mdeberta", "qwen3", *QWEN_B_FAMILIES)
                    and {k for k in state if not k.startswith("core.")} != shapes.keys()):
                raise ValueError("检测头参数名与模型配置不一致")
            if cfg["family"] in ("qwen", *QWEN_B_FAMILIES):
                rank = cfg.get("lora_rank", 16)
                adapters = {k for k in state if k.startswith("core.") and ".lora_A." in k}
                if not adapters or any(state[k].ndim != 2 or state[k].shape[0] != rank
                                       or state[k.replace(".lora_A.", ".lora_B.")].shape[1] != rank for k in adapters):
                    raise ValueError("Qwen LoRA 参数无效")
            else:
                verify_backbone(state, cfg, hidden)
            # 按行检查内存映射的权重，避免为整张词嵌入表分配临时张量。
            for name, tensor in state.items():
                if not all(torch.isfinite(rows).all() for rows in torch.atleast_1d(tensor).split(1024)):
                    raise ValueError(f"权重 {name} 含 NaN 或 Inf")
    except Exception as exc:
        raise ValueError(f"{path} 的权重文件无法用于该模型：{exc}") from exc


def reject_control(cfg):
    if cfg["candidate"] == "qwen-D" or (cfg["family"] == "qwen" and cfg.get("variant") == "D"):
        raise ValueError("qwen-D 是负对照，不能用于融合或冻结")


def require_submission_model(run, evidence):
    reject_control(run.cfg)
    if run.cfg["candidate"] == "qwen-C" and not admitted_c(run, evidence):
        raise ValueError("qwen-C 缺少该种子及同配置复跑的 B、D 配对证据")


@dataclass
class Run:
    name: str
    cfg: dict
    probs: np.ndarray
    sample: tuple
    normalized: np.ndarray | None = None

    def record(self):
        return dict(candidate=self.cfg["candidate"], seed=self.cfg["seed"], dir=self.name, macro_f1=self.sample[0])


def completed(work, folder, rows, split_hash):
    cfg = read(folder / "config.json")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("candidate"), str):
        raise ValueError(f"{folder} 模型配置无效")
    if cfg["split"] != split_hash:
        raise ValueError(f"{folder} 与评测切分不匹配")
    family, _, variant = cfg["candidate"].rpartition("-")
    if (cfg["family"] not in {"linear", "lexical", *MODELS}
            or cfg["family"] != (family or cfg["candidate"])
            or (cfg["family"] in ("bge-m3", "mdeberta", "qwen3") and variant not in ("A", "B"))
            or (cfg["family"] in QWEN_B_FAMILIES and variant != "B")
            or (cfg["family"] == "lexical" and cfg["candidate"] not in lexical.CANDIDATES)
            or type(cfg["seed"]) is not int or (family and cfg.get("variant") != variant)):
        raise ValueError(f"{folder} 的模型配置与候选名不一致")
    scores = read(folder / "metrics.json")
    if not isinstance(scores, dict):
        raise ValueError(f"{folder} 开发指标无效")
    if variant == "D" and cfg.get("augmentation", {}).get("aug_share") is not None:
        manifest = read(folder / "augmentation_manifest.json")
        if (manifest["aug_draws_per_epoch"] < manifest["rows"]
                and read(folder / "runtime.json").get("order_shuffle_pool") != "drawn_epoch_rows"):
            raise ValueError(f"{folder} 使用了旧顺序目标池，需要重训")
    if cfg["family"] == "lexical":
        for key in ("weights_sha256", "config_sha256", "dev_sha256", "format_sha256"):
            if not isinstance(scores.get(key), str) or not scores[key].strip():
                raise ValueError(f"{folder} 缺少有效的实验指纹 {key}")
    weight = weight_file(folder, cfg)
    verify_weights(weight, cfg, scores.get("weights_sha256", cfg.get("weights_sha256")))
    for key, name in (("config_sha256", "config.json"), ("dev_sha256", "dev_predictions.json"),
                      ("format_sha256", "dev_format_predictions.json")):
        if key in scores and digest(folder / name) != scores[key]:
            raise ValueError(f"{folder / name} 指纹不一致")
    probs = read_probabilities(folder / "dev_predictions.json", rows)
    sample = bootstrap(rows, probs)
    if (not np.isclose(sample[0], scores["macro_f1"], rtol=0, atol=1e-8)
            or scores.get("n", len(rows)) != len(rows)):
        raise ValueError(f"{folder} 开发分数或篇数与预测不一致")
    normalized = read_probabilities(folder / "dev_format_predictions.json", rows) if "format_sha256" in scores else None
    return Run(os.path.relpath(folder.resolve(), work.resolve()), cfg, probs, sample, normalized)


def read_probabilities(path, rows):
    saved = read(path)
    by_id = {r["id"]: r["p"] for r in saved}
    if len(by_id) != len(saved) or by_id.keys() != {r["id"] for r in rows}:
        raise ValueError(f"{path} 开发预测 ID 不一致")
    probs = np.array([by_id[r["id"]] for r in rows], dtype=float)
    if (probs.shape != (len(rows), 3) or not np.isfinite(probs).all() or (probs < 0).any()
            or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-5)):
        raise ValueError(f"{path} 开发概率无效")
    return probs


def catalog(work, rows, split_hash):
    runs = {}
    for folder in sorted((work / "runs").glob("*")):
        if not (folder / "metrics.json").is_file():
            continue
        try:
            run = completed(work, folder, rows, split_hash)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"跳过未验证的实验 {folder.name}：{exc}", flush=True)
            continue
        runs[run.name] = run
    return runs


def order_study(cfg):
    return json.dumps({k: v for k, v in cfg.items() if k not in ("candidate", "variant", "seed")}, sort_keys=True)


def order_evidence(runs):
    groups = {}
    for run in runs:
        if run.cfg["family"] == "qwen":
            group = groups.setdefault(order_study(run.cfg), {})
            group.setdefault(run.cfg["seed"], defaultdict(list))[run.cfg["variant"]].append(run)
    evidence = {}
    for key, group in groups.items():
        comparisons = {}
        winners_by_seed = []
        for seed, variants in group.items():
            if not {"B", "C", "D"} <= variants.keys():
                continue
            # 对照有多个目录时取分数最高者，平局按目录名稳定选择。
            controls = {v: min(variants[v], key=lambda r: (-r.sample[0], r.name)) for v in ("B", "D")}
            winners = set()
            for run in variants["C"]:
                deltas = []
                for variant, ref in controls.items():
                    pair = difference(run.sample, ref.sample)
                    label = f"{seed}:C-{variant}"
                    if len(variants["C"]) > 1:
                        label += f":{run.name}"
                    comparisons[label] = dict(pair, run=run.name, reference=ref.name)
                    deltas.append(pair["delta"])
                if min(deltas) > 0:
                    winners.add(run.name)
            winners_by_seed.append(winners)
        admitted = set()
        if len(winners_by_seed) >= 2 and all(winners_by_seed):
            admitted = set.union(*winners_by_seed)
        evidence[key] = admitted, comparisons
    return evidence


def admitted_c(run, evidence):
    admitted, _ = evidence.get(order_study(run.cfg), (set(), {}))
    return run.name in admitted


def references(runs, incumbent=None):
    evidence = order_evidence(runs)
    eligible = [r for r in runs if r.cfg["candidate"] != "qwen-D"
                and (r.cfg["candidate"] != "qwen-C" or admitted_c(r, evidence))]
    result = {}
    for key, pool in (("best_single", eligible), ("linear", [r for r in eligible if r.cfg["family"] == "linear"])):
        if pool:
            result[key] = max(pool, key=lambda r: (r.sample[0], r.name == incumbent))
    return result


def samples(refs):
    return {key: (run.name, run.sample) for key, run in refs.items()}

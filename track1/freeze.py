"""冻结与复验单模型或融合模型所需的文件、版本和推理设置。"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

from track1 import lexical
from track1.data import digest, read, verified_split, write
from track1.ensemble import predict_ensemble, validate_mix, validate_routing
from track1.network import QWEN4_FAMILIES
from track1.runs import catalog, completed, order_evidence, references, reject_control, require_submission_model, run_path, weight_file
from track1.train import inference_batch, predict_rows

ROOT = Path(__file__).resolve().parents[1]
LEGACY = {"run", "weights_sha256", "config_sha256"}


def check_lock(saved, actual):
    if set(saved) == LEGACY:
        actual = {k: actual.get(k) for k in LEGACY}
    if saved != actual:
        raise ValueError("冻结指纹不匹配，请核对模型、切分及推理环境")


def member(work, folder, split_hash, single, *, eval_batch=1):
    cfg = read(folder / "config.json")
    reject_control(cfg)
    if cfg["split"] != split_hash:
        raise ValueError("冻结模型与切分指纹不匹配")
    weight = weight_file(folder, cfg)
    if not weight.is_file() or not weight.stat().st_size:
        raise ValueError(f"{folder} 缺少完整权重")
    result = dict(run=os.path.relpath(folder.resolve(), work.resolve()), weights_sha256=digest(weight),
                  config_sha256=digest(folder / "config.json"), model=cfg.get("model", cfg["candidate"]),
                  model_revision=cfg.get("revision"), tokenizer_revision=cfg.get("revision"))
    if cfg["family"] == "linear":
        settings = dict(features="char_tfidf_3_5", batch=1 if single else 32)
    elif cfg["candidate"] == "lexical-context":
        settings = dict(features="full_document_char_1_6_word_1_3", batch=lexical.BATCH_SIZE,
                        style_features=253, stack="train_oof_lr_platt_svc_hgb_length_script")
    elif cfg["family"] == "lexical":
        settings = dict(features="full_document_char_2_6_word_1_2", batch=lexical.BATCH_SIZE,
                        style_weight=lexical.STYLE_WEIGHT if cfg["candidate"] == "lexical-style" else 0.)
    else:
        settings = dict(layout=cfg.get("layout", "windows"), tokens=cfg["tokens"], quantized=cfg["quantized"],
                        batch=inference_batch(eval_batch), tokenizer=cfg["model"])
        if cfg["family"] == "mdeberta":
            settings["tokenizer_file_order"] = ["spm.model", "tokenizer.json"]
        else:
            settings["use_fast"] = True
        if cfg["family"] == "qwen3":
            settings.update(attn_implementation="sdpa", use_cache=False)
        if cfg["family"] in QWEN4_FAMILIES:
            settings.update(tokenizer_subfolder="tokenizer-compat", split_special_tokens=True)
            if cfg.get("ple_cpu_offload"):
                settings["ple_cpu_offload"] = True
            if "quantization" in cfg:
                settings["quantization"] = cfg["quantization"]
        base = Path(cfg["model"])
        if base.is_dir():
            files = list(base.iterdir())
            if cfg["family"] in QWEN4_FAMILIES:
                files.extend((base / "tokenizer-compat").glob("*"))
            result["local_base_sha256"] = {str(p.relative_to(base)): digest(p) for p in sorted(files)
                                           if p.is_file() and p.suffix in (".json", ".safetensors", ".bin", ".model", ".txt")}
    result["inference"] = dict(settings, input="text", labels=["HWT", "LGT", "HLT"], decision="argmax")
    return result


def reference_fingerprints(work, names, split_hash, *, eval_batch=1):
    members = {}
    for name in set(names.values()):
        folder = work / name
        members[name] = dict(member(work, folder, split_hash, single=False, eval_batch=eval_batch),
                             dev_sha256=digest(folder / "dev_predictions.json"))
    return {key: members[name] for key, name in names.items()}


def frozen_eval_batch(fingerprint):
    """从首个神经网络成员或参照模型读取冻结的评估批大小。"""
    members = fingerprint.get("members", [fingerprint])
    for info in (*members, *fingerprint.get("comparison_references", {}).values()):
        settings = info.get("inference", {})
        if "layout" in settings:
            return settings["batch"]
    return 1


def frozen(work, run_dir=None, ensemble=None, device=None, *, verify_references=False, eval_batch=None):
    work = Path(work)
    lock = work / "freeze.json"
    saved = read(lock) if lock.exists() else None
    eval_batch = inference_batch(frozen_eval_batch(saved or {}) if eval_batch is None else eval_batch)
    if (work / "blind.json").exists() and saved is None:
        raise ValueError("盲评缓存缺少对应的 freeze.json")
    if run_dir is not None and ensemble is not None:
        raise ValueError("请指定一个 run 或一份融合方案")
    split_path = work / "split.json"
    raw = work / "raw/train.json"
    split = verified_split(split_path, raw if verify_references and raw.is_file() else None)
    split_hash = digest(split_path)
    if ensemble is not None:
        doc = read(ensemble)
        spec = doc.get("ensemble", doc)
    else:
        spec = saved.get("ensemble") if saved and run_dir is None else None
    if spec is not None:
        members = spec["members"]
        if (spec["version"] not in (1, 2) or spec["split_sha256"] != split_hash or len(members) < (1 if "bias" in spec else 2)
                or len({m["run"] for m in members}) != len(members)):
            raise ValueError("融合成员或切分指纹不一致")
        validate_mix(spec["weights"], spec["temperatures"], len(members), spec.get("bias", (0., 0., 0.)))
        if spec["version"] == 2:
            validate_routing(spec)
        elif "routing" in spec:
            raise ValueError("语种路由需要版本 2 融合方案")
        manifests = []
        for m in members:
            folder = run_path(work, m["run"])
            info = member(work, folder, split_hash, single=True, eval_batch=eval_batch)
            if (any(m[k] != info[k] for k in LEGACY)
                    or digest(folder / "dev_predictions.json") != m["dev_sha256"]):
                raise ValueError(f"融合成员 {folder} 与校准时的指纹不一致")
            manifests.append(info)
        target = spec
        spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        fp = dict(ensemble=spec, ensemble_sha256=spec_hash, members=manifests)
    else:
        run = run_dir if run_dir is not None else saved["run"] if saved else read(work / "winner.json")["dir"]
        target = run_path(work, run)
        fp = member(work, target, split_hash, single=False, eval_batch=eval_batch)
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    code = {p.name: digest(p) for p in sorted((ROOT / "track1").glob("*.py"))}
    code["research/track1_triplet_pilot.py"] = digest(ROOT / "research/track1_triplet_pilot.py")
    fp.update(version=2, source_sha256=split["source_sha256"], split_sha256=split_hash, uv_lock_sha256=digest(ROOT / "uv.lock"),
              git_head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
              code_sha256=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
              device=str(device), torch_version=str(torch.__version__),
              autocast=("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "off")
    if spec is not None and spec["version"] == 2:
        fp["inference"] = dict(input="text", optional_input=["lang"], decision="argmax")
        fp["inference_sha256"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()
    if saved is not None:
        if "comparison_references" in saved:
            refs = saved["comparison_references"]
            if verify_references:
                refs = reference_fingerprints(work, {key: info["run"] for key, info in refs.items()}, split_hash,
                                              eval_batch=eval_batch)
            fp["comparison_references"] = refs
        check_lock(saved, fp)
    return target, fp


def freeze(work, run_dir=None, ensemble=None, device=None, *, eval_batch=None):
    target, fp = frozen(work, run_dir, ensemble, device, verify_references=True, eval_batch=eval_batch)
    # 已有盲评的旧锁保留其历史字段，不能把当前环境追认为首次盲评环境。
    lock = work / "freeze.json"
    if (work / "blind.json").exists():
        return target, read(lock)
    if "comparison_references" not in fp:
        groups = read(work / "split.json")["groups"]
        dev = [dict(id=f"{gid}/{label}", label=label, cluster=cluster)
               for gid, (phase, _, cluster) in groups.items() if phase == "dev" for label in range(3)]
        pool = catalog(work, dev, fp["split_sha256"])
        selected = [m["run"] for m in fp["members"]] if "ensemble" in fp else [fp["run"]]
        for name in selected:
            if name not in pool:
                pool[name] = completed(work, work / name, dev, fp["split_sha256"])
        evidence = order_evidence(pool.values())
        for name in selected:
            require_submission_model(pool[name], evidence)
        winner = work / "winner.json"
        refs = references(list(pool.values()), read(winner)["dir"] if winner.exists() else None)
        fp["comparison_references"] = reference_fingerprints(
            work, {k: r.name for k, r in refs.items()}, fp["split_sha256"],
            eval_batch=frozen_eval_batch(fp) if eval_batch is None else eval_batch)
        write(lock, fp)
    return target, fp


def predict_target(work, target, rows, device, *, eval_batch=1):
    if isinstance(target, dict):
        return predict_ensemble(work, target, rows, device, eval_batch=eval_batch)
    return predict_rows(target, rows, device, eval_batch=eval_batch)

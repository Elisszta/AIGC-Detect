"""按来源簇比较同预算实验，开发阶段逐步保留可提交的版本。"""
import gc
import hashlib
import json
from collections import Counter, defaultdict

import torch

from track1 import lexical, linear
from track1.data import dataset, digest, official, prepare, read, verified_split, write
from track1.evaluation import bootstrap, difference, evaluate, format_metrics, format_probabilities, paired, slice_masks, thresholds
from track1.runs import catalog, completed, order_evidence, references
from track1.freeze import freeze, frozen, predict_target
from track1.network import DECODERS, MODELS, encode, tokenizer
from track1.train import fit_neural, predict_rows, report, save_dev_metrics, save_format_report


def sources(work):
    raw = official(work / "raw/train.json")
    split = work / "split.json"
    if not split.exists() or read(split)["source_sha256"] != digest(raw):
        prepare(raw, split)
    else:
        verified_split(split, raw)
    return raw, split


SWEEP_DEFAULTS = dict(layout="windows", warmup_ratio=0., lr_schedule="constant", lora_rank=None, lora_targets="default",
                      grad_checkpointing=False, edit_target="ngram3")


def run_config(name, seed, study, args, models):
    family, _, variant = name.rpartition("-")
    family = family or name
    cfg = dict(family=family, candidate=name, seed=seed, split=study["split"], version=1)
    if name in ("lexical-style", "lexical-context"):
        cfg["variant"] = variant
    elif family not in ("linear", "lexical"):
        cfg.update(variant=variant, model=str(models[family][0]), revision=models[family][1],
                   tokens=args.tokens, batch=args.batch, accum=args.accum, epochs=args.epochs,
                   save_steps=args.save_steps, quantized=study["quantized"] and family in DECODERS,
                   lr=getattr(args, "lr", None) or (1e-4 if family in DECODERS else 2e-5))
        # 显式使用默认参数时也能命中原版配置和断点哈希。
        for key, default in SWEEP_DEFAULTS.items():
            value = study.get(key, getattr(args, key, default))
            if value == default or (key == "lora_targets" and family != "qwen"):
                continue
            if key == "lora_rank" and family != "bge-m3" and (family not in DECODERS or value == 16):
                continue
            cfg[key] = value
    return cfg


def select(work, study, active, runs, rows, slices):
    incumbent = read(work / "winner.json")["dir"] if (work / "winner.json").exists() else None
    refs = references(list(runs.values()), incumbent)
    if "best_single" in refs:
        write(work / "winner.json", refs["best_single"].record())
    else:
        (work / "winner.json").unlink(missing_ok=True)
    evidence = order_evidence(active)
    admit, comparisons = next(iter(evidence.values()), (False, {}))
    all_scores = []
    for run in runs.values():
        comparisons_to_refs = {k: dict(run=ref.name, **difference(run.sample, ref.sample)) for k, ref in refs.items()}
        all_scores.append(dict(run.record(), paired_by_cluster=comparisons_to_refs))
        path = work / run.name / "metrics.json"
        old = read(path)
        result = dict(old, slices=old.get("slices", {}).copy())
        if old.get("train_quartiles") != slices[0] or run.normalized is None:
            result.update(evaluate(rows, run.probs, slices))
        if run.normalized is not None:
            result.setdefault("slices", {})["format_normalized"] = format_metrics(rows, run.probs, run.normalized)
        result["paired_by_cluster"] = comparisons_to_refs
        if result != old:
            write(path, result)
    write(work / "comparison.json", {"study": study, "runs": [r.record() for r in active],
          "paired_by_cluster": comparisons, "admit_order": bool(admit), "global_runs": all_scores})


def train_suite(work, source, split, args, device, models=MODELS, quantized=True):
    train, dev_rows = (dataset(source, split, name) for name in ("train", "dev"))
    slices = slice_masks(dev_rows, thresholds(train))
    split_hash = digest(split)
    study = dict(split=split_hash, tokens=args.tokens, batch=args.batch, accum=args.accum, epochs=args.epochs,
                 save_steps=args.save_steps, models={k: [str(path), rev] for k, (path, rev) in models.items()},
                 quantized=quantized, version=1)
    study.update({k: getattr(args, k) for k, default in SWEEP_DEFAULTS.items() if getattr(args, k, default) != default})
    if getattr(args, "lr", None) is not None:
        study["lr"] = args.lr
    runs = catalog(work, dev_rows, split_hash)

    def matches(run):
        cfg = run.cfg
        return (cfg["family"] in {"linear", "lexical", *models}
                and cfg == run_config(cfg["candidate"], cfg["seed"], study, args, models))

    active = [r for r in runs.values() if matches(r)]
    select(work, study, active, runs, dev_rows, slices)
    for family in ("linear", "lexical", "xlm", "xlm-large", "qwen", "bge-m3", "mdeberta", "qwen3"):
        variants = [name for name in args.models if (name.rpartition("-")[0] or name) == family]
        if not variants:
            continue
        enc = dev_enc = pad = None
        seeds = args.seeds if family in DECODERS else args.seeds[:1]
        for seed in seeds:
            for name in variants:
                cfg = run_config(name, seed, study, args, models)
                key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
                folder = work / "runs" / f"{name}-{seed}-{key}"
                run_id = str(folder.relative_to(work))
                if run_id not in runs:
                    folder.mkdir(parents=True, exist_ok=True)
                    if (folder / "config.json").exists() and read(folder / "config.json") != cfg:
                        raise ValueError(f"{folder} 已有不同的训练配置")
                    write(folder / "config.json", cfg)
                    # 重训前撤销旧的完成标记，避免中断后把新的一轮权重配上旧预测。
                    (folder / "metrics.json").unlink(missing_ok=True)
                    print(f"开始 {folder.name}", flush=True)
                    if family == "linear":
                        path = folder / "linear.joblib"
                        linear.fit(train, path, seed)
                        report(folder, dev_rows, linear.predict(dev_rows, path), slices)
                    elif family == "lexical":
                        path = folder / "lexical.joblib"
                        lexical.fit(train, path, cfg)
                        report(folder, dev_rows, lexical.predict(dev_rows, path), slices)
                    else:
                        if enc is None:
                            tok = tokenizer(cfg)
                            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                            enc = encode(tok, train, cfg)
                            dev_enc = encode(tok, dev_rows, cfg, supervised=False)
                            counts = defaultdict(Counter)
                            for item in enc:
                                counts[f'{item["label"]}/{item["lang"]}'].update(item["order"])
                            write(work / f"order-{family}-{key}.json", dict(counts))
                        fit_neural(folder, cfg, enc, dev_enc, dev_rows, pad, device,
                                   slices=slices)
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    run = completed(work, folder, dev_rows, split_hash)
                    runs[run_id] = run
                    active.append(run)
                    select(work, study, active, runs, dev_rows, slices)
                elif runs[run_id].cfg != cfg:
                    raise ValueError(f"{folder} 已有不同的训练配置")
                elif runs[run_id].normalized is None:
                    # 只为本次请求的旧 run 补推。全局选型可直接使用其余 run 已验证的原文概率。
                    run = runs[run_id]
                    run.normalized = format_probabilities(dev_rows, run.probs, lambda items: predict_rows(folder, items, device))
                    result = read(folder / "metrics.json")
                    save_format_report(folder, dev_rows, run.probs, run.normalized, result)
                    save_dev_metrics(folder, result)
                print(f'{name} seed={seed} 开发 Macro-F1 {runs[run_id].sample[0]:.5f}', flush=True)


def predict_one(text, lang=None, *, work=None):
    """对一篇成文返回官方整数标签；lang 为官方可选字段。"""
    from pathlib import Path
    work = Path(work or "work")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target, _ = frozen(work, device=device)
    return int(predict_target(work, target, [{"text": text, "lang": lang}], device)[0].argmax())


def blind(work, device, run_dir=None, ensemble=None):
    source, split = work / "raw/train.json", work / "split.json"
    verified_split(split, source)
    target, fingerprint = freeze(work, run_dir, ensemble, device)
    path = work / "blind.json"
    if path.exists():
        old = read(path)
        if old["frozen"] != fingerprint:
            raise ValueError("盲评缓存与冻结记录不一致")
        return old
    cuts = thresholds(dataset(source, split, "train"))
    rows = dataset(source, split, "blind")
    if not rows:
        raise ValueError("没有独立盲评样本")
    probs = predict_target(work, target, rows, device)
    predictions = {target: probs} if not isinstance(target, dict) else {}
    comparisons = {}
    for key, info in fingerprint["comparison_references"].items():
        folder = (work / info["run"]).resolve()
        if folder not in predictions:
            predictions[folder] = predict_rows(folder, rows, device)
        comparisons[key] = info["run"], bootstrap(rows, predictions[folder])
    result = {"frozen": fingerprint, "metrics": evaluate(rows, probs, slice_masks(rows, cuts), comparisons, interval=True)}
    normalized = format_probabilities(rows, probs, lambda items: predict_target(work, target, items, device))
    result["metrics"]["slices"]["format_normalized"] = format_metrics(rows, probs, normalized)
    write(path, result)
    return result

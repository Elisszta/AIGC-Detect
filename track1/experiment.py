"""按来源簇比较同预算实验，开发阶段逐步保留可提交的版本。"""
import gc
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import torch

from track1 import linear
from track1.data import dataset, digest, official, prepare, read, write
from track1.network import MODELS, encode, tokenizer
from track1.train import fit_neural, predict_rows, report


def sources(work):
    raw = official(work / "raw/train.json")
    split = work / "split.json"
    if not split.exists() or read(split)["source_sha256"] != digest(raw):
        prepare(raw, split)
    return raw, split


def paired(rows, left, right, seed=41):
    groups = np.unique([r["cluster"] for r in rows], return_inverse=True)[1]
    y = np.array([r["label"] for r in rows])
    tables = []
    for pred in (left, right):
        table = np.zeros((groups.max() + 1, 3, 3), dtype=int)
        np.add.at(table, (groups, y, np.argmax(pred, axis=1)), 1)
        tables.append(table)

    def macro(cm):
        return (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(1000):
        idx = rng.integers(0, len(tables[0]), len(tables[0]))
        deltas.append(macro(tables[0][idx].sum(0)) - macro(tables[1][idx].sum(0)))
    diff = macro(tables[0].sum(0)) - macro(tables[1].sum(0))
    return {"delta": float(diff), "ci95": np.quantile(deltas, [.025, .975]).tolist()}


def select(work, study, records, rows):
    comparisons = {}
    c_runs = []
    for record in records:
        if record["candidate"] != "qwen-C":
            continue
        others = {r["candidate"]: r for r in records if r["seed"] == record["seed"]}
        if not {"qwen-B", "qwen-D"} <= others.keys():
            continue
        c_runs.append(record)
        for key in ("qwen-B", "qwen-D"):
            a, b = (read(work / r["dir"] / "dev_predictions.json") for r in (record, others[key]))
            if [x["id"] for x in a] != [r["id"] for r in rows] or [x["id"] for x in b] != [r["id"] for r in rows]:
                raise ValueError("配对比较的开发 ID 未对齐")
            comparisons[f'{record["seed"]}:C-{key[-1]}'] = paired(rows, [v["p"] for v in a], [v["p"] for v in b])
    admit_c = len(c_runs) >= 2 and all(v["delta"] > 0 for v in comparisons.values())
    eligible = [r for r in records if r["candidate"] != "qwen-D" and (r["candidate"] != "qwen-C" or admit_c)]
    if eligible:
        best = max(eligible, key=lambda r: r["macro_f1"])
        write(work / "winner.json", best)
    write(work / "comparison.json", {"study": study, "runs": records, "paired_by_cluster": comparisons, "admit_order": admit_c})


def train_suite(work, source, split, args, device, models=MODELS, quantized=True):
    train, dev_rows = (dataset(source, split, name) for name in ("train", "dev"))
    split_hash = digest(split)
    study = dict(split=split_hash, tokens=args.tokens, batch=args.batch, accum=args.accum, epochs=args.epochs,
                 models={k: [str(path), rev] for k, (path, rev) in models.items()}, quantized=quantized, version=1)
    previous = read(work / "comparison.json") if (work / "comparison.json").exists() else {}
    records = previous.get("runs", []) if previous.get("study") == study else []
    for family in ("linear", "xlm", "qwen"):
        variants = [name for name in args.models if name.split("-")[0] == family]
        if not variants:
            continue
        enc = dev_enc = pad = None
        seeds = args.seeds if family == "qwen" else args.seeds[:1]
        for seed in seeds:
            for name in variants:
                cfg = dict(family=family, candidate=name, seed=seed, split=split_hash, version=1)
                if family != "linear":
                    cfg.update(variant=name.split("-")[1], model=str(models[family][0]), revision=models[family][1],
                               tokens=args.tokens, batch=args.batch, accum=args.accum, epochs=args.epochs,
                               save_steps=args.save_steps, quantized=quantized and family == "qwen",
                               lr=1e-4 if family == "qwen" else 2e-5)
                key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
                folder = work / "runs" / f"{name}-{seed}-{key}"
                folder.mkdir(parents=True, exist_ok=True)
                write(folder / "config.json", cfg)
                if not (folder / "metrics.json").exists():
                    print(f"开始 {folder.name}", flush=True)
                    if family == "linear":
                        path = folder / "linear.joblib"
                        linear.fit(train, path, seed)
                        report(folder, dev_rows, linear.predict(dev_rows, path))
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
                        fit_neural(folder, cfg, enc, dev_enc, dev_rows, pad, device)
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                record = dict(candidate=name, seed=seed, dir=str(folder.relative_to(work)),
                              macro_f1=read(folder / "metrics.json")["macro_f1"])
                print(f'{name} seed={seed} 开发 Macro-F1 {record["macro_f1"]:.5f}', flush=True)
                if record not in records:
                    records = [r for r in records if (r["candidate"], r["seed"]) != (name, seed)]
                    records.append(record)
                    select(work, study, records, dev_rows)


def frozen(work):
    lock = work / "freeze.json"
    frozen_record = read(lock) if lock.exists() else None
    run = frozen_record["run"] if frozen_record else read(work / "winner.json")["dir"]
    folder = work / run
    cfg = read(folder / "config.json")
    weights = folder / ("linear.joblib" if cfg["family"] == "linear" else "best.pt")
    fingerprint = dict(run=run, weights_sha256=digest(weights), config_sha256=digest(folder / "config.json"))
    if frozen_record and fingerprint != frozen_record:
        raise ValueError("冻结后的权重或模型配置发生变化")
    return folder, fingerprint


def predict_one(text, lang=None, *, work=None):
    """对一篇成文返回官方整数标签；lang 为官方可选字段。"""
    from pathlib import Path
    folder, _ = frozen(Path(work or "work"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return int(predict_rows(folder, [{"text": text, "lang": lang}], device)[0].argmax())


def blind(work, device):
    folder, fingerprint = frozen(work)
    path = work / "blind.json"
    if path.exists():
        old = read(path)
        if old["frozen"] != fingerprint:
            raise ValueError("该工作目录已评估其他冻结模型；保留首次盲评记录")
        return old
    source, split = sources(work)
    if read(folder / "config.json")["split"] != digest(split):
        raise ValueError("冻结模型与盲评切分不匹配")
    write(work / "freeze.json", fingerprint)
    rows = dataset(source, split, "blind")
    if not rows:
        raise ValueError("没有独立盲评样本")
    from track1.data import metrics
    result = {"frozen": fingerprint, "metrics": metrics(rows, predict_rows(folder, rows, device))}
    write(path, result)
    return result

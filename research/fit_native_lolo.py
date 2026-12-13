"""在原生官方训练数据上执行固定轮数的 pt/ar 留一语种实验。"""

import argparse
import fcntl
import hashlib
import json
import math
import mmap
import pickle
import re
from pathlib import Path

import torch

from research import lolo_routing as routing
from track1 import data, network, train
from track1.experiment import run_config
from track1.runs import verify_weights

RUNS = {
    "Q4": ("qwen4-35b-fp8-B", "ea955c2f495d"),
    "Q35": ("qwen3.5-4b-B", "fd522b5da8dd"),
    "B": ("bge-m3-B", "398493d10bce"),
}
EFFECTIVE_BATCH = 8
MONITOR_SIZE = 96
# 官方源文件每行一个三联组。用字节 ID 匹配允许的组，随后才解码对应 JSON。
RAW_GROUP = re.compile(rb'(?m)^  \{"group_id"\s*:\s*"(train-\d+)"')


def verified_recipe(model):
    candidate, run_id = RUNS[model]
    bge = model == "B"
    args = argparse.Namespace(tokens=1536, batch=1, accum=EFFECTIVE_BATCH, epochs=2 if bge else 1,
                              save_steps=100, lr=1e-4, layout="contiguous", edit_target="multiscale",
                              lora_rank=16, grad_checkpointing=bge, warmup_ratio=.06 if bge else 0.,
                              lr_schedule="cosine" if bge else "constant")
    cfg = run_config(candidate, 41, dict(split=data.V1_SPLIT_SHA256, quantized=True), args, network.MODELS)
    if routing.sha256(json.dumps(cfg, sort_keys=True).encode())[:12] != run_id:
        raise ValueError(f"{candidate} 回退配方与已核验的运行编号 {run_id} 不一致")
    return cfg


def source_config(work, model, override, training_sha, source_sha):
    recipe = verified_recipe(model)
    candidate, run_id = RUNS[model]
    if override is None:
        path = work / "runs" / f"{candidate}-41-{run_id}" / "config.json"
        if not path.exists():
            return dict(recipe, split=training_sha), dict(run_id=run_id, origin="verified_recipe")
    else:
        routing.reject_blind_path(override)
        path = override if override.name == "config.json" else override / "config.json"
    blob = routing.read_artifact(path)
    cfg = routing.decode_artifact(blob, source_sha)
    if isinstance(cfg, dict):
        for key, default in (("warmup_ratio", 0.), ("lr_schedule", "constant")):
            if key not in recipe and cfg.get(key) == default:
                del cfg[key]
    if cfg != recipe:
        raise ValueError(f"{path} 与 {candidate} 已核验的无增强配方不符")
    return dict(cfg, split=training_sha), dict(run_id=run_id, path=str(path.resolve()), sha256=routing.sha256(blob))


def source_rows(path, groups, source_sha):
    routing.reject_blind_path(path)
    allowed = {gid.encode(): gid for gid in groups}
    rows = {}
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != source_sha:
            raise ValueError("原始数据与已核验的官方源文件 SHA-256 不一致")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as raw:
            for match in RAW_GROUP.finditer(raw):
                gid = allowed.get(match[1])
                if gid is None:
                    continue
                if gid in rows:
                    raise ValueError(f"原始数据含重复组 {gid}")
                end = raw.find(b"\n", match.end())
                record = json.loads(raw[match.start():end].rstrip().removesuffix(b","))
                _, language, cluster = groups[gid]
                if (record["group_id"] != gid or any(not isinstance(record.get(key), str) or not record[key].strip()
                                                     for key in data.FIELDS)):
                    raise ValueError(f"原始三联组无效：{gid}")
                rows[gid] = [dict(id=f"{gid}/{label}", group=gid, cluster=cluster, lang=language, label=label,
                                  text=record[key], original=record[data.FIELDS[0]])
                             for label, key in enumerate(data.FIELDS)]
    if rows.keys() != groups.keys():
        raise ValueError(f"原始数据缺少 {len(groups.keys() - rows.keys())} 个所需三联组")
    return rows


def load_native_rows(work, source_sha, groups, training, panels, stress, holdout):
    holdout_clusters = {cluster for _, lang, cluster in groups.values() if lang == holdout}
    monitor = {gid: entry for gid, entry in sorted(groups.items())
               if entry[0] == "dev" and entry[2] not in holdout_clusters}
    monitor = dict(list(monitor.items())[:math.ceil(MONITOR_SIZE / len(routing.CLASSES))])
    requested = {**training, **panels["excluded_train"], **panels["dev"], **monitor}
    rows = source_rows(work / "raw/train.json", requested, source_sha)

    def expand(subset):
        return [row for gid in sorted(subset) for row in rows[gid]]

    train_rows = expand(training)
    monitor_rows = expand(monitor)[:MONITOR_SIZE]
    if not monitor_rows:
        raise ValueError(f"{holdout} 的 LOLO 缺少非留出语种 Dev 监控切片")
    if any(row["lang"] == holdout or "aug_kind" in row for row in train_rows):
        raise ValueError("原生训练行含留出语种或增强记录")
    if [(row["id"], row["label"], row["cluster"]) for row in train_rows] != routing.native_examples(training):
        raise ValueError("原生训练行与训练组索引不一致")
    targets = {name: expand(subset) for name, subset in panels.items()}
    targets["a1"] = []
    for gid, edit in sorted(stress.items()):
        parent = rows[gid][0]
        if "source_sha256" in edit and edit["source_sha256"] != routing.sha256(parent["text"].encode()):
            raise ValueError(f"{gid} 的 A1 父文指纹不一致")
        targets["a1"].append(dict(parent, id=routing.a1_id(gid), text=edit["text"], label=2, aug_kind="a1"))
    return train_rows, monitor_rows, targets


def read_resume_state(checkpoint):
    routing.reject_blind_path(checkpoint)
    if checkpoint.is_symlink() or not checkpoint.is_file():
        raise ValueError(f"{checkpoint} 缺少实际训练断点")
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError(f"{checkpoint} 无法读取训练断点：{exc}") from exc
    if not isinstance(state, dict) or type(state.get("updates")) is not int:
        raise ValueError(f"{checkpoint} 缺少有效的更新数")
    return state


def fit_final_weights(folder, cfg, train_rows, monitor_rows, device, micro_batch):
    expected = cfg["epochs"] * math.ceil(len(train_rows) / EFFECTIVE_BATCH)
    checkpoint = folder / "resume.pt"
    state = read_resume_state(checkpoint) if checkpoint.exists() else None
    if state is None or state["updates"] < expected:
        del state
        tok = network.tokenizer(cfg)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        items = network.encode(tok, train_rows, cfg)
        monitor = network.encode(tok, monitor_rows, cfg, supervised=False)
        train.fit_neural(folder, cfg, items, monitor, monitor_rows, pad, device, stop_at=expected,
                         micro_batch=micro_batch, eval_batch=1)
        state = read_resume_state(checkpoint)
    if state["updates"] != expected:
        raise ValueError(f"{checkpoint} 的更新数为 {state['updates']}，预期 {expected}")
    final = folder / "best.pt"
    train.save_state(final, state["weights"])
    verify_weights(final, cfg)
    return expected, data.digest(final)


def target_rows(targets, holdout):
    rows = [row for subset in targets.values() for row in subset]
    ids = set()
    for row in rows:
        if row["lang"] != holdout or row["id"] in ids:
            raise ValueError(f"评估切片含跨语种或重复 ID {row['id']}")
        ids.add(row["id"])
    return rows


def split_predictions(records, targets, holdout):
    ids = [row["id"] for row in target_rows(targets, holdout)]
    probabilities = routing.index_probabilities(records, ids, "原生 LOLO 推理")
    keyed = dict(zip(ids, probabilities.tolist(), strict=True))
    return {name: [dict(id=row["id"], p=keyed[row["id"]]) for row in rows] for name, rows in targets.items()}


def run_folder(work, out_root, holdout, model):
    folder = (out_root / holdout / model).resolve()
    routing.reject_blind_path(folder)
    if any(folder.is_relative_to(prod.resolve()) for prod in (work / "runs", Path("work/runs"))):
        raise ValueError("原生 LOLO 运行目录不得位于正式 work/runs")
    for name in (".training.lock", "manifest.json", "config.json", "best.pt", "best.pending.pt", "resume.pt",
                 "excluded_train.json", "dev.json", "a1.json"):
        if (folder / name).is_symlink():
            raise ValueError(f"LOLO 运行产物不得为符号链接：{folder / name}")
    return folder


def run(args, device):
    work = args.work.resolve()
    out_root = (args.out_root or work / "48h/lolo").resolve()
    holdout, model = args.holdout_lang, args.model
    folder = run_folder(work, out_root, holdout, model)
    source_sha, groups = routing.official_train_dev(work)
    training, panels, audit = routing.native_partition(work, source_sha, groups, holdout)
    cfg, origin = source_config(work, model, args.source_run_dir, audit["training_groups_sha256"], source_sha)
    train.training_batch(cfg["batch"], cfg["accum"], args.micro_batch)
    train.inference_batch(args.eval_batch)
    stress, a1_sha = routing.a1_records(work, holdout, panels["excluded_train"], source_sha)
    train_rows, monitor_rows, targets = load_native_rows(work, source_sha, groups, training, panels, stress, holdout)
    combined = target_rows(targets, holdout)
    manifest = dict(audit, model=model, config=cfg, source_config=origin, a1_source_sha256=a1_sha,
                    monitor_docs=len(monitor_rows), a1_docs=len(stress),
                    expected_updates=cfg["epochs"] * math.ceil(len(train_rows) / EFFECTIVE_BATCH),
                    cli=dict(work=str(work), out_root=str(out_root), holdout_lang=holdout, model=model,
                             micro_batch=args.micro_batch, eval_batch=args.eval_batch,
                             source_run_dir=str(args.source_run_dir.resolve()) if args.source_run_dir else None))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path, config_path = folder / "manifest.json", folder / "config.json"
        if manifest_path.exists():
            saved = routing.decode_artifact(routing.read_artifact(manifest_path), source_sha)
            if not isinstance(saved, dict) or {k: v for k, v in saved.items() if k != "completion"} != manifest:
                raise ValueError(f"{manifest_path} 与当前数据、配方或执行参数不一致")
            if "completion" in saved and not (folder / "resume.pt").is_file():
                raise ValueError(f"{folder} 缺少最终更新断点 resume.pt")
        elif any((folder / name).exists() for name in ("resume.pt", "best.pt", "best.pending.pt", "config.json")):
            raise ValueError(f"{folder} 已有缺少运行清单的训练产物")
        else:
            data.write(manifest_path, manifest)
        if config_path.exists():
            if routing.decode_artifact(routing.read_artifact(config_path), source_sha) != cfg:
                raise ValueError(f"{config_path} 与已核验的 LOLO 配方不一致")
        else:
            data.write(config_path, cfg)

        updates, weights_sha = fit_final_weights(folder, cfg, train_rows, monitor_rows, device, args.micro_batch)
        probabilities = train.predict_rows(folder, combined, device, eval_batch=args.eval_batch)
        records = [dict(id=row["id"], p=vector) for row, vector in zip(combined, probabilities.tolist(), strict=True)]
        split = split_predictions(records, targets, holdout)
        predictions = {name: routing.json_bytes(subset) for name, subset in split.items()}
        hashes = {name: routing.sha256(blob) for name, blob in predictions.items()}
        # 队列用 dev.json 判断运行是否可评估，先提交其余产物与指纹。
        for name in ("excluded_train", "a1"):
            data.atomic(folder / f"{name}.json", lambda tmp: tmp.write_bytes(predictions[name]))
        manifest["completion"] = dict(updates=updates, weights_sha256=weights_sha, predictions_sha256=hashes)
        data.write(manifest_path, manifest)
        data.atomic(folder / "dev.json", lambda tmp: tmp.write_bytes(predictions["dev"]))
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-lang", required=True, choices=routing.LANGUAGES)
    parser.add_argument("--model", required=True, choices=routing.NATIVE_MODELS)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out-root", type=Path, help="运行目录，默认 <work>/48h/lolo")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--eval-batch", type=int, default=1)
    parser.add_argument("--source-run-dir", type=Path, help="已有运行目录或其 config.json")
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    try:
        print(run(args, device))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

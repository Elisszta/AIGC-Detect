"""用独立单篇推理评测俄语、西语设计面板。"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from track1 import lexical
from track1.data import digest, f1_metrics, read, write
from track1.ensemble import mix, validate_mix
from track1.evaluation import bootstrap, difference
from track1.runs import run_path, weight_file
from track1.train import predict_rows

FAMILIES = {"qwen3": "Q", "bge-m3": "B", "mdeberta": "M", "lexical": "L"}
EQUAL_BLENDS = ("QB", "QL", "QBM", "QBML")
BOOTSTRAP_SEED = 41


def load_panel(paths):
    rows, seen = [], set()
    for path in paths:
        records = read(path)
        if not isinstance(records, list):
            raise ValueError(f"{path} 的面板须为 JSON 数组")
        for i, row in enumerate(records):
            if (not isinstance(row, dict) or type(row.get("id")) not in (str, int)
                    or row["id"] == "" or row.get("lang") not in ("ru", "es")
                    or type(row.get("label")) is not int or row["label"] not in (0, 1, 2)
                    or any(not isinstance(row.get(k), str) or not row[k].strip()
                           for k in ("text", "source_cluster_id"))
                    or ("parent_group_id" in row and (
                        not isinstance(row["parent_group_id"], str) or not row["parent_group_id"].strip()))):
                raise ValueError(f"{path} 第 {i + 1} 条面板记录无效")
            key = row["lang"], row["id"]
            if key in seen:
                raise ValueError(f"面板重复记录：{key}")
            seen.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("面板为空")
    return rows


def predict_run(folder, cfg, inputs, device):
    if cfg["family"] == "lexical":
        # 词法及 lexical-context 只加载一次权重，每次传入一篇。
        model = lexical.load_weights(weight_file(folder, cfg))
        with threadpool_limits(limits=4):
            return np.vstack([lexical.predict_batch(model, [row["text"]]) for row in inputs])
    # encode 独立编码每篇，single=True 在模型前向时固定为单篇。
    return predict_rows(folder, inputs, device, single=True)


def source_sets(rows):
    return ({row["parent_group_id"] for row in rows if "parent_group_id" in row},
            {row["source_cluster_id"] for row in rows})


def training_overlap(rows, sources, exhaustive, evidence):
    parents, clusters = source_sets(rows)
    train_parents, train_clusters = source_sets(sources)
    shared_parents, shared_clusters = parents & train_parents, clusters & train_clusters
    if shared_parents or shared_clusters:
        scope = "directional_stress_test"
    else:
        scope = "panel_excluded" if exhaustive else "unknown"
    parents_known = exhaustive and (not shared_clusters or all("parent_group_id" in row for row in rows))
    return dict(evaluation_scope=scope, evidence=evidence,
                training_sources_exhaustive=exhaustive,
                source_parents_in_training=True if shared_parents else False if parents_known else None,
                overlapping_parent_groups=len(shared_parents), overlapping_source_clusters=len(shared_clusters))


def training_evidence(work, rows, runs, train_sources):
    summary_path = work / "aug/manifest_summary.json"
    source_path = summary_path.parent / "ru_es_design_sources.json"
    design = None
    if summary_path.is_file() and source_path.is_file():
        summary = read(summary_path)
        if summary["partition"] == "train" and any(
            cfg.get("split") == summary["split_sha256"] and folder not in train_sources
            for folder, cfg in runs.values()
        ):
            entry = summary["manifests"]["design"]
            source_sha = digest(source_path)
            if source_path.name != entry["file"] or source_sha != entry["sha256"]:
                raise ValueError(f"{source_path} 的源文清单指纹不一致")
            sources = read(source_path)
            design = (summary["split_sha256"], sources,
                      dict(kind="design_train_manifest", path=str(source_path), sha256=source_sha))
            by_id = {(row["id"], row["label"], row["source_cluster_id"]): row["parent_group_id"] for row in sources}
            matched_rows = []
            for row in rows:
                key = row["id"], row["label"], row["source_cluster_id"]
                if "parent_group_id" not in row and key in by_id:
                    row = dict(row, parent_group_id=by_id[key])
                matched_rows.append(row)
            rows = matched_rows

    result = {}
    for alias, (folder, cfg) in runs.items():
        sources, exhaustive, evidence = [], False, None
        if folder in train_sources:
            path = train_sources[folder]
            sources = read(path)
            if not isinstance(sources, list) or not all(
                isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip()
                                              for k in ("parent_group_id", "source_cluster_id"))
                for row in sources
            ):
                raise ValueError(f"{path} 须列出全部训练来源的 parent_group_id 和 source_cluster_id")
            exhaustive = True
            evidence = dict(kind="supplied_training_sources", path=str(path), sha256=digest(path))
        elif design is not None and cfg.get("split") == design[0]:
            _, sources, evidence = design
        result[alias] = dict(run_dir=str(folder), candidate=cfg.get("candidate"), split_sha256=cfg.get("split"),
                             **training_overlap(rows, sources, exhaustive, evidence))
    return result


def wave4_spec(path, work, runs):
    report = read(path)
    spec = report.get("ensemble", report)
    aliases = {folder: alias for alias, (folder, _) in runs.items()}
    members = []
    for member in spec["members"]:
        folder = run_path(work, member["run"])
        if folder not in aliases:
            raise ValueError(f"Wave 4 成员 {folder} 未列入 --run-dirs")
        alias = aliases[folder]
        cfg = runs[alias][1]
        if "split_sha256" in spec and spec["split_sha256"] != cfg.get("split"):
            raise ValueError(f"Wave 4 成员 {folder} 的切分指纹不一致")
        for key, file in (("config_sha256", folder / "config.json"),
                          ("weights_sha256", weight_file(folder, cfg))):
            if key in member and digest(file) != member[key]:
                raise ValueError(f"Wave 4 成员 {file} 的指纹不一致")
        members.append(alias)
    if not members or len(set(members)) != len(members):
        raise ValueError("Wave 4 成员须非空且不重复")
    bias = spec.get("bias", [0., 0., 0.])
    validate_mix(spec["weights"], spec["temperatures"], len(members), bias)
    return dict(members=members, weights=spec["weights"], temperatures=spec["temperatures"], bias=bias,
                method=spec.get("method"), path=str(path), sha256=digest(path))


def blend_probabilities(probabilities, spec):
    parts = [probabilities[name] for name in spec["members"]]
    return np.vstack([mix([p[i:i + 1] for p in parts], spec["weights"], spec["temperatures"], spec.get("bias"))
                      for i in range(len(parts[0]))])


def population_metrics(rows, probabilities):
    grouped = [dict(label=row["label"], cluster=row["source_cluster_id"]) for row in rows]
    labels = np.array([row["label"] for row in rows])
    samples = {name: bootstrap(grouped, probs, seed=BOOTSTRAP_SEED) for name, probs in probabilities.items()}
    reports = {}
    for name, probs in probabilities.items():
        report = f1_metrics(labels, np.argmax(probs, axis=1))
        report["macro_f1_ci95"] = np.quantile(samples[name][1], [.025, .975]).tolist()
        report["paired_by_cluster"] = {}
        reports[name] = report
    for left, right in combinations(samples, 2):
        delta = difference(samples[left], samples[right])
        reports[left]["paired_by_cluster"][right] = delta
        reports[right]["paired_by_cluster"][left] = dict(delta=-delta["delta"],
                                                        ci95=[-bound for bound in reversed(delta["ci95"])])
    return reports


def evaluate_panel(work, panel_paths, run_dirs, wave4=None, train_sources=()):
    rows = load_panel(panel_paths)
    runs = {}
    for value in run_dirs:
        folder = run_path(work, value)
        cfg = read(folder / "config.json")
        alias = FAMILIES.get(cfg["family"])
        if alias is None or alias in runs:
            raise ValueError(f"{folder} 须属于 Q（qwen3）、B（bge-m3）、M（mdeberta）、L（lexical），每类选一个 run")
        runs[alias] = folder, cfg

    source_paths = {run_path(work, folder): Path(path) for folder, path in train_sources}
    if len(source_paths) != len(train_sources) or source_paths.keys() - {folder for folder, _ in runs.values()}:
        raise ValueError("--train-sources 须对应不同的已选 run")
    evidence = training_evidence(work, rows, runs, source_paths)

    blends = {}
    for name in EQUAL_BLENDS:
        if all(member in runs for member in name):
            blends[name] = dict(members=list(name), weights=[1 / len(name)] * len(name),
                                temperatures=[1.] * len(name))
    if wave4 is not None:
        blends["wave4"] = wave4_spec(wave4, work, runs)

    inputs = [dict(text=row["text"], lang=row["lang"]) for row in rows]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    probabilities = {}
    for alias, (folder, cfg) in runs.items():
        probs = np.asarray(predict_run(folder, cfg, inputs, device), dtype=float)
        if (probs.shape != (len(rows), 3) or not np.isfinite(probs).all() or (probs < 0).any()
                or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError(f"{folder} 的三类预测概率无效")
        probabilities[alias] = probs

    for name, spec in blends.items():
        probabilities[name] = blend_probabilities(probabilities, spec)
        scopes = {evidence[m]["evaluation_scope"] for m, w in zip(spec["members"], spec["weights"], strict=True)
                  if w > 0}
        spec["evaluation_scope"] = ("directional_stress_test" if "directional_stress_test" in scopes
                                    else "unknown" if "unknown" in scopes else "panel_excluded")

    pooled = population_metrics(rows, probabilities)
    languages = {}
    for lang in sorted({row["lang"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["lang"] == lang]
        languages[lang] = population_metrics([rows[i] for i in indices],
                                             {name: probs[indices] for name, probs in probabilities.items()})

    keys = ("id", "lang", "label", "source_cluster_id", "parent_group_id", "source_lang", "engine")
    return dict(
        metadata=dict(panel_json=[dict(path=str(path), sha256=digest(path)) for path in panel_paths],
                      inference="single_text", class_order=["HWT", "LGT", "HLT"],
                      confusion_axes=["true", "predicted"],
                      bootstrap=dict(group="source_cluster_id", seed=BOOTSTRAP_SEED,
                                     draws=1000, statistic="macro_f1", paired_delta="system_minus_reference"),
                      runs=evidence, blends=blends),
        rows=[{k: row[k] for k in keys if k in row} for row in rows],
        results={name: dict(probabilities=probs.tolist(), pooled=pooled[name],
                            by_language={lang: metrics[name] for lang, metrics in languages.items()})
                 for name, probs in probabilities.items()},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path, help="实验工作目录")
    parser.add_argument("--panel-json", required=True, nargs="+", type=Path, help="一个或多个有序面板 JSON 数组")
    parser.add_argument("--run-dirs", required=True, nargs="+", help="run 目录，相对于 --work 或当前目录")
    parser.add_argument("--output", required=True, type=Path, help="概率及诊断报告 JSON")
    parser.add_argument("--wave4", type=Path, help="可选的 Track 1 Wave 4 ensemble JSON 或其中的 ensemble 对象文件")
    parser.add_argument("--train-sources", action="append", nargs=2, default=[], metavar=("RUN_DIR", "JSON"),
                        help="可重复，每个文件列出该 run 全部训练来源的 parent_group_id 和 source_cluster_id")
    args = parser.parse_args(argv)
    report = evaluate_panel(args.work, args.panel_json, args.run_dirs, args.wave4, args.train_sources)
    write(args.output, report)


if __name__ == "__main__":
    main()

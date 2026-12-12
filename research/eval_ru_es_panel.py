"""用独立单篇推理评测俄语、西语设计面板。"""

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from track1 import lexical
from track1.data import digest, f1_metrics, read, write
from track1.ensemble import mix, validate_mix
from track1.runs import run_path, weight_file
from track1.train import predict_rows

FAMILIES = {"qwen3": "Q", "bge-m3": "B", "mdeberta": "M", "lexical": "L"}
EQUAL_BLENDS = ("QB", "QL", "QBM", "QBML")
BOOTSTRAP_SEED = 41
REPLAY_DRAWS = 20_000
CLASS_ORDER = [0, 1, 2]
CLASS_NAMES = ["HWT", "LGT", "HLT"]
ROW_FIELDS = ("engine", "target_lang", "source_id", "source_cluster_id")
KEY_FIELDS = ROW_FIELDS[:3]


def json_sha256(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def row_key(row):
    key = tuple(row.get(field) for field in KEY_FIELDS)
    engine, lang, source_id = key
    if (not all(isinstance(v, str) and v.strip() for v in (engine, lang))
            or type(source_id) not in (str, int) or source_id == ""):
        raise ValueError(f"无效面板键：{key}")
    return key


def panel_index(rows):
    indexed = {}
    for row in rows:
        key = row_key(row)
        if key in indexed:
            raise ValueError(f"面板重复记录：{key}")
        if (type(row.get("label")) is not int or row["label"] not in CLASS_ORDER
                or not isinstance(row.get("source_cluster_id"), str) or not row["source_cluster_id"].strip()):
            raise ValueError(f"面板标签或来源簇无效：{key}")
        indexed[key] = row
    if not indexed:
        raise ValueError("面板为空")
    return indexed


def panel_sha256(rows):
    return json_sha256([[*row_key(row), row["source_cluster_id"], row["label"]] for row in rows])


def load_panel(paths, require_text=True):
    rows = []
    for path in paths:
        records = read(path)
        if not isinstance(records, list):
            raise ValueError(f"{path} 的面板须为 JSON 数组")
        for i, row in enumerate(records):
            if (not isinstance(row, dict)
                    or (require_text and (not isinstance(row.get("text"), str) or not row["text"].strip()))
                    or ("parent_group_id" in row and (
                        not isinstance(row["parent_group_id"], str) or not row["parent_group_id"].strip()))):
                raise ValueError(f"{path} 第 {i + 1} 条面板记录无效")
            lang, source_id = row.get("target_lang", row.get("lang")), row.get("source_id", row.get("id"))
            if lang not in ("ru", "es") or row.get("lang", lang) != lang or row.get("id", source_id) != source_id:
                raise ValueError(f"{path} 第 {i + 1} 条面板语言或来源 ID 无效")
            rows.append(dict(row, engine=row.get("engine", "unspecified"), lang=lang, target_lang=lang,
                             id=source_id, source_id=source_id))
    panel_index(rows)
    return rows


def probability_array(probs, n):
    array = np.asarray(probs, dtype=float)
    if (array.shape != (n, 3) or not np.isfinite(array).all() or (array < 0).any()
            or (array > 1).any() or not np.allclose(array.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("三类预测概率无效")
    return array


def probability_metadata(rows, run_hash):
    return dict(class_order=CLASS_ORDER, run_hash=run_hash, ordered_panel_sha256=panel_sha256(rows))


def keyed_probabilities(rows, probs, run_hash):
    """指纹使用原面板顺序，记录可任意重排。"""
    probs = probability_array(probs, len(rows)).tolist()
    return dict(**probability_metadata(rows, run_hash), records=[
        dict({field: row[field] for field in ROW_FIELDS}, panel_position=i, p=p)
        for i, (row, p) in enumerate(zip(rows, probs, strict=True))
    ])


def order_manifest(rows, probs, run_hash):
    """清单须由已核实的原始顺序生成，并同时锁定概率内容和标签列顺序。"""
    return dict(**probability_metadata(rows, run_hash), ordered_keys=[list(row_key(row)) for row in rows],
                probabilities_sha256=json_sha256(probs))


def align_probabilities(rows, saved, manifest=None):
    expected = panel_index(rows)
    if isinstance(saved, list):
        if not isinstance(manifest, dict):
            raise ValueError("无键概率数组须提供已验证的顺序清单")
        if manifest.get("probabilities_sha256") != json_sha256(saved):
            raise ValueError("概率数组与顺序清单的指纹不一致")
        ordered_keys = manifest.get("ordered_keys")
        if not isinstance(ordered_keys, list) or any(
            not isinstance(key, list) or len(key) != len(KEY_FIELDS) for key in ordered_keys
        ) or len(ordered_keys) != len(saved):
            raise ValueError("顺序清单必须逐条列出三元键")
        records = [dict(zip(KEY_FIELDS, key, strict=True), panel_position=i, p=p)
                   for i, (key, p) in enumerate(zip(ordered_keys, saved, strict=True))]
        metadata = manifest
    elif isinstance(saved, dict) and isinstance(saved.get("records"), list) and manifest is None:
        records, metadata = saved["records"], saved
    else:
        raise ValueError("概率文件须包含键控记录，或提供裸数组及其顺序清单")

    classes = metadata.get("class_order")
    if classes != CLASS_ORDER or any(type(label) is not int for label in classes):
        raise ValueError("概率类别顺序须为 [0, 1, 2]")
    if not isinstance(metadata.get("run_hash"), str) or not metadata["run_hash"].strip():
        raise ValueError("概率文件缺少 run_hash")
    by_key, positions = {}, {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("无效概率记录")
        key = row_key(record)
        if key in by_key:
            raise ValueError(f"概率记录键重复：{key}")
        if key not in expected:
            raise ValueError(f"概率记录包含未知键：{key}")
        if manifest is None and record.get("source_cluster_id") != expected[key]["source_cluster_id"]:
            raise ValueError(f"概率记录的来源簇不一致：{key}")
        position = record.get("panel_position")
        if type(position) is not int or not 0 <= position < len(rows) or position in positions:
            raise ValueError(f"原始面板行号无效或重复：{key}")
        positions[position] = expected[key]
        by_key[key] = record.get("p")
    if expected.keys() - by_key.keys():
        raise ValueError(f"缺少 {len(expected) - len(by_key)} 条面板概率记录")
    if metadata.get("ordered_panel_sha256") != panel_sha256(positions[i] for i in range(len(rows))):
        raise ValueError("有序面板指纹不一致")
    return probability_array([by_key[key] for key in expected], len(rows))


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
        folder = resolve_run(work, member["run"])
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


def macro_from_confusion(confusion):
    correct = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(-1) + confusion.sum(-2)
    return np.divide(2 * correct, denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator > 0).mean(-1)


def confusion_bootstrap(rows, probabilities, draws, seed=BOOTSTRAP_SEED):
    if draws < 1:
        raise ValueError("bootstrap 次数须大于 0")
    clusters, cluster_index = np.unique([row["source_cluster_id"] for row in rows], return_inverse=True)
    labels = np.array([row["label"] for row in rows])
    tables = np.zeros((len(clusters), len(probabilities), 3, 3), dtype=np.int32)
    for column, probs in enumerate(probabilities.values()):
        np.add.at(tables, (cluster_index, column, labels, probs.argmax(axis=1)), 1)
    # 相同混淆计数的簇可以合并运算。抽样单位仍是原始来源簇，所有系统共用同一组抽样索引。
    signatures, signature_index = np.unique(tables.reshape(len(clusters), -1), axis=0, return_inverse=True)
    samples = np.empty((draws, len(probabilities), 3, 3), dtype=np.int32)
    rng = np.random.default_rng(seed)
    for start in range(0, draws, 250):
        size = min(draws - start, 250)
        indices = rng.integers(len(clusters), size=(size, len(clusters)))
        counts = np.stack([np.bincount(draw, minlength=len(signatures)) for draw in signature_index[indices]])
        samples[start:start + size] = (counts @ signatures).reshape(samples[start:start + size].shape)
    return samples


def ci95(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def population_metrics(rows, probabilities, draws=1000):
    labels = np.array([row["label"] for row in rows])
    sampled_scores = macro_from_confusion(confusion_bootstrap(rows, probabilities, draws))
    samples = dict(zip(probabilities, sampled_scores.T, strict=True))
    reports = {}
    for name, probs in probabilities.items():
        report = f1_metrics(labels, np.argmax(probs, axis=1))
        report["macro_f1_ci95"] = ci95(samples[name])
        report["paired_by_cluster"] = {}
        reports[name] = report
    for left, right in combinations(samples, 2):
        delta = dict(delta=reports[left]["macro_f1"] - reports[right]["macro_f1"],
                     ci95=ci95(samples[left] - samples[right]))
        reports[left]["paired_by_cluster"][right] = delta
        reports[right]["paired_by_cluster"][left] = dict(delta=-delta["delta"],
                                                        ci95=[-bound for bound in reversed(delta["ci95"])])
    return reports


def panel_metrics(rows, probabilities, draws):
    populations = {"pooled": population_metrics(rows, probabilities, draws)}
    for lang in sorted({row["target_lang"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["target_lang"] == lang]
        populations[lang] = population_metrics([rows[i] for i in indices],
                                              {name: probs[indices] for name, probs in probabilities.items()}, draws)
    return populations


def fixed_blends(entries):
    specs = {}
    for name, *pairs in entries:
        if not name or name in specs:
            raise ValueError(f"融合别名无效或重复：{name}")
        members, weights = [], []
        for pair in pairs:
            member, sep, weight = pair.partition("=")
            if not member or not sep or member in members:
                raise ValueError(f"{name} 的成员须为互不重复的 ALIAS=WEIGHT")
            members.append(member)
            weights.append(float(weight))
        weights = np.array(weights, dtype=float)
        if not len(weights) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError(f"{name} 的权重须有限、非负且总和为正")
        specs[name] = dict(members=members, weights=(weights / weights.sum()).tolist())
    return specs


def apply_fixed_blends(probabilities, specs):
    originals = dict(probabilities)
    for name, spec in specs.items():
        if name in originals or any(member not in originals for member in spec["members"]):
            raise ValueError(f"{name} 的融合别名冲突或引用了未提供的成员")
        probabilities[name] = sum(originals[member] * weight
                                  for member, weight in zip(spec["members"], spec["weights"], strict=True))
    return probabilities


def resolve_run(work, value):
    path = Path(value)
    for base in (work, Path.cwd()):
        if (base / path / "config.json").is_file():
            return (base / path).resolve()
    return run_path(work, value)


def evaluate_panel(work, panel_paths, run_dirs, wave4=None, train_sources=(), fixed=()):
    rows = load_panel(panel_paths)
    runs = {}
    for value in run_dirs:
        alias, sep, run_dir = value.partition("=")
        folder = resolve_run(work, run_dir if sep else value)
        cfg = read(folder / "config.json")
        if not sep:
            alias = FAMILIES.get(cfg["family"], folder.name)
        if not alias or alias in runs:
            raise ValueError(f"{folder} 的别名为空或重复，请使用 ALIAS=RUN_DIR")
        runs[alias] = folder, cfg

    source_paths = {resolve_run(work, folder): Path(path) for folder, path in train_sources}
    if len(source_paths) != len(train_sources) or source_paths.keys() - {folder for folder, _ in runs.values()}:
        raise ValueError("--train-sources 须对应不同的已选 run")
    evidence = training_evidence(work, rows, runs, source_paths)

    blends = {}
    for name in EQUAL_BLENDS:
        if name not in runs and all(member in runs for member in name):
            blends[name] = dict(members=list(name), weights=[1 / len(name)] * len(name),
                                temperatures=[1.] * len(name))
    if wave4 is not None:
        if "wave4" in runs:
            raise ValueError("wave4 别名已被 run 使用")
        blends["wave4"] = wave4_spec(wave4, work, runs)

    inputs = [dict(text=row["text"], lang=row["lang"]) for row in rows]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    probabilities = {}
    run_hashes = {}
    for alias, (folder, cfg) in runs.items():
        probabilities[alias] = probability_array(predict_run(folder, cfg, inputs, device), len(rows))
        run_hashes[alias] = digest(folder / "config.json")

    custom = fixed_blends(fixed)
    if custom.keys() & blends.keys():
        raise ValueError("固定融合别名与默认融合重复")
    apply_fixed_blends(probabilities, custom)
    for name, spec in blends.items():
        probabilities[name] = blend_probabilities(probabilities, spec)
    blends.update(custom)
    for name, spec in blends.items():
        run_hashes[name] = json_sha256([spec, [run_hashes[member] for member in spec["members"]]])
        scopes = {evidence[m]["evaluation_scope"] for m, w in zip(spec["members"], spec["weights"], strict=True)
                  if w > 0}
        spec["evaluation_scope"] = ("directional_stress_test" if "directional_stress_test" in scopes
                                    else "unknown" if "unknown" in scopes else "panel_excluded")

    populations = panel_metrics(rows, probabilities, 1000)
    pooled = populations.pop("pooled")

    keys = (*ROW_FIELDS, "id", "lang", "label", "parent_group_id", "source_lang")
    return dict(
        metadata=dict(panel_json=[dict(path=str(path), sha256=digest(path)) for path in panel_paths],
                      inference="single_text", class_order=CLASS_ORDER, class_names=CLASS_NAMES,
                      ordered_panel_sha256=panel_sha256(rows),
                      confusion_axes=["true", "predicted"],
                      bootstrap=dict(group="source_cluster_id", seed=BOOTSTRAP_SEED,
                                     draws=1000, statistic="macro_f1", paired_delta="system_minus_reference"),
                      runs=evidence, blends=blends),
        rows=[{k: row[k] for k in keys if k in row} for row in rows],
        results={name: dict(probabilities=probs.tolist(), pooled=pooled[name],
                            keyed_probabilities=keyed_probabilities(rows, probs, run_hashes[name]),
                            by_language={lang: metrics[name] for lang, metrics in populations.items()})
                 for name, probs in probabilities.items()},
    )


def replay_panel(panel_paths, members, manifests, entries, draws):
    rows = load_panel(panel_paths, require_text=False)
    manifest_paths = dict(manifests)
    if len(manifest_paths) != len(manifests) or manifest_paths.keys() - {name for name, _ in members}:
        raise ValueError("顺序清单须对应不同的重放成员")
    probabilities, sources = {}, {}
    for name, path in members:
        if not name or name in probabilities:
            raise ValueError(f"重放成员别名为空或重复：{name}")
        saved = read(Path(path))
        if isinstance(saved, dict) and "results" in saved:
            result = saved["results"].get(name, {})
            saved = result.get("keyed_probabilities", result.get("probabilities"))
        manifest_path = Path(manifest_paths[name]) if name in manifest_paths else None
        manifest = read(manifest_path) if manifest_path is not None else None
        probabilities[name] = align_probabilities(rows, saved, manifest)
        sources[name] = dict(file=file_evidence(Path(path)), run_hash=(manifest or saved)["run_hash"])
        if manifest_path is not None:
            sources[name]["order_manifest"] = file_evidence(manifest_path)
    blends = fixed_blends(entries)
    return dict(metadata=dict(class_order=CLASS_ORDER, ordered_panel_sha256=panel_sha256(rows),
                              bootstrap=dict(draws=draws, seed=BOOTSTRAP_SEED, group="source_cluster_id"),
                              sources=sources, blends=blends),
                populations=panel_metrics(rows, apply_fixed_blends(probabilities, blends), draws))


WAVE5_BLENDS = (
    ("Q4+B 50:50", "Q4=50", "B=50"),
    ("Q3+B 50:50", "Q3=50", "B=50"),
    ("Q35+B 50:50", "Q35=50", "B=50"),
    ("Q4+Q35 50:50", "Q4=50", "Q35=50"),
    ("Q4+Q3+B 50:25:25", "Q4=50", "Q3=25", "B=25"),
    ("Q4+Q35+B 50:25:25", "Q4=50", "Q35=25", "B=25"),
    ("Q4+Q35+B 40:30:30", "Q4=40", "Q35=30", "B=30"),
    ("Q4+Q35+B 33:33:33", "Q4=33", "Q35=33", "B=33"),
    ("Q4+Q35+Q3+B 40:20:20:20", "Q4=40", "Q35=20", "Q3=20", "B=20"),
    ("Q4+Q35+Q3+B 25:25:25:25", "Q4=25", "Q35=25", "Q3=25", "B=25"),
    ("Q35+Q3+B 33:33:33", "Q35=33", "Q3=33", "B=33"),
)
GLOBAL_BLEND = "Q4+Q35+B 50:25:25"
ROUTE_BLEND = "Q35+B 50:50"
DEV_SPLIT = "7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934"
DEV_LANGS = {"ar", "de", "en", "fr", "pt", "zh"}
DEV_OTHER_LANG_COUNTS = {"ru": 3, "unknown": 6}


def file_evidence(path):
    return dict(path=str(path), sha256=digest(path))


def population_check(rows, probs, reference, description):
    metrics = f1_metrics(np.array([row["label"] for row in rows]), probs.argmax(axis=1))
    for key in ("n", "confusion", "macro_f1", "hlt_recall"):
        if metrics[key] != reference[key]:
            raise ValueError(f"{description} 无法原样复现 {key}：{metrics[key]} != {reference[key]}")
    return {key: metrics[key] for key in ("n", "confusion", "macro_f1", "hlt_recall")}


def design_inputs(work):
    generated = work / "aug/generated"
    es_file, ru_file = (generated / f"design_{lang}_gpt62sol.json" for lang in ("es", "ru"))
    es_ru = load_panel([es_file, ru_file])
    ru_es = load_panel([ru_file, es_file])
    row_fields = (*ROW_FIELDS, "label", "parent_group_id", "source_lang")
    rows = [{key: row[key] for key in row_fields} for row in es_ru]
    langs = np.array([row["target_lang"] for row in rows])
    if (len(rows) != 720 or len({row["source_cluster_id"] for row in rows}) != 120
            or langs.tolist() != ["es"] * 360 + ["ru"] * 360):
        raise ValueError("设计面板须含西语、俄语各 360 篇及 120 个配对来源簇")

    report_path = generated / "design_ru_es_eval.json"
    legacy = read(report_path)
    legacy_files = [file_evidence(p) for p in (ru_file, es_file)]
    archived_files = legacy["metadata"]["panel_json"]
    if ([(Path(info["path"]).name, info["sha256"]) for info in legacy_files]
            != [(Path(info["path"]).name, info["sha256"]) for info in archived_files]
            or legacy["metadata"]["class_order"] != CLASS_NAMES or len(legacy["rows"]) != len(ru_es)
            or any(any(row.get(k) != v for k, v in old.items())
                   for row, old in zip(ru_es, legacy["rows"], strict=True))):
        raise ValueError("旧报告的 ru→es 行序、面板文件或类别与现有面板不一致")

    qwen_runs = {"Q4": "qwen4-35b-fp8-B-41-ea955c2f495d", "Q35": "qwen3.5-4b-B-41-fd522b5da8dd"}
    legacy_aliases = {"Q3": "Q", "B": "B", "M": "M", "L": "L"}
    dev_metrics_paths, verified, saved = {}, {}, {}
    provenance = dict(panel_files=[file_evidence(es_file), file_evidence(ru_file)],
                      historical_combined_file="ru_es_design_gpt62sol.json",
                      historical_order_verification="es and ru source files, legacy row keys, and saved confusion matrices",
                      legacy_report=file_evidence(report_path), legacy_ordered_panel_sha256=panel_sha256(ru_es),
                      directional_stress_test=True, members={})

    for alias in (*qwen_runs, *legacy_aliases, "Q3+B 50:50"):
        if alias in qwen_runs:
            run = work / "runs" / qwen_runs[alias]
            dev_metrics_paths[alias] = run / "metrics.json"
            config = run / "config.json"
            if read(config)["split"] != DEV_SPLIT:
                raise ValueError(f"{alias} 的 dev split 与审核记录不一致")
            path = run / "design_ru_es_probs.json"
            metrics_path = run / "design_ru_es_eval.json"
            raw, reference = read(path), read(metrics_path)
            if raw != reference["probs"]:
                raise ValueError(f"{alias} 的数组与原评估报告内保存的概率值不同")
            order, run_hash = es_ru, run.name.rsplit("-", 1)[-1]
            provenance["members"][alias] = dict(run=run.name, config=file_evidence(config),
                                                probability_file=file_evidence(path), report=file_evidence(metrics_path))
        else:
            blend = alias == "Q3+B 50:50"
            old = "QB" if blend else legacy_aliases[alias]
            archived = legacy["results"][old]
            raw, order = archived["probabilities"], ru_es
            reference = dict(pooled=archived["pooled"], **archived["by_language"])
            if blend:
                run_hash = json_sha256([saved[m]["run_hash"] for m in ("Q3", "B")])
            else:
                info = legacy["metadata"]["runs"][old]
                if info["split_sha256"] != DEV_SPLIT:
                    raise ValueError(f"{alias} 的旧报告 split 与审核记录不一致")
                run_name = Path(info["run_dir"]).name
                run_hash = run_name.rsplit("-", 1)[-1]
                provenance["members"][alias] = dict(run=run_name, legacy_result=old)

        manifest = order_manifest(order, raw, run_hash)
        probs = align_probabilities(rows, raw, manifest)
        verified[alias] = {"pooled": population_check(rows, probs, reference["pooled"], alias)}
        for lang in ("es", "ru"):
            verified[alias][lang] = population_check([row for row in rows if row["target_lang"] == lang],
                                                    probs[langs == lang], reference[lang], f"{alias}/{lang}")
        if alias in qwen_runs:
            reversed_probs = align_probabilities(rows, raw, order_manifest(ru_es, raw, run_hash))
            for lang in ("es", "ru"):
                reversed_confusion = f1_metrics(np.array([r["label"] for r in rows if r["target_lang"] == lang]),
                                                reversed_probs[langs == lang].argmax(1))["confusion"]
                if reversed_confusion == reference[lang]["confusion"]:
                    raise ValueError(f"{alias}/{lang} 的混淆矩阵无法区分两种块顺序")
        if alias != "Q3+B 50:50":
            # 保留各 run 的原始有序面板指纹，重放时再对齐到统一面板。
            saved[alias] = keyed_probabilities(order, raw, run_hash)
            provenance["members"][alias]["original_order_manifest"] = manifest
    return dict(rows=rows, probabilities=saved), provenance, verified, dev_metrics_paths


def native_inputs(audit_dir, provenance, metrics_paths):
    meta_file = audit_dir / "mac-xlmb-dev-meta.json"
    audit_file = audit_dir / "mac-xlmb-blend-results.json"
    quarantine_file = audit_dir / "codex-lexical-v1/clean_scores.json"
    audit, meta, quarantine = read(audit_file), read(meta_file), read(quarantine_file)
    evidence = file_evidence(meta_file)
    if (audit["dev_meta_sha256"] != evidence["sha256"] or audit["split_config_sha256"] != DEV_SPLIT
            or meta["quarantine"] != quarantine["quarantine_clusters"]):
        raise ValueError("dev 元数据、隔离清单或审计指纹不一致")
    rows = []
    for row in meta["rows"]:
        if row["id"] != f'{row["group"]}/{row["label"]}':
            raise ValueError(f'dev 标签与 ID 不一致：{row["id"]}')
        rows.append(dict(engine="native", target_lang=row["lang"], source_id=row["id"], label=row["label"],
                         source_cluster_id=meta["merged"][row["cluster"]],
                         clean=row["cluster"] not in meta["quarantine"]))
    panel_index(rows)
    clean = [row for row in rows if row["clean"]]
    languages, counts = np.unique([row["target_lang"] for row in rows], return_counts=True)
    other_counts = {lang: count for lang, count in zip(languages, counts, strict=True) if lang not in DEV_LANGS}
    if (not DEV_LANGS.issubset(languages) or other_counts != DEV_OTHER_LANG_COUNTS
            or len(rows) != 5757 or len(clean) != 5700
            or len({row["source_cluster_id"] for row in rows}) != 1883
            or len({row["source_cluster_id"] for row in clean}) != 1867):
        raise ValueError("dev 评估行数或已审计的来源簇数不一致")
    remote = {"Q3": ("qwen3B", "qwen3B"), "B": ("bgem3B", "bgem3B"),
              "M": ("mdebertaB", "mdebertaB"), "L": ("lexctx", "lexical_context")}
    metrics_paths.update({alias: audit_dir / f"{stem}_metrics.json" for alias, (_, stem) in remote.items()})
    saved = {"full": {}, "format_normalized": {}}
    verified = {}
    files = dict(audit=file_evidence(audit_file), dev_metadata=evidence, quarantine=file_evidence(quarantine_file),
                 split_config_sha256=DEV_SPLIT, ordered_panel_sha256=panel_sha256(rows), members={})
    for alias in provenance["members"]:
        path = metrics_paths[alias]
        report = read(path)
        files["members"][alias] = dict(metrics=file_evidence(path), config_sha256=report["config_sha256"],
                                        weights_sha256=report["weights_sha256"])
        expected = (("full", "dev_sha256", "dev", report),
                    ("format_normalized", "format_sha256", "fmt", report["slices"]["format_normalized"]))
        for kind, fingerprint, suffix, reference in expected:
            if alias in remote:
                file = audit_dir / "wave4_probs" / f"{remote[alias][0]}_{suffix}.json"
            else:
                file = path.parent / ("dev_predictions.json" if kind == "full" else "dev_format_predictions.json")
                if files["members"][alias]["config_sha256"] != provenance["members"][alias]["config"]["sha256"]:
                    raise ValueError(f"{alias} 的 config 指纹与报告不同")
            info = file_evidence(file)
            if info["sha256"] != report[fingerprint]:
                raise ValueError(f"{alias}/{kind} 的概率文件指纹与报告不同")
            saved[kind][alias] = read(file)
            files["members"][alias][kind] = info
            verified.setdefault(alias, {})[kind] = {
                k: reference[k] for k in ("n", "confusion", "macro_f1", "hlt_recall", "label_flips") if k in reference
            }
    return dict(rows=rows, probabilities=saved), files, verified


def align_native(rows, records):
    expected = {row["source_id"] for row in rows}
    by_id = {row["id"]: row["p"] for row in records}
    if len(by_id) != len(records) or by_id.keys() != expected:
        raise ValueError("dev 概率包含重复、缺少或未知 ID")
    return probability_array([by_id[row["source_id"]] for row in rows], len(rows))


def route_scenarios(native_rows, native, design_rows, design, draws):
    full = f1_metrics(np.array([row["label"] for row in native_rows]), native[GLOBAL_BLEND].argmax(1))
    native_cm = np.array(full["confusion"])
    native_mass = native_cm / native_cm.sum()
    native_draws = confusion_bootstrap(native_rows, {GLOBAL_BLEND: native[GLOBAL_BLEND]}, draws)
    design_draws = confusion_bootstrap(design_rows, {name: design[name] for name in (GLOBAL_BLEND, ROUTE_BLEND)},
                                      draws, seed=BOOTSTRAP_SEED + 1)
    native_draws = native_draws / native_draws.sum(axis=(-1, -2), keepdims=True)
    design_draws = design_draws / design_draws.sum(axis=(-1, -2), keepdims=True)
    labels = np.array([row["label"] for row in design_rows])
    matrices = np.array([f1_metrics(labels, design[name].argmax(1))["confusion"]
                         for name in (GLOBAL_BLEND, ROUTE_BLEND)])
    matrices = matrices / matrices.sum(axis=(-1, -2), keepdims=True)
    results = {}
    for share in (0., .10, .25):
        mixed = native_mass * (1 - share) + matrices * share
        baseline, routed = macro_from_confusion(mixed).tolist()
        sampled = macro_from_confusion(native_draws * (1 - share) + design_draws * share)
        results[f"{share:.0%}"] = dict(global_macro_f1=baseline, routed_macro_f1=routed, delta=routed - baseline,
                                      paired_ci95=ci95(sampled[:, 1] - sampled[:, 0]),
                                      global_confusion_mass=mixed[0].tolist(), routed_confusion_mass=mixed[1].tolist())
    return results


def wave5_scores(inputs, references, draws=REPLAY_DRAWS):
    design_rows, native_rows = inputs["design"]["rows"], inputs["native"]["rows"]
    blends = fixed_blends(WAVE5_BLENDS)
    design = apply_fixed_blends({k: align_probabilities(design_rows, v)
                                 for k, v in inputs["design"]["probabilities"].items()}, blends)
    panel = panel_metrics(design_rows, design, draws)
    for name, by_population in references["design"].items():
        for lang, reference in by_population.items():
            if any(panel[lang][name][key] != value for key, value in reference.items()):
                raise ValueError(f"{name}/{lang} 无法复现已验证的混淆矩阵")
    if round(panel["pooled"]["Q4+B 50:50"]["macro_f1"], 8) != 0.86329044:
        raise ValueError("Q4+B 未复现 0.86329044")

    native = {kind: apply_fixed_blends({k: align_native(native_rows, v) for k, v in models.items()}, blends)
              for kind, models in inputs["native"]["probabilities"].items()}
    clean = np.array([row["clean"] for row in native_rows])
    native["clean"] = {k: p[clean] for k, p in native["full"].items()}
    dev = {}
    for kind, probs in native.items():
        rows = [row for row in native_rows if row["clean"]] if kind == "clean" else native_rows
        langs, counts = np.unique([row["target_lang"] for row in rows], return_counts=True)
        dev[kind] = dict(n=len(rows), clusters=len({row["source_cluster_id"] for row in rows}),
                         language_counts=dict(zip(langs.tolist(), counts.tolist(), strict=True)),
                         results=population_metrics(rows, probs, draws))
    for name, report in dev["format_normalized"]["results"].items():
        flips = int(np.count_nonzero(native["full"][name].argmax(1) != native["format_normalized"][name].argmax(1)))
        report.update(label_flips=flips, label_flip_rate=flips / len(native_rows))
    for name, by_population in references["native"].items():
        for kind, reference in by_population.items():
            if any(dev[kind]["results"][name][k] != v for k, v in reference.items()):
                raise ValueError(f"{name}/{kind} 无法复现 dev 保存报告")
    return dict(native_dev=dev, design_ru_es=panel,
                q35_b_vs_q3_b={lang: reports[ROUTE_BLEND]["paired_by_cluster"]["Q3+B 50:50"]
                               for lang, reports in panel.items()},
                exposure=route_scenarios(native_rows, native["full"], design_rows, design, draws))


def print_wave5(results):
    native, panel = results["native_dev"], results["design_ru_es"]
    print("Macro-F1 | Native Dev: full 5757 / clean 5700 / normalized 5757 | Design: es 360 / ru 360 / pooled 720")
    print(f'{"System":<27} {"Full":>9} {"Clean":>9} {"Norm":>9} {"Flips":>5} {"ES":>9} {"RU":>9} {"Pooled":>9}')
    for name in panel["pooled"]:
        full, clean, normalized = (native[k]["results"][name] for k in ("full", "clean", "format_normalized"))
        es, ru, pooled = (panel[k][name]["macro_f1"] for k in ("es", "ru", "pooled"))
        print(f'{name:<27} {full["macro_f1"]:9.6f} {clean["macro_f1"]:9.6f} {normalized["macro_f1"]:9.6f}'
              f' {normalized["label_flips"]:5d} {es:9.6f} {ru:9.6f} {pooled:9.6f}')
    print("\nQ35+B minus Q3+B, paired 95% CI")
    for lang in ("es", "ru", "pooled"):
        comparison = results["q35_b_vs_q3_b"][lang]
        low, high = comparison["ci95"]
        print(f'{lang:<6} {comparison["delta"]:+.6f} [{low:+.6f}, {high:+.6f}]')
    print("\nru/es exposure | global Q4+Q35+B 50:25:25 | route Q35+B 50:50 | paired 95% CI")
    for share, row in results["exposure"].items():
        low, high = row["paired_ci95"]
        print(f'{share:>3} {row["global_macro_f1"]:.6f} → {row["routed_macro_f1"]:.6f}'
              f'  {row["delta"]:+.6f} [{low:+.6f}, {high:+.6f}]')


def wave5_cli(argv):
    parser = argparse.ArgumentParser(prog="eval_ru_es_panel wave5", description="重放 Wave 5 开发集及 ru/es 设计面板")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--audit-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--from-archive", type=Path, help="直接从归档重算并核对，支持离线验证")
    args = parser.parse_args(argv)
    if args.from_archive is not None:
        archive = read(args.from_archive)
        classes = archive.get("class_order")
        if classes != CLASS_ORDER or any(type(label) is not int for label in classes):
            raise ValueError("归档类别顺序须为 [0, 1, 2]")
        results = wave5_scores(archive["inputs"], archive["references"])
        if results != archive["results"]:
            raise ValueError("归档重放结果与保存值不一致")
    else:
        design, design_provenance, design_checks, paths = design_inputs(args.work)
        native, native_provenance, native_checks = native_inputs(args.audit_dir, design_provenance, paths)
        inputs, references = dict(design=design, native=native), dict(design=design_checks, native=native_checks)
        results = wave5_scores(inputs, references)
        archive = dict(schema_version=1, class_order=CLASS_ORDER, class_names=CLASS_NAMES,
                       confusion_axes=["true", "predicted"], blends=fixed_blends(WAVE5_BLENDS), bias=[0, 0, 0],
                       bootstrap=dict(draws=REPLAY_DRAWS, seed=BOOTSTRAP_SEED, group="source_cluster_id",
                                      interval="percentile", statistic="macro_f1", paired_delta="system_minus_reference"),
                       exposure_method=dict(native_population="full", es_share_within_ru_es=.5,
                                            base=GLOBAL_BLEND, route=ROUTE_BLEND, design_bootstrap_seed=BOOTSTRAP_SEED + 1,
                                            aggregation="unit-mass confusion matrices mixed before macro-F1"),
                       reproduction="uv run --no-sync python -m research.eval_ru_es_panel wave5 --from-archive "
                                    "work/wave5_replay_summary.json",
                       provenance=dict(design=design_provenance, native=native_provenance),
                       references=references, inputs=inputs, results=results)
    if args.output is not None or args.from_archive is None:
        output = args.output or args.work / "wave5_replay_summary.json"
        write(output, archive)
        print(f"Archive: {output}\n")
    print_wave5(results)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "wave5":
        wave5_cli(argv[1:])
        return
    if argv and argv[0] == "replay":
        parser = argparse.ArgumentParser(prog="eval_ru_es_panel replay", description="按 engine、target_lang、source_id 重放")
        parser.add_argument("--panel-json", required=True, nargs="+", type=Path)
        parser.add_argument("--member", required=True, action="append", nargs=2, metavar=("ALIAS", "JSON"))
        parser.add_argument("--order-manifest", action="append", nargs=2, default=[], metavar=("ALIAS", "JSON"),
                            help="裸数组清单字段：ordered_keys、ordered_panel_sha256、probabilities_sha256、class_order、run_hash")
        parser.add_argument("--blend", action="append", nargs="+", default=[], metavar="NAME ALIAS=WEIGHT")
        parser.add_argument("--draws", type=int, default=REPLAY_DRAWS)
        parser.add_argument("--output", required=True, type=Path)
        args = parser.parse_args(argv[1:])
        write(args.output, replay_panel(args.panel_json, args.member, args.order_manifest, args.blend, args.draws))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = "子命令：replay 重放键控概率，wave5 生成或验证 Wave 5 归档。"
    parser.add_argument("--work", required=True, type=Path, help="实验工作目录")
    parser.add_argument("--panel-json", required=True, nargs="+", type=Path, help="一个或多个有序面板 JSON 数组")
    parser.add_argument("--run-dirs", required=True, nargs="+", help="run 目录，支持 ALIAS=RUN_DIR")
    parser.add_argument("--blend", action="append", nargs="+", default=[], metavar="NAME ALIAS=WEIGHT")
    parser.add_argument("--output", required=True, type=Path, help="概率及诊断报告 JSON")
    parser.add_argument("--wave4", type=Path, help="可选的 Track 1 Wave 4 ensemble JSON 或其中的 ensemble 对象文件")
    parser.add_argument("--train-sources", action="append", nargs=2, default=[], metavar=("RUN_DIR", "JSON"),
                        help="可重复，每个文件列出该 run 全部训练来源的 parent_group_id 和 source_cluster_id")
    args = parser.parse_args(argv)
    report = evaluate_panel(args.work, args.panel_json, args.run_dirs, args.wave4, args.train_sources, args.blend)
    write(args.output, report)


if __name__ == "__main__":
    main()

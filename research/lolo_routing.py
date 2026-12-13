"""用官方原始三联组的切分元数据评测 pt/ar 留一语种路由。"""

import argparse
import hashlib
import json
import math
import re
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from track1.data import DIGEST as OFFICIAL_SOURCE_SHA256, digest

# 该官方 v1 清单已校验 train、dev、blind 的来源簇互斥。
OFFICIAL_SPLIT_SHA256 = "7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934"
# 固定清单的 groups 是平坦映射，条目值为 [partition, language, source_cluster]。
JSON_STRING = rb'"(?:[^"\\]|\\.)*"'
TRAIN_DEV_ENTRY = re.compile(
    rb'(' + JSON_STRING + rb')\s*:\s*(\[\s*"(?:train|dev)"\s*,\s*'
    + JSON_STRING + rb'\s*,\s*' + JSON_STRING + rb'\s*\])'
)
LANGUAGES = ("pt", "ar")
CLASSES = ("HWT", "LGT", "HLT")
NATIVE_MODELS = ("Q4", "Q35", "B")
NATIVE_PANELS = ("excluded_train", "dev")
SUSPICIOUS_LANGUAGES = {"ru", "es", "unknown"}
A1_BANDS = ("ultra_light", "light")
A1_FILE = Path("aug/generated/a1_light_hlt_gpt62sol.json")
ROUTING_WEIGHTS = {"G": {"Q4": .5, "Q35": .25, "B": .25}, "R": {"Q35": .5, "B": .5}}
RECIPES = {
    "global": {"Q35_lolo": .5, "B_lolo": .5},
    "route_q4_q35_b": {"Q4_lolo": .5, "Q35_lolo": .25, "B_lolo": .25},
    "route_q4_b": {"Q4_lolo": .5, "B_lolo": .5},
}
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 41
MAX_LANGUAGE_LOSS = Fraction(1, 200)
MAX_POOLED_LGT_LOSS = Fraction(3, 1000)


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def reject_blind_path(path):
    for candidate in (path, path.resolve()):
        if any(
            re.search(r"(?:^|[_.-])blind(?:$|[_.-])", part, re.IGNORECASE) for part in candidate.parts
        ):
            raise ValueError(f"LOLO 只能读取切分清单与开发集概率，收到 {path}")


def read_artifact(path):
    reject_blind_path(path)
    if any(candidate.name.lower() == "train.json" for candidate in (path, path.resolve())):
        raise ValueError(f"LOLO 只能读取切分清单与开发集概率，收到 {path}")
    return path.read_bytes()


def decode_artifact(blob, source_sha):
    if sha256(blob) in (source_sha, OFFICIAL_SPLIT_SHA256):
        raise ValueError("禁止将完整官方原始文件或切分索引作为 LOLO 产物解码")
    return json.loads(blob)


def official_train_dev(work):
    blob = read_artifact(work / "split.json")
    if sha256(blob) != OFFICIAL_SPLIT_SHA256:
        raise ValueError("官方 split.json 的 SHA-256 与已审计的 v1 切分清单不一致")
    # 哈希校验通过后，仅解码组索引中的 train/dev 条目。
    group_blob = blob.partition(b'"groups"')[2].partition(b"}")[0]
    groups = {json.loads(gid): json.loads(entry) for gid, entry in TRAIN_DEV_ENTRY.findall(group_blob)}
    source_sha = re.search(rb'"source_sha256"\s*:\s*"([a-f0-9]{64})"', blob)[1].decode("ascii")
    return source_sha, groups


def group_counts(groups):
    return {
        "groups": len(groups),
        "clusters": len({entry[2] for entry in groups.values()}),
        "class_counts": dict.fromkeys(CLASSES, len(groups)),
    }


def _lolo_artifacts(source_sha, groups, holdout_lang):
    """从已核验的 train/dev 元数据构造训练、评测索引。"""
    if holdout_lang not in LANGUAGES:
        raise ValueError("留出语种须为 pt 或 ar")
    train = {gid: entry for gid, entry in groups.items() if entry[0] == "train"}
    dev = {gid: entry for gid, entry in groups.items() if entry[0] == "dev"}
    dev_clusters = {entry[2] for entry in dev.values()}
    if dev_clusters.intersection(entry[2] for entry in train.values()):
        raise ValueError("官方 train 与 dev 的来源簇存在重叠")
    holdout_clusters = {entry[2] for entry in groups.values() if entry[1] == holdout_lang}
    removed = {gid: entry for gid, entry in train.items() if entry[2] in holdout_clusters}
    kept = {gid: entry for gid, entry in train.items() if gid not in removed}
    native_dev = {gid: entry for gid, entry in dev.items() if entry[1] == holdout_lang}
    if not kept or not removed or not native_dev:
        raise ValueError(f"{holdout_lang} 的 LOLO 需要非空训练、留出训练及原始开发组")
    train_clusters = {entry[2] for entry in kept.values()}
    selection = {**kept, **native_dev}
    split = json_bytes(dict(source_sha256=source_sha, holdout_lang=holdout_lang, groups=selection))
    manifest = dict(
        holdout_lang=holdout_lang,
        data_origin="official_v1_original_triplets",
        language_basis="official_split_hwt_language_bucket",
        class_order=CLASSES,
        official_source_sha256=source_sha,
        official_split_sha256=OFFICIAL_SPLIT_SHA256,
        lolo_split_sha256=sha256(split),
        counts={name: group_counts(subset) for name, subset in
                (("train", kept), ("dev", native_dev), ("excluded_train", removed), ("official_dev", dev))},
        cluster_overlap={
            "train/dev": len(train_clusters & dev_clusters),
            # 训练索引是已审计官方 train 的子集，继承其与 blind 的互斥关系。
            "train/blind": 0,
            "train/holdout_lang": len(train_clusters & holdout_clusters),
        },
        blind_disjointness_basis="verified_official_split_sha256_and_train_subset",
    )
    return selection, manifest, {"split.json": split, "manifest.json": json_bytes(manifest)}


def verify_workspace(folder, artifacts):
    if folder.is_symlink() or any((folder / name).is_symlink() or read_artifact(folder / name) != blob
                                  for name, blob in artifacts.items()):
        raise ValueError(f"{folder} 的 LOLO 产物与官方切分推导结果不一致")


def prepare_lolo(work, holdout_lang):
    work = Path(work)
    _, _, artifacts = _lolo_artifacts(*official_train_dev(work), holdout_lang)
    output = work / f"lolo_{holdout_lang}"
    if not output.exists() and not output.is_symlink():
        with tempfile.TemporaryDirectory(dir=work) as temp:
            staged = Path(temp) / output.name
            staged.mkdir()
            for name, blob in artifacts.items():
                (staged / name).write_bytes(blob)
            try:
                staged.rename(output)
            except OSError:
                if not output.is_dir():
                    raise
    verify_workspace(output, artifacts)
    return output / "manifest.json"


def dev_examples(selection):
    return [(f"{gid}/{label}", label, cluster)
            for gid, (phase, _, cluster) in sorted(selection.items()) if phase == "dev"
            for label in range(len(CLASSES))]


def native_partition(work, source_sha, groups, lang):
    selection, parent, artifacts = _lolo_artifacts(source_sha, groups, lang)
    verify_workspace(work / f"lolo_{lang}", artifacts)
    holdout = {cluster for _, language, cluster in groups.values() if language == lang}
    suspicious = {cluster for phase, language, cluster in groups.values()
                  if phase == "train" and language in SUSPICIOUS_LANGUAGES}
    train = {gid: entry for gid, entry in selection.items() if entry[0] == "train" and entry[2] not in suspicious}
    panels = {
        "excluded_train": {gid: entry for gid, entry in groups.items() if entry[0] == "train" and entry[1] == lang},
        "dev": {gid: entry for gid, entry in selection.items() if entry[0] == "dev"},
    }
    clusters = {entry[2] for entry in train.values()}
    overlap = dict(parent["cluster_overlap"], **{
        "train/holdout_lang": len(clusters & holdout),
        "train/suspicious_ru_es_unknown": len(clusters & suspicious),
    })
    if not train or any(overlap.values()):
        raise ValueError(f"{lang} 的原生 LOLO 训练为空或存在来源簇泄漏：{overlap}")
    counts = {name: dict(group_counts(subset), docs=len(subset) * len(CLASSES))
              for name, subset in (("train", train), *panels.items())}
    audit = dict(holdout_lang=lang, official_source_sha256=source_sha, official_split_sha256=OFFICIAL_SPLIT_SHA256,
                 parent_lolo_split_sha256=parent["lolo_split_sha256"], training_groups_sha256=sha256(json_bytes(train)),
                 class_order=list(CLASSES), augmentation=False, counts=counts, cluster_overlap=overlap,
                 blind_disjointness_basis=parent["blind_disjointness_basis"], suspicious_clusters=len(suspicious))
    return train, panels, audit


def native_examples(groups):
    return [(f"{gid}/{label}", label, cluster) for gid, (_, _, cluster) in sorted(groups.items())
            for label in range(len(CLASSES))]


def a1_records(work, lang, excluded, source_sha):
    path = work / A1_FILE
    if not path.exists():
        return {}, None
    blob = read_artifact(path)
    records = decode_artifact(blob, source_sha)
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"{path} 需要 A1 记录数组")
    selected = {}
    for record in records:
        gid = record.get("parent_group_id")
        if not isinstance(gid, str):
            raise ValueError(f"{path} 含无效的 A1 父组 ID")
        if record.get("lang") != lang and gid not in excluded:
            continue
        if (gid not in excluded or record.get("lang") != lang or record.get("id") != f"{gid}/0"
                or record.get("source_cluster_id") != excluded[gid][2] or gid in selected
                or record.get("source_lang", lang) != lang or record.get("target_lang", lang) != lang
                or record.get("label") != 2 or record.get("edit_band") not in A1_BANDS
                or not isinstance(record.get("text"), str) or not record["text"].strip()):
            raise ValueError(f"{path} 的 A1 父文缺失、重复、跨语种或元数据无效：{gid}")
        selected[gid] = record
    if not selected or (source_sha == OFFICIAL_SOURCE_SHA256 and len(selected) != 32):
        raise ValueError(f"{path} 的 {lang} A1 父文数量不符：{len(selected)}")
    return selected, sha256(blob)


def a1_id(gid):
    return f"{gid}/a1"


def load_probabilities(path, ids, split_sha):
    """接受项目的 {id, p} 数组，也接受附训练切分指纹的 records 对象。"""
    blob = read_artifact(path)
    saved = decode_artifact(blob, OFFICIAL_SOURCE_SHA256)
    provenance = "caller_supplied"
    if isinstance(saved, dict):
        if saved.get("training_split_sha256") != split_sha or saved.get("augmentation") is not False:
            raise ValueError(f"{path} 的训练切分指纹或增强设置与原始数据 LOLO 不一致")
        if saved.get("class_order", list(CLASSES)) != list(CLASSES):
            raise ValueError(f"{path} 的概率列顺序须为 {', '.join(CLASSES)}")
        saved, provenance = saved.get("records"), "lolo_split_and_no_augmentation_declared"
    return index_probabilities(saved, ids, path), dict(sha256=sha256(blob), training_provenance=provenance)


def index_probabilities(saved, ids, path):
    if not isinstance(saved, list):
        raise ValueError(f"{path} 需要含 id 和 p 的预测记录数组")
    expected, indexed = set(ids), {}
    if len(expected) != len(ids):
        raise ValueError(f"{path} 的评估切片含重复 ID")
    for record in saved:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"{path} 含无效预测 ID")
        key, vector = record["id"], record.get("p")
        if key not in expected or key in indexed:
            raise ValueError(f"{path} 含切片外或重复的预测 ID {key}")
        if (not isinstance(vector, list) or len(vector) != len(CLASSES)
                or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in vector)
                or not math.isclose(sum(vector), 1., rel_tol=0, abs_tol=1e-6)):
            raise ValueError(f"{path} 的三类概率无效，ID {key}")
        indexed[key] = vector
    if len(indexed) != len(ids):
        raise ValueError(f"{path} 缺少 {len(ids) - len(indexed)} 条切片预测")
    return np.asarray([indexed[key] for key in ids]).reshape(-1, len(CLASSES))


def class_f1(confusion):
    denom = confusion.sum(axis=-2) + confusion.sum(axis=-1)
    return 2 * np.diagonal(confusion, axis1=-2, axis2=-1) / np.maximum(denom, 1)


def metrics(confusion):
    f1 = class_f1(confusion)
    return dict(macro_f1=float(f1.mean()), class_f1=dict(zip(CLASSES, f1.tolist(), strict=True)),
                hlt_recall=float(confusion[2, 2] / max(confusion[2].sum(), 1)), confusion=confusion.tolist())


def cluster_confusions(labels, clusters, probabilities):
    _, index = np.unique(clusters, return_inverse=True)
    tables = np.zeros((index.max() + 1, len(probabilities), 3, 3), dtype=np.int64)
    for i, probs in enumerate(probabilities):
        np.add.at(tables, (index, i, labels, probs.argmax(axis=1)), 1)
    return tables


def bootstrap_macro_f1(tables, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """每次有放回地抽取完整来源簇，同一次抽样用于所有配方。"""
    n, recipes = tables.shape[:2]
    flat = tables.reshape(n, -1)
    rng = np.random.default_rng(seed)
    values = np.empty((draws, recipes))
    for draw in range(draws):
        counts = np.bincount(rng.integers(n, size=n), minlength=n)
        confusion = (counts @ flat).reshape(recipes, 3, 3)
        values[draw] = class_f1(confusion).mean(axis=-1)
    return values


def astra_gate(deltas):
    by_language = {lang: float(deltas[lang]) for lang in LANGUAGES if lang in deltas}
    if len(by_language) < len(LANGUAGES):
        return dict(verdict="incomplete", delta_by_language=by_language, mean_delta=None)
    effects = [Fraction(str(deltas[lang])) for lang in LANGUAGES]
    mean = sum(effects) / len(effects)
    passed = mean > 0 and min(effects) >= -MAX_LANGUAGE_LOSS
    return dict(verdict="pass" if passed else "fail", delta_by_language=by_language, mean_delta=float(mean))


def exact_macro_f1(confusion):
    # 以有理数判定严格大于零与恰等于 0.005 的边界。
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    return sum(Fraction(2 * int(tp), max(int(total), 1))
               for tp, total in zip(confusion.diagonal(), denom, strict=True)) / len(CLASSES)


def evaluate_language(selection, manifest, paths):
    ids, labels, clusters = zip(*dev_examples(selection), strict=True)
    required = set().union(*RECIPES.values())
    if missing := required - paths.keys():
        raise ValueError(f"{manifest['holdout_lang']} 缺少候选预测 {', '.join(sorted(missing))}")
    probabilities, inputs = {}, {}
    for name, path in sorted(paths.items()):
        probabilities[name], inputs[name] = load_probabilities(path, ids, manifest["lolo_split_sha256"])
    blended = {recipe: sum(weight * probabilities[model] for model, weight in weights.items())
               for recipe, weights in RECIPES.items()}
    candidate_counts = cluster_confusions(labels, clusters, list(probabilities.values())).sum(axis=0)
    candidates = {name: metrics(cm) for name, cm in zip(probabilities, candidate_counts, strict=True)}
    recipe_counts = cluster_confusions(labels, clusters, list(blended.values()))
    totals = dict(zip(blended, recipe_counts.sum(axis=0), strict=True))
    recipes = {name: metrics(cm) for name, cm in totals.items()}
    draws = bootstrap_macro_f1(recipe_counts)
    comparisons, effects = {}, {}
    baseline = exact_macro_f1(totals["global"])
    for i, name in enumerate(blended):
        if name != "global":
            effects[name] = exact_macro_f1(totals[name]) - baseline
            comparisons[name] = dict(delta=float(effects[name]),
                                     ci95=np.quantile(draws[:, i] - draws[:, 0], [.025, .975]).tolist())
    report = dict(dev=manifest["counts"]["dev"], lolo_split_sha256=manifest["lolo_split_sha256"], inputs=inputs,
                  candidates=candidates, recipes=recipes, paired_vs_global=comparisons)
    return report, effects


def evaluate_lolo(work, predictions):
    work = Path(work)
    source_sha, groups = official_train_dev(work)
    results, effects = {}, {}
    for lang, paths in predictions.items():
        selection, manifest, artifacts = _lolo_artifacts(source_sha, groups, lang)
        verify_workspace(work / f"lolo_{lang}", artifacts)
        results[lang], effects[lang] = evaluate_language(selection, manifest, paths)
    gates = {name: astra_gate({lang: delta[name] for lang, delta in effects.items()})
             for name in RECIPES if name != "global"}
    return dict(class_order=CLASSES, recipe_weights=RECIPES, official_split_sha256=OFFICIAL_SPLIT_SHA256,
                bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="source_cluster", paired=True),
                max_language_loss=float(MAX_LANGUAGE_LOSS), by_language=results, astra_gate=gates)


def stratified_delta(tables, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """分语种抽取来源簇，每次对 G、R 使用相同的簇样本，再对两语增益取等权平均。"""
    rng = np.random.default_rng(seed)
    delta = np.zeros(draws)
    for language_tables in tables:
        scores = bootstrap_macro_f1(language_tables, draws, rng)
        delta += (scores[:, 1] - scores[:, 0]) / len(tables)
    return delta


def blend_routing(probabilities):
    return [sum(weight * probabilities[model] for model, weight in weights.items())
            for weights in ROUTING_WEIGHTS.values()]


def routing_panel(examples, probabilities):
    _, labels, clusters = zip(*examples, strict=True)
    tables = cluster_confusions(labels, clusters, blend_routing(probabilities))
    g, r = tables.sum(axis=0)
    delta = exact_macro_f1(r) - exact_macro_f1(g)
    return dict(G=metrics(g), R=metrics(r), delta=float(delta)), delta, tables


def routing_gate(stage, effects, tables):
    pt_pass = effects["pt"]["excluded_train"] > 0 and effects["pt"]["dev"] >= -MAX_LANGUAGE_LOSS
    if stage == "pt-only":
        return dict(decision="PROCEED_AR" if pt_pass else "REJECT_ABORT_AR",
                    checks=dict(pt_excluded_train_positive=effects["pt"]["excluded_train"] > 0,
                                pt_dev_floor=effects["pt"]["dev"] >= -MAX_LANGUAGE_LOSS))
    excluded = [effects[lang]["excluded_train"] for lang in LANGUAGES]
    dev = [effects[lang]["dev"] for lang in LANGUAGES]
    mean_excluded = sum(excluded) / len(excluded)
    mean_dev = sum(dev) / len(dev)
    draws = stratified_delta([tables[lang]["excluded_train"] for lang in LANGUAGES])
    ci = np.quantile(draws, [.025, .975]).tolist()
    checks = dict(pt_excluded_train_positive=excluded[0] > 0, ar_excluded_train_positive=excluded[1] > 0,
                  excluded_train_mean=mean_excluded >= MAX_LANGUAGE_LOSS, bootstrap_lower_positive=ci[0] > 0,
                  dev_mean=mean_dev >= 0, dev_language_floor=min(dev) >= -MAX_LANGUAGE_LOSS)
    lgt_report, lgt_exact = {}, {}
    for panel in NATIVE_PANELS:
        pooled = sum(tables[lang][panel].sum(axis=0) for lang in LANGUAGES)
        f1 = {recipe: Fraction(2 * int(cm[1, 1]), max(int(cm[1, :].sum() + cm[:, 1].sum()), 1))
              for recipe, cm in zip(ROUTING_WEIGHTS, pooled, strict=True)}
        delta = f1["R"] - f1["G"]
        checks[f"pooled_{panel}_lgt_floor"] = delta >= -MAX_POOLED_LGT_LOSS
        lgt_report[f"pooled_{panel}_lgt_f1"] = {recipe: float(score) for recipe, score in f1.items()}
        lgt_report[f"pooled_{panel}_lgt_delta"] = float(delta)
        lgt_exact[panel] = dict(G=str(f1["G"]), R=str(f1["R"]), delta=str(delta))
    return dict(decision="ACCEPT" if all(checks.values()) else "REJECT", checks=checks,
                mean_excluded_train_delta=float(mean_excluded), mean_dev_delta=float(mean_dev),
                excluded_train_ci95=ci, pooled_lgt_f1_exact=lgt_exact, **lgt_report)


def read_native_run(folder, audit, model):
    from research.fit_native_lolo import EFFECTIVE_BATCH, read_resume_state, verified_recipe

    manifest_path = folder / "manifest.json"
    source_sha = audit["official_source_sha256"]
    manifest = decode_artifact(read_artifact(manifest_path), source_sha)
    if not isinstance(manifest, dict) or any(manifest.get(k) != v for k, v in audit.items()):
        raise ValueError(f"{manifest_path} 的训练切分或来源簇记录不符")
    cfg = dict(verified_recipe(model), split=audit["training_groups_sha256"])
    updates = cfg["epochs"] * math.ceil(audit["counts"]["train"]["docs"] / EFFECTIVE_BATCH)
    completion = manifest.get("completion")
    if (manifest.get("model") != model or manifest.get("config") != cfg or manifest.get("expected_updates") != updates
            or not isinstance(completion, dict) or completion.get("updates") != updates
            or not isinstance(completion.get("predictions_sha256"), dict)):
        raise ValueError(f"{folder} 的固定轮次训练或预测未完整记录")
    config_path, weights, resume = folder / "config.json", folder / "best.pt", folder / "resume.pt"
    if decode_artifact(read_artifact(config_path), source_sha) != cfg:
        raise ValueError(f"{config_path} 的配方与运行清单不一致")
    reject_blind_path(weights)
    if weights.is_symlink() or not weights.is_file():
        raise ValueError(f"{weights} 缺少实际最终权重")
    state = read_resume_state(resume)
    if state["updates"] != updates:
        raise ValueError(f"{resume} 的更新数为 {state['updates']}，预期 {updates}")
    if digest(weights) != completion.get("weights_sha256"):
        raise ValueError(f"{weights} 的最终更新权重指纹不一致")
    return manifest


def read_native_probabilities(folder, manifest, panel, ids, *, override=None):
    path = override if override is not None else folder / f"{panel}.json"
    blob = read_artifact(path)
    if sha256(blob) != manifest["completion"]["predictions_sha256"].get(panel):
        raise ValueError(f"{path} 的 SHA-256 与完成记录不一致")
    return index_probabilities(decode_artifact(blob, manifest["official_source_sha256"]), ids, path)


def stress_counts(predictions, indices):
    hwt, hlt, a1 = predictions[np.asarray(indices, dtype=int)].T
    return stress_metrics(dict(parents=len(indices), hwt_false_positives=int(np.count_nonzero(hwt != 0)),
                               hwt_as_hlt=int(np.count_nonzero(hwt == 2)),
                               official_hlt_correct=int(np.count_nonzero(hlt == 2)),
                               a1_hlt_correct=int(np.count_nonzero(a1 == 2))))


def stress_metrics(counts):
    n = counts["parents"]
    return dict(counts, official_hlt_recall=counts["official_hlt_correct"] / n if n else None,
                a1_hlt_recall=counts["a1_hlt_correct"] / n if n else None)


def pooled_a1(by_language):
    def combine(*scores):
        return stress_metrics({key: sum(score[key] for score in scores) for key in scores[0]
                               if not key.endswith("_recall")})

    return {recipe: dict(overall=combine(*(result[recipe]["overall"] for result in by_language)),
                         by_edit_band={band: combine(*(result[recipe]["by_edit_band"][band] for result in by_language))
                                       for band in A1_BANDS}) for recipe in ROUTING_WEIGHTS}


def evaluate_a1(work, out_root, lang, source_sha, excluded, manifests):
    records, fingerprint = a1_records(work, lang, excluded, source_sha)
    if any(run.get("a1_source_sha256") != fingerprint for run in manifests.values()):
        raise ValueError(f"{lang} 的 A1 来源指纹与运行清单不符")
    if not records:
        return None
    parents = sorted(records)
    ids = [a1_id(gid) for gid in parents]
    native_ids = [id_ for id_, _, _ in native_examples(excluded)]
    positions = {id_: i for i, id_ in enumerate(native_ids)}
    native, a1 = {}, {}
    for model, manifest in manifests.items():
        folder = out_root / lang / model
        native[model] = read_native_probabilities(folder, manifest, "excluded_train", native_ids)
        a1[model] = read_native_probabilities(folder, manifest, "a1", ids)
    native_y = [p.argmax(axis=1) for p in blend_routing(native)]
    a1_y = [p.argmax(axis=1) for p in blend_routing(a1)]
    by_band = {band: [i for i, gid in enumerate(parents) if records[gid]["edit_band"] == band] for band in A1_BANDS}
    result = {}
    for recipe, official, stress in zip(ROUTING_WEIGHTS, native_y, a1_y, strict=True):
        joined = np.array([(official[positions[f"{gid}/0"]], official[positions[f"{gid}/2"]], label)
                           for gid, label in zip(parents, stress, strict=True)])
        result[recipe] = dict(overall=stress_counts(joined, range(len(parents))),
                              by_edit_band={band: stress_counts(joined, indices) for band, indices in by_band.items()})
    return result


def evaluate_48h(work, out_root, stage, *, lang_tag_allowed=True, predictions=None):
    if stage not in ("pt-only", "full"):
        raise ValueError("评估阶段须为 pt-only 或 full")
    reject = "REJECT_ABORT_AR" if stage == "pt-only" else "REJECT"
    results, effects, tables, stress_inputs = {}, {}, {}, {}
    report = dict(stage=stage, comparison="R-G", recipe_weights=ROUTING_WEIGHTS, by_language=results,
                  lang_tag_allowed=lang_tag_allowed)
    policy_checks = dict(lang_tag_allowed=lang_tag_allowed)
    if not lang_tag_allowed:
        return dict(report, decision=reject, checks=policy_checks)

    work = Path(work)
    supplied_root = out_root is not None
    out_root = Path(out_root) if out_root is not None else work / "48h/lolo"
    langs = ("pt",) if stage == "pt-only" else LANGUAGES
    folders = {(lang, model): out_root / lang / model for lang in langs for model in NATIVE_MODELS}
    predictions = predictions or {}
    verify_runs = supplied_root or not predictions or any(path.is_symlink() or path.exists() for path in folders.values())
    try:
        source_sha, groups = official_train_dev(work)
        verify_runs = verify_runs or source_sha == OFFICIAL_SOURCE_SHA256
        report["prediction_source"] = "model_runs" if verify_runs else "explicit_overrides"
        for lang in langs:
            _, panels, audit = native_partition(work, source_sha, groups, lang)
            results[lang] = dict(audit=audit)
            if verify_runs:
                manifests = {model: read_native_run(folders[lang, model], audit, model) for model in NATIVE_MODELS}
                results[lang]["models"] = {model: run["completion"] for model, run in manifests.items()}
                stress_inputs[lang] = panels["excluded_train"], manifests
            effects[lang], tables[lang] = {}, {}
            for panel in NATIVE_PANELS:
                examples = native_examples(panels[panel])
                ids = [id_ for id_, _, _ in examples]
                probs = {}
                for model in NATIVE_MODELS:
                    override = predictions.get((lang, model, panel))
                    if verify_runs:
                        probs[model] = read_native_probabilities(folders[lang, model], manifests[model], panel, ids,
                                                                 override=override)
                    elif override is None:
                        raise ValueError(f"缺少显式预测 {lang} {model} {panel}")
                    else:
                        records = decode_artifact(read_artifact(override), source_sha)
                        probs[model] = index_probabilities(records, ids, override)
                results[lang][panel], effects[lang][panel], tables[lang][panel] = routing_panel(examples, probs)
    except (OSError, ValueError) as exc:
        if verify_runs:
            policy_checks["complete_models"] = False
        return dict(report, decision=reject, checks=policy_checks, error=str(exc))
    report.update(routing_gate(stage, effects, tables))
    report["checks"].update(policy_checks)
    if verify_runs:
        report["checks"]["complete_models"] = True
    if stage == "full":
        report["bootstrap"] = dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="source_cluster",
                                   paired=True, stratified_by="language")
    report["a1"] = {}
    for lang, (excluded, manifests) in stress_inputs.items():
        try:
            report["a1"][lang] = evaluate_a1(work, out_root, lang, source_sha, excluded, manifests)
        except (OSError, ValueError) as exc:
            report["a1"][lang] = dict(error=str(exc))
    if stage == "full" and all("G" in report["a1"].get(lang, {}) for lang in langs):
        report["a1"]["pooled"] = pooled_a1(list(report["a1"].values()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare-lolo", help="生成官方原始训练与开发的组索引和审计清单",
                             description="在 lolo_pt 或 lolo_ar 中生成切分索引和审计清单。所有产物均为元数据。")
    prepare.add_argument("--holdout-lang", choices=LANGUAGES, required=True)
    evaluate = sub.add_parser("evaluate-lolo", help="评测已保存的 LOLO 概率。pt 和 ar 齐备时给出 Astra 判定",
                              description="概率 JSON 为 {id, p} 记录数组，p 按 HWT、LGT、HLT 排列。"
                              "可用 records 对象同时提供 training_split_sha256 与 augmentation=false。")
    evaluate.add_argument("--predictions", nargs=3, metavar=("LANG", "MODEL", "JSON"), action="append",
                          required=True, help="逐模型指定原始 LOLO 开发概率，模型名为 Q35_lolo、B_lolo、Q4_lolo")
    native = sub.add_parser("evaluate-48h", help="计算原生 LOLO 的 R−G 增益及单语、双语准入判定")
    native.add_argument("--stage", required=True, choices=("pt-only", "full"))
    native.add_argument("--out-root", type=Path, help="运行目录，默认 <work>/48h/lolo")
    native.add_argument("--lang-tag-allowed", action=argparse.BooleanOptionalAction, default=True,
                        help="评估政策是否允许使用官方语种标签，默认允许")
    native.add_argument("--predictions", nargs=4, metavar=("LANG", "MODEL", "PANEL", "JSON"), action="append",
                        help="逐语言、模型和切片指定 {id, p} 概率数组。官方评估仍须校验运行目录")
    for command in (prepare, evaluate, native):
        command.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    try:
        if args.action == "prepare-lolo":
            print(prepare_lolo(args.work, args.holdout_lang))
            return
        if args.action == "evaluate-48h":
            overrides = {}
            for lang, model, panel, path in args.predictions or ():
                key = lang, model, panel
                if lang not in LANGUAGES or model not in NATIVE_MODELS or panel not in NATIVE_PANELS or key in overrides:
                    raise ValueError(f"显式预测的语种、模型或切片无效或重复：{lang} {model} {panel}")
                overrides[key] = Path(path)
            report = evaluate_48h(args.work, args.out_root, args.stage, lang_tag_allowed=args.lang_tag_allowed,
                                  predictions=overrides or None)
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return
        predictions = {}
        for lang, model, path in args.predictions:
            if lang not in LANGUAGES or model in predictions.setdefault(lang, {}):
                raise ValueError(f"预测语种无效或候选重复 {lang} {model}")
            predictions[lang][model] = Path(path)
        print(json.dumps(evaluate_lolo(args.work, predictions), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

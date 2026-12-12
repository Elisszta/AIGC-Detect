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
RECIPES = {
    "global": {"Q35_lolo": .5, "B_lolo": .5},
    "route_q4_q35_b": {"Q4_lolo": .5, "Q35_lolo": .25, "B_lolo": .25},
    "route_q4_b": {"Q4_lolo": .5, "B_lolo": .5},
}
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 41
MAX_LANGUAGE_LOSS = Fraction(1, 200)


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def read_artifact(path):
    for candidate in (path, path.resolve()):
        if candidate.name.lower() == "train.json" or any(
            re.search(r"(?:^|[_.-])blind(?:$|[_.-])", part, re.IGNORECASE) for part in candidate.parts
        ):
            raise ValueError(f"LOLO 只能读取切分清单与开发集概率，收到 {path}")
    return path.read_bytes()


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


def load_probabilities(path, ids, split_sha):
    """接受项目的 {id, p} 数组，也接受附训练切分指纹的 records 对象。"""
    blob = read_artifact(path)
    saved = json.loads(blob)
    provenance = "caller_supplied"
    if isinstance(saved, dict):
        if saved.get("training_split_sha256") != split_sha or saved.get("augmentation") is not False:
            raise ValueError(f"{path} 的训练切分指纹或增强设置与原始数据 LOLO 不一致")
        if saved.get("class_order", list(CLASSES)) != list(CLASSES):
            raise ValueError(f"{path} 的概率列顺序须为 {', '.join(CLASSES)}")
        saved, provenance = saved.get("records"), "lolo_split_and_no_augmentation_declared"
    if not isinstance(saved, list):
        raise ValueError(f"{path} 需要含 id 和 p 的预测记录数组")
    expected, indexed = set(ids), {}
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
    return np.asarray([indexed[key] for key in ids]), dict(sha256=sha256(blob), training_provenance=provenance)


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
    for command in (prepare, evaluate):
        command.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    try:
        if args.action == "prepare-lolo":
            print(prepare_lolo(args.work, args.holdout_lang))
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

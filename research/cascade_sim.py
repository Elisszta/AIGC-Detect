"""在已保存的 Wave 5 Dev 概率上评估 Q35 → Q4 置信度门控。"""

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

Q4_RUN = "qwen4-35b-fp8-B-41-ea955c2f495d"
Q35_RUN = "qwen3.5-4b-B-41-fd522b5da8dd"
BLENDS = {"Q4+Q35 50:50": {"Q4": .5, "Q35": .5},
          "Q4+Q35+B 50:25:25": {"Q4": .5, "Q35": .25, "B": .25}}
GATES = ("max_prob", "margin")
THRESHOLDS = (.990, .995, .998, .999, .9995, .9999)
LANGUAGES = ("ar", "de", "en", "fr", "pt", "zh")
DRAWS, SEED = 20_000, 41
PROB_FILES = {"full": ("dev_predictions.json", "dev"),
              "format_normalized": ("dev_format_predictions.json", "fmt")}


def cascade_probabilities(q35, full_fusion, gate, threshold):
    """返回逐篇概率及早退掩码。未达到门槛的篇目保留原融合概率。"""
    if not 0 <= threshold <= 1:
        raise ValueError("门槛须在 [0, 1] 范围内")
    if gate == "max_prob":
        confidence = q35.max(axis=1)
    elif gate == "margin":
        top_two = np.partition(q35, -2, axis=1)[:, -2:]
        confidence = top_two[:, 1] - top_two[:, 0]
    else:
        raise ValueError(f"未知门控指标：{gate}")
    early_exit = confidence > threshold
    return np.where(early_exit[:, None], q35, full_fusion), early_exit


def load_dev(work, prob_dir, dev_metadata):
    from research.eval_ru_es_panel import align_native, file_evidence, panel_sha256
    from track1.data import read

    archive_path = work / "wave5_replay_summary.json"
    archive = read(archive_path)
    native = archive["inputs"]["native"]
    provenance = archive["provenance"]["native"]
    rows = native["rows"]
    if (archive["class_order"] != [0, 1, 2] or len(rows) != 5757
            or panel_sha256(rows) != provenance["ordered_panel_sha256"]):
        raise ValueError("Wave 5 Dev 面板与归档指纹不一致")

    expected_meta = provenance["dev_metadata"]
    dev_metadata = dev_metadata or Path(expected_meta["path"])
    meta_evidence = file_evidence(dev_metadata)
    if meta_evidence["sha256"] != expected_meta["sha256"]:
        raise ValueError("Dev 切片元数据与归档指纹不一致")
    meta = read(dev_metadata)
    metadata = {row["id"]: row for row in meta["rows"]}
    quarantine = set(meta["quarantine"])
    if len(metadata) != len(meta["rows"]) or metadata.keys() != {row["source_id"] for row in rows}:
        raise ValueError("Dev 切片元数据的 ID 与面板不一致")
    for row in rows:
        item = metadata[row["source_id"]]
        if (row["clean"] != (item["cluster"] not in quarantine)
                or row["source_cluster_id"] != meta["merged"][item["cluster"]]):
            raise ValueError(f'Dev 清洗或来源簇元数据不一致：{row["source_id"]}')

    evidence = {"archive": file_evidence(archive_path), "dev_metadata": meta_evidence,
                "split_config_sha256": provenance["split_config_sha256"],
                "ordered_panel_sha256": provenance["ordered_panel_sha256"], "probabilities": {}}
    probs = {}
    for population, (filename, suffix) in PROB_FILES.items():
        archived = native["probabilities"][population]
        probs[population] = {"B": align_native(rows, archived["B"])}
        checked = evidence["probabilities"][population] = {"B": {"archive_member": "B"}}
        for alias, run, stem in (("Q4", Q4_RUN, "qwen4"), ("Q35", Q35_RUN, "qwen35")):
            path = work / "runs" / run / filename
            reference = provenance["members"][alias][population]["sha256"]
            info = file_evidence(path)
            saved = align_native(rows, read(path))
            if info["sha256"] != reference or not np.array_equal(saved, align_native(rows, archived[alias])):
                raise ValueError(f"{path} 与 Wave 5 归档概率不一致")
            checked[alias] = {"run": info}
            copy = prob_dir / f"{stem}_{suffix}.json"
            if copy.is_file():
                info = file_evidence(copy)
                if not np.array_equal(saved, align_native(rows, read(copy))):
                    raise ValueError(f"{copy} 与运行目录概率不一致")
                checked[alias]["matched_copy"] = info
            probs[population][alias] = saved

    languages = np.array([row["target_lang"] for row in rows])
    full = np.ones(len(rows), dtype=bool)
    masks = {"full": full, "clean": np.array([row["clean"] for row in rows]), "format_normalized": full}
    masks.update({lang: languages == lang for lang in LANGUAGES})
    masks["light_hlt"] = np.array([metadata[row["source_id"]]["light_hlt"] for row in rows])
    if masks["clean"].sum() != 5700 or not masks["light_hlt"].any():
        raise ValueError("Dev clean 或 light_hlt 切片行数不一致")
    return rows, probs, masks, evidence, meta["cuts"]["hlt_edit"][0], archive["results"]["native_dev"]


def evaluate_population(rows, probabilities):
    from research.eval_ru_es_panel import confusion_bootstrap, macro_from_confusion
    from track1.data import f1_metrics

    y = np.array([row["label"] for row in rows])
    results = {}
    for name, weights in BLENDS.items():
        baseline = sum(weight * probabilities[alias] for alias, weight in weights.items())
        baseline_labels = baseline.argmax(axis=1)
        baseline_metrics = f1_metrics(y, baseline_labels)
        baseline_correct = baseline_labels == y
        predictions = {"full_fusion": baseline}
        cases = []
        for gate in GATES:
            for threshold in THRESHOLDS:
                gated, early_exit = cascade_probabilities(probabilities["Q35"], baseline, gate, threshold)
                predictions[gate, threshold] = gated
                labels = gated.argmax(axis=1)
                correct = labels == y
                saved = int(early_exit.sum())
                metrics = f1_metrics(y, labels)
                cases.append(dict(gate=gate, threshold=threshold, q4_forwards_saved=saved,
                                  q4_forwards_needed=len(y) - saved, q4_forwards_saved_pct=100 * saved / len(y),
                                  label_flips=int(np.count_nonzero(labels != baseline_labels)),
                                  recovered=int(np.count_nonzero(correct & ~baseline_correct)),
                                  broken=int(np.count_nonzero(~correct & baseline_correct)),
                                  macro_f1=metrics["macro_f1"], hlt_recall=metrics["hlt_recall"],
                                  delta_macro_f1=metrics["macro_f1"] - baseline_metrics["macro_f1"]))

        samples = macro_from_confusion(confusion_bootstrap(rows, predictions, DRAWS, SEED))
        intervals = np.quantile(samples[:, 1:] - samples[:, :1], [.025, .975], axis=0).T
        for case, ci in zip(cases, intervals, strict=True):
            case["delta_macro_f1_ci95"] = ci.tolist()
        results[name] = {"full_fusion": baseline_metrics, "gates": cases}
    return dict(n=len(rows), clusters=len({row["source_cluster_id"] for row in rows}), fusions=results)


def main(argv=None):
    from track1.data import write

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--prob-dir", type=Path, default=Path("/tmp/wave5_probs"))
    parser.add_argument("--dev-metadata", type=Path, help="与归档 SHA-256 一致的 Dev 切片元数据副本")
    args = parser.parse_args(argv)
    rows, probs, masks, provenance, light_cut, references = load_dev(args.work, args.prob_dir, args.dev_metadata)
    populations = {}
    for name, mask in masks.items():
        selected = [row for row, keep in zip(rows, mask, strict=True) if keep]
        source = "format_normalized" if name == "format_normalized" else "full"
        result = evaluate_population(selected, {alias: p[mask] for alias, p in probs[source].items()})
        if name in references:
            for fusion, report in result["fusions"].items():
                if report["full_fusion"]["confusion"] != references[name]["results"][fusion]["confusion"]:
                    raise ValueError(f"{name}/{fusion} 的完整融合混淆矩阵与归档不一致")
        populations[name] = result

    report = dict(schema_version=1, partition="dev", class_order=["HWT", "LGT", "HLT"], blends=BLENDS,
                  routing=dict(comparison=">", early_exit="Q35", fallback="full_fusion", thresholds=THRESHOLDS),
                  bootstrap=dict(draws=DRAWS, seed=SEED, unit="audited_source_cluster", interval="percentile",
                                 statistic="cascade_minus_full_fusion_macro_f1"),
                  light_hlt_edit_cutoff=light_cut, provenance=provenance, populations=populations)
    path = args.work / "cascade_sim_summary.json"
    write(path, report)
    print("切片篇数 " + "  ".join(f"{name}={value['n']}" for name, value in populations.items()))
    print("完整 Dev 门控结果（其余切片见 JSON）")
    print("融合 | 门控 | 阈值 | 省 Q4 | 翻转 | 修正 | 新错 | Δ Macro-F1 | 配对 95% CI")
    for fusion, values in populations["full"]["fusions"].items():
        for case in values["gates"]:
            lo, hi = case["delta_macro_f1_ci95"]
            print(f"{fusion} | {case['gate']} | {case['threshold']:.4f} | "
                  f"{case['q4_forwards_saved']}/{len(rows)} ({case['q4_forwards_saved_pct']:.4f}%) | "
                  f"{case['label_flips']} | {case['recovered']} | {case['broken']} | "
                  f"{case['delta_macro_f1']:+.6f} | [{lo:+.6f}, {hi:+.6f}]")
    print(path)


if __name__ == "__main__":
    main()

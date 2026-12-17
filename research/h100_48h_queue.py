"""核验 H100 产物、在审计 Dev 上关闭选型并生成两台机器的限时队列。"""

import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from track1.data import V1_SPLIT_SHA256, atomic, dataset, digest, f1_metrics, read, write

RUNS = {
    "A41": "qwen4-35b-fp8-B-41-ea955c2f495d",
    "C41": "qwen4-35b-fp8-B-41-74d802d599d5",
    "A73": "qwen4-35b-fp8-B-73-b475e956bca8",
    "C73": "qwen4-35b-fp8-B-73-19ca2f06a217",
    "Q35": "qwen3.5-4b-B-41-fd522b5da8dd",
    "B": "bge-m3-B-41-398493d10bce",
    "Q3": "qwen3-B-41-e404cc9697f6",
}
PREFIXES = {"A41": "e7558a48160cbab5", "Q35": "985f1499e419040e",
            "B": "2ad9f536c95142f6", "Q3": "66714e7f643bcb48", "C41": "fe45992af7d2bc91"}
RECIPES = {
    "G0": {"A41": .5, "Q35": .25, "B": .25},
    "GS": {"A41": .25, "A73": .25, "Q35": .25, "B": .25},
    "GC": {"C41": .25, "C73": .25, "Q35": .25, "B": .25},
    "GA": {"A41": .25, "C41": .25, "Q35": .25, "B": .25},
    "R": {"Q35": .5, "B": .5},
    "fallback": dict.fromkeys(("Q35", "Q3", "B"), 1 / 3),
}
# 每组最后一个 run 适用挑战者的单模型分数下限。
CHALLENGER_RUNS = {"GS": ("A73",), "GC": ("C41", "C73"), "GA": ("C41",)}
DIGEST_FILES = {"config_sha256": "config.json", "dev_sha256": "dev_predictions.json",
                "format_sha256": "dev_format_predictions.json"}
LANGUAGES = ("ar", "de", "en", "fr", "pt", "zh")
UPDATES, DRAWS, SEED = 5761, 20_000, 41
FULL_ROWS, CLEAN_ROWS, FULL_CLUSTERS, CLEAN_CLUSTERS = 5757, 5700, 1883, 1867
LONG_CHARS = 3108
# 固定已审计的顺序、标签、语言、合并簇及 clean 标志。
PANEL_SHA256 = "554c638ec03a163b7c7d8c26be416e3cd672453de46ab9ec77ee6b6b90a00050"
FREEZE_DEADLINE = "2026-12-15T15:26:00+08:00"


def dev_artifact(path, *, shared_source=False):
    for candidate in (path, path.resolve()):
        if ((not shared_source and candidate.name.lower() == "train.json") or any(
                re.search(r"(?:^|[_.-])blind(?:$|[_.-])", part, re.I) for part in candidate.parts)):
            raise ValueError(f"只接受 Dev 产物：{path}")
    return path


def run_folder(work, name):
    alias = "A41" if name == "Q4" else name
    name = RUNS.get(alias, alias)
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"请使用 work/runs 下的 run 名称：{name}")
    return dev_artifact(work / "runs" / name)


def verify_run(folder, expected_prefix=None):
    from track1.runs import verify_weights

    metrics = read(dev_artifact(folder / "metrics.json"))
    hashes = {key: metrics.get(key) for key in ("weights_sha256", *DIGEST_FILES)}
    for key, value in hashes.items():
        if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
            raise ValueError(f"{folder} 缺少有效的 {key}")
    if expected_prefix is not None and (not re.fullmatch(r"[a-f0-9]{1,64}", expected_prefix)
                                        or not hashes["weights_sha256"].startswith(expected_prefix)):
        raise ValueError(f"{folder} 权重指纹与预期前缀 {expected_prefix} 不一致")
    for key, name in DIGEST_FILES.items():
        if digest(dev_artifact(folder / name)) != hashes[key]:
            raise ValueError(f"{folder / name} 的 {key} 不一致")
    cfg = read(dev_artifact(folder / "config.json"))
    verify_weights(dev_artifact(folder / "best.pt"), cfg, hashes["weights_sha256"])
    return cfg, hashes


def load_panel(work, archive_path):
    split_hash = digest(dev_artifact(work / "split.json"))
    archive = read(dev_artifact(archive_path))
    rows = archive["inputs"]["native"]["rows"]
    clean = [row for row in rows if row["clean"]]
    keys = [[r["source_id"], r["label"], r["target_lang"], r["source_cluster_id"], r["clean"]] for r in rows]
    fingerprint = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode()).hexdigest()
    if (split_hash != V1_SPLIT_SHA256 or archive["provenance"]["native"]["split_config_sha256"] != split_hash
            or archive["class_order"] != [0, 1, 2] or fingerprint != PANEL_SHA256
            or len(rows) != FULL_ROWS or len(clean) != CLEAN_ROWS
            or len({r["source_cluster_id"] for r in rows}) != FULL_CLUSTERS
            or len({r["source_cluster_id"] for r in clean}) != CLEAN_CLUSTERS):
        raise ValueError("官方 Dev 面板、切分或审计簇指纹不一致")
    return rows


@dataclass
class ScoredRun:
    member: dict
    full: np.ndarray
    normalized: np.ndarray
    updates: int | None


def load_run(work, alias, rows):
    from track1.runs import read_probabilities

    folder = run_folder(work, alias)
    cfg, hashes = verify_run(folder, PREFIXES.get(alias))
    if cfg["split"] != V1_SPLIT_SHA256:
        raise ValueError(f"{folder} 的配置与官方 Dev 切分不一致")
    ids = [dict(id=r["source_id"]) for r in rows]
    full, normalized = (read_probabilities(dev_artifact(folder / DIGEST_FILES[key]), ids)
                        for key in ("dev_sha256", "format_sha256"))
    runtime = dev_artifact(folder / "runtime.json")
    updates = read(runtime).get("updates") if runtime.is_file() else None
    member = dict(run=f"runs/{folder.name}", weights_sha256=hashes["weights_sha256"],
                  config_sha256=hashes["config_sha256"], dev_sha256=hashes["dev_sha256"])
    return ScoredRun(member, full, normalized, updates)


def exact_f1(confusion):
    cm = np.asarray(confusion)
    return [Fraction(2 * int(tp), max(1, int(total)))
            for tp, total in zip(cm.diagonal(), cm.sum(0) + cm.sum(1), strict=True)]


def exact_macro(confusion):
    return sum(exact_f1(confusion)) / 3


def score_pair(y, full, normalized):
    return dict(full=f1_metrics(y, full.argmax(1)), format=f1_metrics(y, normalized.argmax(1)))


def compare_c41(a41, c41, updates):
    full_delta = exact_macro(c41["full"]["confusion"]) - exact_macro(a41["full"]["confusion"])
    format_delta = exact_macro(c41["format"]["confusion"]) - exact_macro(a41["format"]["confusion"])
    base, candidate = a41["full"]["errors"], c41["full"]["errors"]
    hlt_reduction = base["HLT->HWT"] - candidate["HLT->HWT"]
    hwt_increase = candidate["HWT->HLT"] - base["HWT->HLT"]
    gates = dict(updates=type(updates) is int and updates == UPDATES, full_dev=full_delta >= 0,
                 format_drop=format_delta >= -Fraction(".001"),
                 improvement=full_delta > 0 or (hlt_reduction >= 5 and hwt_increase <= 3))
    passed = all(gates.values())
    return dict(verdict="C41_PASS" if passed else "C41_FAIL", next_run="C73" if passed else "A73",
                updates=updates, full_delta=float(full_delta), format_delta=float(format_delta),
                format_drop=float(-format_delta), hlt_to_hwt_reduction=hlt_reduction,
                hwt_to_hlt_increase=hwt_increase, gates=gates, A41=a41, C41=c41)


def judge_c41(work, rows):
    a41 = load_run(work, "A41", rows)
    y = np.array([r["label"] for r in rows])
    base = score_pair(y, a41.full, a41.normalized)
    try:
        c41 = load_run(work, "C41", rows)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        return dict(verdict="C41_FAIL", next_run="A73", A41=base, C41=None, error=str(exc))
    return compare_c41(base, score_pair(y, c41.full, c41.normalized), c41.updates)


def long_mask(work, rows):
    official = dataset(dev_artifact(work / "raw/train.json", shared_source=True),
                       dev_artifact(work / "split.json"), "dev")
    by_id = {r["id"]: r for r in official}
    if (len(by_id) != len(rows) or any(
            by_id[r["source_id"]]["label"] != r["label"] or by_id[r["source_id"]]["lang"] != r["target_lang"]
            for r in rows)):
        raise ValueError("官方长文本切片与审计 Dev 无法逐篇对齐")
    return np.array([len(by_id[r["source_id"]]["text"]) >= LONG_CHARS for r in rows])


def system_scores(y, full, normalized, clean, long, langs):
    predicted = full.argmax(1)
    return dict(score_pair(y, full, normalized),
                clean=f1_metrics(y[clean], predicted[clean]),
                long=f1_metrics(y[long], predicted[long]),
                languages={lang: f1_metrics(y[langs == lang], predicted[langs == lang]) for lang in LANGUAGES})


def final_gates(values):
    return dict(
        full_delta=values["full_delta"] >= Fraction(".00050"),
        clean_delta=values["clean_delta"] >= Fraction(".00050"),
        format_delta=values["format_delta"] >= 0,
        net_error_reduction=values["net_error_reduction"] >= 3,
        hlt_to_hwt_reduction=values["hlt_to_hwt_reduction"] >= 3,
        hwt_to_hlt_increase=values["hwt_to_hlt_increase"] <= 2,
        lgt_f1=values["lgt_f1"] >= Fraction(".99900"),
        long_delta=values["long_delta"] >= -Fraction(".002"),
        languages=all(values["languages"][lang] >= -Fraction(".0035") for lang in LANGUAGES),
        clean_bootstrap=values["clean_bootstrap"]["positive_draws"] * 10 >= DRAWS * 9,
    )


def compare_final(base, candidate, full_bootstrap, clean_bootstrap):
    def delta(slice_name):
        return exact_macro(candidate[slice_name]["confusion"]) - exact_macro(base[slice_name]["confusion"])

    base_errors, new_errors = base["full"]["errors"], candidate["full"]["errors"]
    hlt_reduction = base_errors["HLT->HWT"] - new_errors["HLT->HWT"]
    hwt_increase = new_errors["HWT->HLT"] - base_errors["HWT->HLT"]
    lang_deltas = {lang: exact_macro(candidate["languages"][lang]["confusion"])
                   - exact_macro(base["languages"][lang]["confusion"]) for lang in LANGUAGES}
    values = dict(full_delta=delta("full"), clean_delta=delta("clean"), format_delta=delta("format"),
                  net_error_reduction=hlt_reduction - hwt_increase, hlt_to_hwt_reduction=hlt_reduction,
                  hwt_to_hlt_increase=hwt_increase, lgt_f1=exact_f1(candidate["full"]["confusion"])[1],
                  long_delta=delta("long"), languages=lang_deltas, clean_bootstrap=clean_bootstrap)
    gates = final_gates(values)
    deltas = {k: float(v) if isinstance(v, Fraction) else v for k, v in values.items()}
    deltas["languages"] = {lang: float(value) for lang, value in lang_deltas.items()}
    return dict(gates=gates, passed=all(gates.values()), values=deltas, full_bootstrap=full_bootstrap)


def paired_bootstrap(rows, probabilities):
    from research.eval_ru_es_panel import confusion_bootstrap, macro_from_confusion

    counts = confusion_bootstrap(rows, probabilities, DRAWS, SEED)
    scores = macro_from_confusion(counts)
    result = {}
    for column, name in enumerate(probabilities):
        if name == "G0":
            continue
        delta = scores[:, column] - scores[:, 0]
        reference, candidate = counts[:, 0], counts[:, column]
        same = np.all(reference == candidate, axis=(1, 2))
        delta[same] = 0.
        # 等价混淆分数可能因求和顺序产生浮点残差。
        for i in np.flatnonzero(~same & (np.abs(delta) < 1e-14)):
            delta[i] = float(exact_macro(candidate[i]) - exact_macro(reference[i]))
        positive = int(np.count_nonzero(delta > 0))
        result[name] = dict(positive_draws=positive, p_delta_gt_zero=positive / DRAWS,
                            ci95=np.quantile(delta, [.025, .975]).tolist())
    return result


def choose_final(comparisons, scores):
    gs = comparisons.get("GS", {}).get("passed", False)
    gc = comparisons.get("GC", {}).get("passed", False)
    if gs and gc:
        difference = exact_macro(scores["GC"]["clean"]["confusion"]) - exact_macro(scores["GS"]["clean"]["confusion"])
        winner = "GC" if difference >= Fraction(".00035") else "GS"
    elif gs:
        winner = "GS"
    else:
        winner = "GC" if gc else "G0"
    if comparisons.get("GA", {}).get("passed", False):
        if (winner == "G0" or exact_macro(scores["GA"]["clean"]["confusion"])
                > exact_macro(scores[winner]["clean"]["confusion"])):
            return "GA"
    return winner


def candidate_gates(name, runs, y):
    alias = CHALLENGER_RUNS[name][-1]
    run = runs[alias]
    scores = score_pair(y, run.full, run.normalized)
    full = exact_macro(scores["full"]["confusion"])
    normalized = exact_macro(scores["format"]["confusion"])
    gates = dict(updates=type(run.updates) is int and run.updates == UPDATES,
                 full_floor=full >= Fraction(".980"), format_floor=normalized >= Fraction(".979"))
    report = dict(run=alias, updates=run.updates, **scores)
    if name in ("GS", "GA"):
        gates["lgt_floor"] = exact_f1(scores["full"]["confusion"])[1] >= Fraction(".998")
    if name in ("GC", "GA"):
        a41 = runs["A41"]
        c41 = runs["C41"]
        c41_scores = scores if name == "GA" else score_pair(y, c41.full, c41.normalized)
        first = compare_c41(score_pair(y, a41.full, a41.normalized), c41_scores, c41.updates)
        gates["c41"] = first["verdict"] == "C41_PASS"
        report["c41"] = first
    if name == "GC":
        report["c73_minus_a73"] = None
        if "A73" in runs:
            a73 = runs["A73"]
            if type(a73.updates) is int and a73.updates == UPDATES:
                score_a73 = f1_metrics(y, a73.full.argmax(1))
                second = full - exact_macro(score_a73["confusion"])
                gates["both_seeds"] = second >= 0 and (first["full_delta"] > 0 or second > 0)
                report["c73_minus_a73"] = float(second)
    return dict(report, gates=gates, passed=all(gates.values()))


def make_spec(members, winner, route_accepted):
    from track1.ensemble import ROUTE_FALLBACK, ROUTE_NORMALIZATION, validate_mix, validate_routing

    weights = RECIPES[winner]
    route = RECIPES["R"] if route_accepted else RECIPES["G0"]
    routed = winner != "fallback" and route != weights
    # 回退到 G0 时，补入缺失的 A41 或沿用配方顺序，保证 A41 先于 Q35 和 B 累加。
    order = [alias for alias in route if routed and alias not in weights] + list(weights)
    by_language = {lang: dict(weights=[route.get(alias, 0.) for alias in order])
                   for lang in ("ru", "es")} if routed else {}
    spec = dict(version=2, split_sha256=V1_SPLIT_SHA256, members=[members[alias] for alias in order],
                weights=[weights.get(alias, 0.) for alias in order], temperatures=[1.] * len(order),
                bias=[0., 0., 0.], routing=dict(tag_normalization=ROUTE_NORMALIZATION,
                                               fallback=ROUTE_FALLBACK, routes=by_language))
    validate_mix(spec["weights"], spec["temperatures"], len(order), spec["bias"])
    validate_routing(spec)
    return spec


def judge_final(work, rows, challengers, route_path, output):
    import torch
    import transformers

    from track1.ensemble import mix

    runs = {alias: load_run(work, alias, rows) for alias in RECIPES["fallback"]}
    fallback = make_spec({alias: run.member for alias, run in runs.items()}, "fallback", False)
    write(output / "fallback_spec.json", fallback)
    runs["A41"] = load_run(work, "A41", rows)
    y = np.array([r["label"] for r in rows])
    clean = np.array([r["clean"] for r in rows])
    long = long_mask(work, rows)
    langs = np.array([r["target_lang"] for r in rows])
    required = CHALLENGER_RUNS
    if challengers is None:
        challengers = [name for name, aliases in required.items()
                       if all(dev_artifact(run_folder(work, alias) / "metrics.json").is_file() for alias in aliases)]
    aliases = set().union(*(required[name] for name in challengers))
    if "GC" in challengers and dev_artifact(run_folder(work, "A73") / "metrics.json").is_file():
        aliases.add("A73")
    rejected = {}
    for alias in sorted(aliases):
        try:
            runs[alias] = load_run(work, alias, rows)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            rejected[alias] = str(exc)
    recipe_names = ["G0", *(name for name in challengers if all(alias in runs for alias in required[name]))]
    probabilities, scores = {}, {}
    for name in recipe_names:
        weights = RECIPES[name]
        full, normalized = (mix([getattr(runs[alias], kind) for alias in weights], weights.values(), [1.] * len(weights))
                            for kind in ("full", "normalized"))
        probabilities[name] = full
        scores[name] = system_scores(y, full, normalized, clean, long, langs)

    full_boot = paired_bootstrap(rows, probabilities) if len(probabilities) > 1 else {}
    clean_boot = paired_bootstrap([r for r in rows if r["clean"]],
                                  {name: probs[clean] for name, probs in probabilities.items()}) if full_boot else {}
    comparisons = {}
    for name in challengers:
        if name not in probabilities:
            comparisons[name] = dict(passed=False, rejected_runs={alias: rejected[alias]
                                                                   for alias in required[name] if alias in rejected})
            continue
        result = compare_final(scores["G0"], scores[name], full_boot[name], clean_boot[name])
        admission = candidate_gates(name, runs, y)
        comparisons[name] = dict(result, admission=admission, passed=result["passed"] and admission["passed"])
    winner = choose_final(comparisons, scores)
    verdict = route_verdict(route_path)
    accepted = verdict == "ACCEPT"
    manifests = {alias: run.member for alias, run in runs.items()}
    final_spec = make_spec(manifests, winner, accepted)
    decision = dict(selection_closed=True, refit=False, blind_used=False, temperature=1., class_bias=[0, 0, 0],
                    experiment_deadline_cst=FREEZE_DEADLINE, selected=winner, weights=RECIPES[winner],
                    route_decision=verdict, ru_es="R" if accepted else "G0",
                    environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                     transformers=transformers.__version__),
                    full_rows=FULL_ROWS, clean_rows=CLEAN_ROWS, long_min_chars=LONG_CHARS,
                    bootstrap=dict(draws=DRAWS, seed=SEED, full_clusters=FULL_CLUSTERS, clean_clusters=CLEAN_CLUSTERS),
                    scores=scores, comparisons=comparisons, members=manifests, rejected_runs=rejected)
    write(output / "final_spec.json", final_spec)
    write(output / "decision.json", decision)
    return decision


def preflight_options(output):
    def cases(filename):
        path = output / filename
        if not path.is_file():
            return []
        return read(dev_artifact(path))["results"]

    train = next((r for r in cases("q4_train.json") if r["micro_batch"] == 4), {})
    evaluate = next((r for r in cases("q4_eval.json") if r["eval_batch"] == 8), {})
    # 完全相同的概率也保证在本次压测样本上的任意固定融合标签相同。
    eval_ok = all(parity_result.get("probabilities_identical") is True for parity_result in (
        evaluate.get("parity_vs_batch_1", {}), evaluate.get("reversed_order", {}),
        evaluate.get("resident_score", {}).get("parity_vs_batch_1", {})))
    return (4 if train.get("promotion_status") == "PASS" else 1, 8 if eval_ok else 1)


def q4_execution(work, alias):
    """先核对预期 run ID，再为后续训练和恢复锁定相同的微批配方。"""
    from types import SimpleNamespace

    import torch

    from track1.data import DIGEST
    from track1.experiment import run_config
    from track1.network import MODELS

    split_hash = digest(dev_artifact(work / "split.json"))
    if split_hash != V1_SPLIT_SHA256 or digest(dev_artifact(work / "raw/train.json", shared_source=True)) != DIGEST:
        raise ValueError("官方源或 split 指纹不符，停止启动 Q4")
    seed = 41 if alias == "C41" else 73
    cli = SimpleNamespace(tokens=1536, layout="contiguous", epochs=1, batch=1, accum=8, lr=.0001, save_steps=100,
                          lora_rank=16, edit_target="multiscale", grad_checkpointing=True,
                          warmup_ratio=0. if alias == "A73" else .06,
                          lr_schedule="constant" if alias == "A73" else "cosine")
    cfg = run_config("qwen4-35b-fp8-B", seed, dict(split=split_hash, quantized=True), cli, MODELS)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    expected = f"{cfg['candidate']}-{seed}-{key}"
    if expected != RUNS[alias]:
        raise ValueError(f"Q4 实际配置生成 {expected}，预期 {RUNS[alias]}")

    output = work / "48h"
    receipt = dev_artifact(output / "q4_execution.json")
    folder = run_folder(work, alias)
    resume, config = (dev_artifact(folder / name) for name in ("resume.pt", "config.json"))
    if receipt.is_file():
        recorded = read(receipt)
        micro, evaluate = recorded["micro_batch"], recorded["eval_batch"]
        if (recorded["split_sha256"] != split_hash or recorded["source_sha256"] != DIGEST
                or micro not in (1, 4) or evaluate not in (1, 8)):
            raise ValueError("Q4 恢复记录与当前数据或执行配方不一致")
    elif any(dev_artifact(run_folder(work, run) / "resume.pt").exists() for run in ("C41", "A73", "C73")):
        raise ValueError("已有 Q4 断点，缺少原始执行配方记录")
    else:
        micro, evaluate = preflight_options(output)
        write(receipt, dict(split_sha256=split_hash, source_sha256=DIGEST, micro_batch=micro, eval_batch=evaluate))
    if config.exists() and read(config) != cfg:
        raise ValueError(f"{config} 与预期训练配置不一致")
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        updates = state["updates"]
        if not config.is_file() or type(updates) is not int or not 0 <= updates <= UPDATES:
            raise ValueError(f"{resume} 的配置或更新数不一致")
    print(micro, evaluate)


SCRIPT_COMMON = r"""
#!/usr/bin/env bash
set -Eeuo pipefail
export TZ=Asia/Shanghai
export PYTHONUNBUFFERED=1
export HF_HOME=/home/gruppakrovi/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
if compgen -G "$HF_HOME/models--*" >/dev/null; then export HF_HUB_CACHE="$HF_HOME"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$HF_HOME/triton"

# 在仓库根目录用 nohup 启动，使用已安装 CUDA 依赖的 Python。
python_bin="${PYTHON_BIN:-python}"
queue="$work/48h"
mkdir -p "$queue/lolo" "$queue/environment"

run_until() {
    local deadline_cst="$1"
    shift
    local seconds_left
    seconds_left=$(( $(date -d "$deadline_cst" +%s) - $(date +%s) ))
    if (( seconds_left <= 0 )); then return 124; fi
    timeout --signal=TERM --kill-after=60s "${seconds_left}s" "$@"
}

run_report() {
    local deadline="$1" destination="$2"
    shift 2
    if run_until "$deadline" "$@" >"$destination.part"; then
        mv -f -- "$destination.part" "$destination"
    else
        local status=$?
        rm -f -- "$destination.part"
        return "$status"
    fi
}

lolo_ready() {
    [[ -f research/fit_native_lolo.py ]] &&
        "$python_bin" -c 'from research.lolo_routing import evaluate_48h' >/dev/null 2>&1
}

run_lolo() {
    local deadline="$1" language="$2" model="$3" micro="$4"
    run_until "$deadline" "$python_bin" -m research.fit_native_lolo --work "$work" \
        --holdout-lang "$language" --model "$model" --micro-batch "$micro" --eval-batch 1
}

route_value() {
    "$python_bin" -c 'import json, sys; r = json.load(open(sys.argv[1])); print(r.get("decision", r.get("verdict", "")))' "$1"
}

try_final() {
    local deadline="$1" route="$2"
    shift 2
    if [[ -n "$route" ]]; then
        [[ -s "$route" ]] || return 0
        set -- --route-decision "$route"
    fi
    if [[ -s "$queue/h100_branch_done" && ! -s "$queue/decision.json" ]]; then
        if ! run_until "$deadline" flock -n "$queue/final.lock" \
                "$python_bin" -m research.h100_48h_queue judge-final --work "$work" \
                "$@"; then
            echo "最终选型等待完整权重及 Dev 归档"
        fi
    fi
}
"""


H100_SHUTDOWN = r"""
trap '
    status=$?
    trap - EXIT
    echo "$(date -Is) H100 队列结束，退出码 ${status}，立即 STOP" || true
    if (( EUID == 0 )); then
        systemctl poweroff || poweroff || exit 1
    else
        sudo -n systemctl poweroff || sudo -n poweroff || exit 1
    fi
    exit "$status"
' EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
"""


H100_SCRIPT = r"""
# 外部控制机在开机前为已核实的 Spot 实例配置绝对 STOP 时间。
# gcloud compute instances set-scheduling aigc-h100-spot --zone=us-central1-a \
#   --termination-time=2026-12-15T07:10:00Z --instance-termination-action=STOP
exec 9>"$queue/h100.lock"
flock -n 9 || {
    status=$?
    if (( status == 1 )); then
        # 已有队列持有锁时，由持锁进程负责停机。
        trap - EXIT
        exit 0
    fi
    exit "$status"
}
trap '' HUP
exec </dev/null >>"$queue/h100_queue.log" 2>&1
hard_stop='2026-12-15 15:10:00'

c41_deadline='2026-12-14 03:30:00'
pt_deadline='2026-12-14 09:00:00'
branch_deadline='2026-12-14 15:30:00'
preflight='2026-12-13 21:00:00'

before() { (( $(date +%s) < $(date -d "$1" +%s) )); }
benchmark() {
    local report="$1" run="$2"
    shift 2
    run_report "$preflight" "$queue/$report.json" "$python_bin" -m research.benchmark_h100_q4 \
        "$@" --work "$work" --run-dir "$work/runs/$run" --local-files-only ||
        echo "压测截止或失败：$report"
}

if before '2026-12-13 20:00:00' || ! before "$hard_stop"; then
    echo "当前不在 H100 运行窗口"
    exit 0
fi

if before "$preflight"; then
    run_report "$preflight" "$queue/environment/h100_kernels.json" "$python_bin" -c \
        'import json, torch, peft; from track1.network import qwen4_text_model; from research.benchmark_h100_q4 import kernel_availability; print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), model=qwen4_text_model().__name__, peft=peft.__version__, kernels=kernel_availability())))'
    run_until "$preflight" "$python_bin" -m research.h100_48h_queue verify-weights --work "$work" \
        --check-prefixes A41
    run_until "$preflight" "$python_bin" -m research.h100_48h_queue verify-weights --work "$work" \
        --check-prefixes Q35 B || echo "Q35/B 权重待恢复"
    benchmark q4_eval "$a41" eval-batch --eval-batch 1 4 8
    benchmark q4_train "$a41" train-mb --micro-batch 4 8
    benchmark b_eval "$bge" eval-batch --eval-batch 1 16 32
    benchmark b_train "$bge" train-mb --micro-batch 8
    benchmark b_train_no_checkpoint "$bge" train-mb --micro-batch 8 --no-grad-checkpointing
    benchmark q35_eval "$q35" eval-batch --eval-batch 1 16 32
    benchmark q35_train "$q35" train-mb --micro-batch 4 8
fi

q4_args=(--models qwen4-35b-fp8-B --tokens 1536 --layout contiguous --epochs 1
         --batch 1 --accum 8 --lr 0.0001 --lora-rank 16 --edit-target multiscale
         --grad-checkpointing --save-steps 100)
run_q4() {
    local deadline="$1" alias="$2" expected="$3" seed="$4" warmup="$5" schedule="$6"
    local execution micro eval_batch
    if [[ -s "$work/runs/$expected/metrics.json" ]]; then
        run_until "$deadline" "$python_bin" -m research.h100_48h_queue verify-weights --work "$work" "$alias"
        return
    fi
    execution=$(run_until "$deadline" "$python_bin" -c \
        'import sys; from pathlib import Path; from research.h100_48h_queue import q4_execution; q4_execution(Path(sys.argv[1]), sys.argv[2])' \
        "$work" "$alias") || return
    read -r micro eval_batch <<<"$execution" || return
    run_until "$deadline" "$python_bin" -m track1 run --work "$work" "${q4_args[@]}" \
        --micro-batch "$micro" --eval-batch "$eval_batch" --seeds "$seed" \
        --warmup-ratio "$warmup" --lr-schedule "$schedule" || return
    [[ -s "$work/runs/$expected/metrics.json" ]] || { echo "缺少预期运行 $expected"; return 1; }
}

if before "$c41_deadline"; then
    run_q4 "$c41_deadline" C41 "$c41" 41 0.06 cosine || echo "C41 已到截止或未能完成"
fi
if [[ ! -s "$queue/c41_decision.json" ]]; then
    judge_deadline="$hard_stop"
    if before "$branch_deadline"; then judge_deadline="$branch_deadline"; fi
    run_report "$judge_deadline" "$queue/c41_decision.json" "$python_bin" -m research.h100_48h_queue \
        judge-c41 --work "$work"
fi

if before "$pt_deadline" && lolo_ready; then
    run_until "$pt_deadline" "$python_bin" -m research.lolo_routing prepare-lolo --work "$work" --holdout-lang pt &&
        run_lolo "$pt_deadline" pt Q4 1 || echo "葡语 Q4 未完成"
fi
if [[ -s "$queue/c41_decision.json" && ! -s "$queue/h100_branch_done" ]]; then
    next=$("$python_bin" -c 'import json, sys; print(json.load(open(sys.argv[1]))["next_run"])' "$queue/c41_decision.json")
    branch_status=0
    if before "$branch_deadline"; then
        case "$next" in
            C73) run_q4 "$branch_deadline" C73 "$c73" 73 0.06 cosine || branch_status=$? ;;
            A73) run_q4 "$branch_deadline" A73 "$a73" 73 0 constant || branch_status=$? ;;
            *) echo "无效 C41 分支：$next"; exit 1 ;;
        esac
    fi
    if (( branch_status == 0 || branch_status == 124 )) || ! before "$branch_deadline"; then
        printf '%s\n' "$next" >"$queue/h100_branch_done.part"
        mv -f -- "$queue/h100_branch_done.part" "$queue/h100_branch_done"
    else
        echo "$next 未完成，保留恢复断点，退出码 $branch_status"
    fi
fi

pt_decision="$queue/lolo/pt_decision.json"
route="$queue/lolo/route_decision.json"
if [[ -s "$pt_decision" ]] && [[ $(route_value "$pt_decision") == PROCEED_AR ]] && lolo_ready; then
    ar_deadline='2026-12-14 22:10:00'
    if before "$ar_deadline"; then
        run_until "$ar_deadline" "$python_bin" -m research.lolo_routing prepare-lolo --work "$work" --holdout-lang ar &&
            run_lolo "$ar_deadline" ar Q4 1 || echo "阿语 Q4 未完成"
    fi
    if [[ -s "$queue/lolo/ar/Q4/dev.json" && -s "$queue/lolo/ar/Q35/dev.json" && -s "$queue/lolo/ar/B/dev.json" ]]; then
        run_report "$hard_stop" "$route" "$python_bin" -m research.lolo_routing evaluate-48h --work "$work" \
            --stage full || echo "双语准入未完成"
    fi
elif [[ -s "$pt_decision" ]] && [[ $(route_value "$pt_decision") == REJECT_ABORT_AR ]]; then
    route="$pt_decision"
elif ! lolo_ready; then
    route=""
fi
if before "$hard_stop"; then try_final "$hard_stop" "$route"; fi
# 没有已满足前置条件的任务时，立即触发 EXIT 停机。
"""


DORM_SCRIPT = r"""
exec 9>"$queue/dorm.lock"
flock -n 9 || exit 0
trap '' HUP
exec </dev/null >>"$queue/dorm_queue.log" 2>&1

wait_slot() {
    local seconds
    seconds=$(( $(date -d "$1" +%s) - $(date +%s) ))
    if (( seconds > 0 )); then sleep "$seconds"; fi
}

check_dorm_cuda() {
    local check_at="$1" curfew="$2" processes pid args gpu_pids found=0
    wait_slot "$check_at"
    if (( $(date +%s) >= $(date -d "$curfew" +%s) )); then return 0; fi
    echo "$(date -Is) 23:25 CUDA 检查"
    # WSL 的 nvidia-smi 可能不列出 CUDA 进程，同时核对本用户的项目命令行。
    if processes=$(ps -ww -u "$EUID" -o pid=,args=); then
        while read -r pid args; do
            [[ "$pid" =~ ^[1-9][0-9]*$ && "$args " == *" --work $work "* ]] || continue
            [[ "$work" == /* || /proc/$pid/cwd -ef . ]] || continue
            case " $args " in
                *" -m research.fit_native_lolo "*|*" -m research.benchmark_h100_q4 "*|*" -m track1 run "*) ;;
                *) continue ;;
            esac
            found=1
            if kill -KILL "$pid"; then
                echo "已向残留项目 CUDA 进程 PID=$pid 发送 KILL"
            else
                echo "向残留项目 CUDA 进程 PID=$pid 发送 KILL 失败"
            fi
        done <<< "$processes"
        if (( ! found )); then echo "未发现残留项目 CUDA 进程"; fi
    else
        echo "无法检查项目进程，ps 查询失败"
    fi
    if gpu_pids=$(timeout --kill-after=2s 10s nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits); then
        gpu_pids=${gpu_pids:-无}
        echo "nvidia-smi CUDA PID：${gpu_pids//$'\n'/, }"
    else
        echo "nvidia-smi CUDA PID 查询失败"
    fi
}

if ! lolo_ready; then
    echo "缺少已验收的原生 LOLO 入口，结束宿舍队列"
    try_final '2026-12-15 15:26:00' ""
    exit 0
fi
pt_decision="$queue/lolo/pt_decision.json"
route="$queue/lolo/route_decision.json"
pt_end='2026-12-14 16:40:00'
bge_micro="$queue/lolo/bge_micro_batch"
if [[ ! -s "$bge_micro" ]]; then
    # 当晚已存在的恢复断点沿用原 manifest 中的微批。
    pt_manifest="$queue/lolo/pt/B/manifest.json"
    if [[ -s "$pt_manifest" ]]; then
        "$python_bin" -c 'import json, sys; print(json.load(open(sys.argv[1]))["cli"]["micro_batch"])' \
            "$pt_manifest" >"$bge_micro"
    else
        report="$queue/dorm_b_train.json"
        if run_report '2026-12-13 20:10:00' "$report" "$python_bin" -m research.benchmark_h100_q4 train-mb \
                --work "$work" --run-dir "$work/runs/$bge" --micro-batch 4 --timed-updates 3 --local-files-only; then
            "$python_bin" -c 'import json, sys; r = json.load(open(sys.argv[1]))["results"][0]; print(4 if r.get("max_length_stress", {}).get("status") == "PASS" else 1)' \
                "$report" >"$bge_micro"
        else
            echo 1 >"$bge_micro"
        fi
    fi
fi
read -r micro <"$bge_micro"
[[ "$micro" == 1 || "$micro" == 4 ]]

if [[ ! -s "$pt_decision" ]]; then
    wait_slot '2026-12-13 20:00:00'
    run_until "$pt_end" "$python_bin" -m research.lolo_routing prepare-lolo --work "$work" --holdout-lang pt ||
        echo "葡语索引准备失败或截止"
    if [[ ! -s "$queue/lolo/pt/B/dev.json" ]]; then
        run_lolo '2026-12-13 23:20:00' pt B "$micro" || echo "BGE 葡语进入休整窗口"
    fi
    check_dorm_cuda '2026-12-13 23:25:00' '2026-12-13 23:30:00'
    if [[ ! -s "$queue/lolo/pt/B/dev.json" ]]; then
        wait_slot '2026-12-14 08:30:00'
        run_lolo '2026-12-14 09:10:00' pt B "$micro" || echo "BGE 葡语未完成"
    fi
    if [[ ! -s "$queue/lolo/pt/Q35/dev.json" ]]; then
        wait_slot '2026-12-14 09:10:00'
        run_lolo "$pt_end" pt Q35 1 || echo "Q35 葡语未完成"
    fi
    run_report '2026-12-14 16:45:00' "$pt_decision" "$python_bin" -m research.lolo_routing evaluate-48h \
        --work "$work" --stage pt-only || exit 1
fi

if [[ $(route_value "$pt_decision") == PROCEED_AR ]]; then
    ar_end='2026-12-15 13:20:00'
    run_until "$ar_end" "$python_bin" -m research.lolo_routing prepare-lolo --work "$work" --holdout-lang ar ||
        echo "阿语索引准备失败或截止"
    if [[ ! -s "$queue/lolo/ar/B/dev.json" ]]; then
        run_lolo '2026-12-14 23:20:00' ar B "$micro" || echo "BGE 阿语待恢复"
    fi
    if [[ -s "$queue/lolo/ar/B/dev.json" && ! -s "$queue/lolo/ar/Q35/dev.json" ]]; then
        run_lolo '2026-12-14 23:20:00' ar Q35 1 || echo "Q35 阿语待恢复"
    fi
    check_dorm_cuda '2026-12-14 23:25:00' '2026-12-14 23:30:00'
    if [[ ! -s "$queue/lolo/ar/B/dev.json" || ! -s "$queue/lolo/ar/Q35/dev.json" ]]; then
        wait_slot '2026-12-15 08:30:00'
        if [[ ! -s "$queue/lolo/ar/B/dev.json" ]]; then run_lolo "$ar_end" ar B "$micro" || true; fi
        if [[ ! -s "$queue/lolo/ar/Q35/dev.json" ]]; then run_lolo "$ar_end" ar Q35 1 || true; fi
    fi
    run_report '2026-12-15 15:10:00' "$route" "$python_bin" -m research.lolo_routing evaluate-48h \
        --work "$work" --stage full || exit 1
else
    route="$pt_decision"
fi
try_final '2026-12-15 15:26:00' "$route"
"""


def emit_scripts(work, output):
    header = SCRIPT_COMMON.strip().splitlines()
    header.insert(2, f"work={shlex.quote(os.fspath(work))}")
    for variable, alias in (("a41", "A41"), ("a73", "A73"), ("c41", "C41"), ("c73", "C73"),
                            ("bge", "B"), ("q35", "Q35")):
        header.append(f"{variable}={shlex.quote(RUNS[alias])}")
    paths = []
    for name, startup, body in (("run_h100_queue.sh", (H100_SHUTDOWN.strip(),), H100_SCRIPT),
                                ("run_dorm_queue.sh", (), DORM_SCRIPT)):
        path = output / name

        def save(tmp):
            tmp.write_text("\n".join((*header[:2], *startup, *header[2:], body)), encoding="utf-8")
            tmp.chmod(0o755)

        atomic(path, save)
        paths.append(str(path))
    return dict(scripts=paths)


def route_verdict(path):
    if path is None:
        return None
    report = read(dev_artifact(path))
    verdict = report.get("verdict", report.get("decision"))
    if not isinstance(verdict, str) or report.get("decision", verdict) != verdict:
        raise ValueError(f"{path} 缺少一致的路由判定")
    return verdict


def verify_command(work, names, check_prefixes, prefix):
    results = []
    for name in names:
        folder = run_folder(work, name)
        alias = next((key for key, value in RUNS.items() if value == folder.name), None)
        _, hashes = verify_run(folder, prefix if prefix is not None else PREFIXES.get(alias) if check_prefixes else None)
        results.append(dict(run=folder.name, **hashes))
    return dict(verdict="PASS", runs=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify-weights", help="校验权重、配置和两份 Dev 概率的 SHA-256")
    verify.add_argument("runs", nargs="*", help="一个或多个 run 名称或别名，默认检查 Q4、Q35、B、Q3")
    verify.add_argument("--check-prefixes", action="store_true", help="同时校验已知原始模型的权重指纹前缀")
    verify.add_argument("--expect-prefix", help="为单个 run 指定预期权重指纹前缀")
    c41 = commands.add_parser("judge-c41", help="在同一 Dev 面板判定 C73 或 A73")
    c41.add_argument("--output", type=Path, help="同时以原子写入保存判定")
    final = commands.add_parser("judge-final", help="比较固定融合并生成冻结方案")
    final.add_argument("--challenger", "--challengers", choices=tuple(CHALLENGER_RUNS), action="append",
                       help="指定挑战者，可重复；默认发现已完成的候选")
    final.add_argument("--route-decision", type=Path)
    emit = commands.add_parser("emit-scripts", help="写出 H100 和宿舍 GPU 的限时队列")
    for command in commands.choices.values():
        command.add_argument("--work", type=Path, default=Path("work"))
    for command in (c41, final):
        command.add_argument("--dev-archive", type=Path, help="Wave 5 已审计 Dev 面板归档")
    args = parser.parse_args(argv)
    try:
        if args.command == "verify-weights":
            names = args.runs or ("A41", "Q35", "B", "Q3")
            if args.expect_prefix is not None and len(names) != 1:
                raise ValueError("--expect-prefix 需要且仅接受一个 run")
            report = verify_command(args.work, names, args.check_prefixes, args.expect_prefix)
        elif args.command == "emit-scripts":
            report = emit_scripts(args.work, args.work / "48h")
        else:
            rows = load_panel(args.work, args.dev_archive or args.work / "wave5_replay_summary.json")
            if args.command == "judge-final":
                challengers = list(dict.fromkeys(args.challenger)) if args.challenger else None
                report = judge_final(args.work, rows, challengers, args.route_decision, args.work / "48h")
            else:
                report = judge_c41(args.work, rows)
                if args.output is not None:
                    write(args.output, report)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

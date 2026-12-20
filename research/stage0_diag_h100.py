"""给冻结成员做单篇 H100 诊断，并在本地重放四组已登记的融合预测。"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import time
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research import phase_infer_h100 as phase
from research.track1_triplet_pilot import language_bucket
from track1.data import atomic, digest, read, write

ALIASES = ("A41", "C41", "Q35", "B")
MODEL_PATTERNS = (r"qwen4-.+-fp8", r"qwen4-.+-fp8", r"qwen3\.5-4b(?:-.+)?", r"bge-m3")
TAGS = frozenset(("ar", "de", "en", "es", "fr", "pt", "ru", "zh"))
ROUTED = ("ru", "es")
GA = [.25] * 4
U = [1 / 3, 1 / 3, 1 / 3, 0.]
TEMPERATURES = [1] * 4
BIAS = [0] * 3
CANDIDATES = ("replay_v1", "candidate_U", "candidate_headtail_GA", "candidate_U_headtail")


def frozen_members(lock):
    members = lock["members"]
    if len(members) != len(ALIASES):
        raise ValueError("Stage 0 需要四个冻结成员，顺序为 A41、C41、Q35、B")
    for alias, pattern, member in zip(ALIASES, MODEL_PATTERNS, members, strict=True):
        model = member.get("model")
        if not isinstance(model, str) or not re.fullmatch(pattern, model.rsplit("/", 1)[-1].casefold()):
            raise ValueError(f"冻结成员 {alias} 的模型不匹配：{model!r}")
    return list(zip(ALIASES, members, strict=True))


def detect_lang_thirds(text, lang=None):
    tag = lang.strip().casefold() if isinstance(lang, str) else ""
    if tag in TAGS:
        return tag, "tag"
    n = len(text)
    if n < 3:
        return "unknown", "short"
    first, second = n // 3, 2 * n // 3
    b1, b2, b3 = (language_bucket(part) for part in (text[:first], text[first:second], text[second:]))
    if b1 == b2 == b3 and b1 in ROUTED:
        return b1, "thirds_unanimous"
    return (b1 if b1 == b2 == b3 else "mixed"), "fallback_GA"


def score_members(work, input_path, out_dir, *, eval_batch=1, skip_runtime_check=False):
    if type(eval_batch) is not int or eval_batch != 1:
        raise ValueError("Stage 0 的 --eval-batch 必须为 1")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch

    from track1.network import DECODERS, Detector, batch, tokenizer
    from track1.train import amp, restore

    work = phase.checked_path(work)
    if not skip_runtime_check:
        phase.preflight_freeze(work, runtime=True)
    lock = phase.load_json(work / "freeze.json")
    members = frozen_members(lock)
    rows = phase.input_rows(input_path)
    device = torch.device("cpu" if skip_runtime_check else lock["device"])

    for alias, member in members:
        folder = work / phase.run_path(member["run"])
        cfg = read(phase.checked_path(folder / "config.json"))
        if cfg.get("layout") != "contiguous":
            raise ValueError(f"{alias} 的冻结配置需使用 contiguous 布局")
        tok = tokenizer(cfg, local_files_only=True)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        # 与 track1.network.windows 的 contiguous 分支使用相同的 token 预算。
        start_token = [] if cfg["family"] in DECODERS else [
            tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id]
        end_token = [tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id]
        room = cfg["tokens"] - len(start_token) - len(end_token)
        if room < 1:
            raise ValueError(f"{alias} 的每窗 token 上限太小")
        path = phase.receipt_path(Path(out_dir) / f"{alias}.jsonl", input_path, work / "freeze.json")
        model = Detector(cfg, device, local_files_only=True)
        try:
            weights = phase.checked_path(folder / "best.pt")
            restore(model, torch.load(weights, map_location="cpu", weights_only=True))
            model.eval()

            def forward(tokens):
                inputs = batch([{"tokens": [tokens]}], pad, device)
                with amp(device):
                    logits, _, _ = model(*inputs)
                logits = logits.float()
                if logits.shape != (1, 3):
                    raise ValueError(f"{alias} 的模型输出须为一篇、三类")
                probs = logits.softmax(-1)
                scores = torch.stack((logits, probs))[:, 0].tolist()
                if not all(math.isfinite(x) for values in scores for x in values):
                    raise ValueError(f"{alias} 的模型输出须为三类有限分数")
                return scores

            def save(tmp):
                started = time.monotonic()
                with tmp.open("w", encoding="utf-8") as file, torch.inference_mode():
                    for i, row in enumerate(rows, 1):
                        ids = tok(row["text"], add_special_tokens=False, verbose=False)["input_ids"]
                        truncated = len(ids) > room
                        logits, probs = forward(start_token + ids[:room] + end_token)
                        suffix_logits, suffix_probs = (forward(start_token + ids[-room:] + end_token)
                                                        if truncated else (None, None))
                        record = dict(id=row["id"], token_len=len(ids), room=room, truncated=truncated,
                                      logits=logits, probs=probs, suffix_logits=suffix_logits,
                                      suffix_probs=suffix_probs)
                        file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                        if i % 500 == 0 or i == len(rows):
                            elapsed = max(time.monotonic() - started, .001)
                            print(f"{alias} {i}/{len(rows)} 篇，{elapsed:.1f}s，{i / elapsed:.2f} 篇/秒", flush=True)

            atomic(path, save)
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return dict(n=len(rows), members=list(ALIASES))


def probability_vector(value):
    return (isinstance(value, list) and len(value) == 3
            and all(type(x) in (int, float) and 0.0 <= x <= 1.0 for x in value)
            and abs(sum(value) - 1.0) <= 1e-3)


def read_scores(path, rows):
    scores = []
    with phase.checked_path(path).open(encoding="utf-8") as file:
        for i, (row, line) in enumerate(zip_longest(rows, file), 1):
            if row is None or line is None:
                raise ValueError(f"{path.name} 必须有且仅有 {len(rows)} 行")
            try:
                score = json.loads(line, parse_constant=phase.reject_constant, object_pairs_hook=phase.unique_keys)
            except ValueError as exc:
                raise ValueError(f"{path.name} 第 {i} 行 JSON 无效：{exc}") from exc
            if (not isinstance(score, dict) or type(score.get("id")) is not type(row["id"])
                    or score["id"] != row["id"]):
                raise ValueError(f"{path.name} 第 {i} 行 id 类型或顺序不一致")
            length, room, truncated = (score.get(k) for k in ("token_len", "room", "truncated"))
            if (type(length) is not int or length < 0 or type(room) is not int or room < 1
                    or type(truncated) is not bool or truncated != (length > room)):
                raise ValueError(f"{path.name} 第 {i} 行的 token 长度或截断标记无效")
            if not probability_vector(score.get("probs")):
                raise ValueError(f"{path.name} 第 {i} 行的 probs 须含三个 [0, 1] 内的概率，且总和与 1 的差不超过 0.001")
            if truncated and not probability_vector(score.get("suffix_probs")):
                raise ValueError(f"{path.name} 第 {i} 行截断后的 suffix_probs 须含三个 [0, 1] 内的概率，且总和与 1 的差不超过 0.001")
            scores.append(score)
    return scores


def token_stats(scores):
    lengths = sorted(score["token_len"] for score in scores)
    percentiles = {}
    for p in (50, 75, 90, 95):
        index, rest = divmod((len(lengths) - 1) * p, 100)
        percentiles[f"p{p}"] = lengths[index] + rest / 100 * (lengths[min(index + 1, len(lengths) - 1)] - lengths[index])
    truncated = sum(score["truncated"] for score in scores)
    return dict(percentiles, max=lengths[-1], truncated_count=truncated, truncated_share=truncated / len(scores),
                over_3071_count=sum(length > 3071 for length in lengths))


def baseline_mismatches(predictions, baseline):
    if not isinstance(baseline, list):
        raise ValueError("V1 基线须为 JSON 数组")
    return sum(
        expected is None or not isinstance(actual, dict) or actual.keys() != expected.keys()
        or type(actual["id"]) is not type(expected["id"]) or type(actual["label"]) is not int
        or actual != expected
        for expected, actual in zip_longest(predictions, baseline)
    )


def write_submission_zip(path, prediction):
    def save(tmp):
        with ZipFile(tmp, "w") as archive:
            archive.writestr(ZipInfo("prediction.json"), prediction.read_bytes(), compress_type=ZIP_DEFLATED)

    atomic(path, save)


def combine_scores(input_path, scores_dir, freeze, out_dir, *, baseline=None):
    from track1.ensemble import language_route, mix

    report = {}
    rows = phase.input_rows(input_path, report)
    lock = phase.load_json(freeze)
    spec = lock["ensemble"]
    global_weights = spec["weights"]
    replay_routes = spec.get("routing", {}).get("routes")
    members = frozen_members(lock)
    score_paths = {alias: Path(scores_dir) / f"{alias}.jsonl" for alias, _ in members}
    scores = {alias: read_scores(path, rows) for alias, path in score_paths.items()}
    routes = Counter()
    route_counts = Counter({"ru": 0, "es": 0, "GA": 0})
    groups = {s: [] for s in ("all", "routed_ru", "routed_es", "other_GA", "truncated", "short")}
    member_labels = []
    predictions = {name: [] for name in CANDIDATES}

    for i, row in enumerate(rows):
        lang, reason = detect_lang_thirds(row["text"], row.get("lang"))
        routes[lang, reason] += 1
        route_counts[lang if lang in ROUTED else "GA"] += 1
        doc_scores = [scores[name][i] for name in ALIASES]
        groups["all"].append(i)
        groups[f"routed_{lang}" if lang in ROUTED else "other_GA"].append(i)
        groups["truncated" if any(s["truncated"] for s in doc_scores) else "short"].append(i)

        prefix = [s["probs"] for s in doc_scores]
        headtail = [[.5 * p + .5 * q for p, q in zip(s["probs"], s["suffix_probs"], strict=True)]
                    if s["truncated"] else s["probs"] for s in doc_scores]
        member_labels.append([max(range(3), key=p.__getitem__) for p in prefix])
        route = language_route(replay_routes, row.get("lang")) if replay_routes is not None else None
        replay_weights = global_weights if route is None else route["weights"]
        weights = U if lang in ROUTED else GA
        configs = ((prefix, replay_weights, spec["temperatures"], spec.get("bias")),
                   (prefix, weights, TEMPERATURES, BIAS), (headtail, GA, TEMPERATURES, BIAS),
                   (headtail, weights, TEMPERATURES, BIAS))
        for name, (probs, blend, temperatures, bias) in zip(CANDIDATES, configs, strict=True):
            label = int(mix([[p] for p in probs], blend, temperatures, bias)[0].argmax())
            predictions[name].append(dict(id=row["id"], label=label))

    replay = predictions["replay_v1"]
    if baseline is not None:
        mismatches = baseline_mismatches(replay, phase.load_json(baseline))
        if mismatches:
            raise ValueError(f"V1 回放与基线不一致：{mismatches} 行不同（输入 {len(rows)} 行）")

    pair_indices = tuple(combinations(range(len(ALIASES)), 2))
    disagreement = {
        group: dict(n=len(indices), rates={
            f"{ALIASES[a]}/{ALIASES[b]}": (sum(member_labels[i][a] != member_labels[i][b] for i in indices)
                                           / len(indices) if indices else None)
            for a, b in pair_indices})
        for group, indices in groups.items()
    }
    candidates = {}
    sources = (input_path, freeze, baseline, *score_paths.values())
    prediction_paths = {name: phase.receipt_path(Path(out_dir) / f"{name}.json", *sources) for name in CANDIDATES}
    zip_paths = {name: phase.receipt_path(Path(out_dir) / f"{name}.zip", *sources) for name in CANDIDATES}
    summary_path = phase.receipt_path(Path(out_dir) / "diag_summary.json", *sources)
    for name, pred in predictions.items():
        path = prediction_paths[name]
        write(path, pred)
        receipt = phase.validate_submission(input_path, path)
        write_submission_zip(zip_paths[name], path)
        flips = [p["label"] != v["label"] for p, v in zip(pred, replay, strict=True)]
        transitions = Counter(f"{v['label']}->{p['label']}" for p, v, flip in zip(pred, replay, flips, strict=True) if flip)
        flips_by_group = dict(zip(("total", "ru", "es", "other_GA", "truncated", "short"),
                                  (sum(flips[i] for i in indices) for indices in groups.values()), strict=True))
        flips_by_group["transitions"] = {f"{a}->{b}": transitions[f"{a}->{b}"]
                                         for a in range(3) for b in range(3) if a != b}
        candidates[name] = dict(output_sha256=receipt["output_sha256"], class_counts=receipt["class_counts"],
                                flips_vs_v1=flips_by_group)

    by_language = {}
    for (lang, reason), count in sorted(routes.items()):
        by_language.setdefault(lang, {})[reason] = count
    summary = dict(input_sha256=report["input_sha256"], n=len(rows), baseline_exact_match=True if baseline is not None else None,
                   freeze_inference_sha256=lock["inference_sha256"],
                   route_breakdown=dict(by_language=by_language, **route_counts,
                                        U_total=route_counts["ru"] + route_counts["es"]),
                   token_length_stats={alias: token_stats(scores[alias]) for alias in ALIASES},
                   member_disagreement=disagreement, candidates=candidates)
    write(summary_path, summary)
    return summary


RUNNER_SHUTDOWN = r"""#!/usr/bin/env bash
set -Eeuo pipefail
trap 'shutdown_now "$?"' EXIT
run_bounded() {
    local seconds=$1
    shift
    if command -v timeout >/dev/null; then
        timeout --kill-after=5s "${seconds}s" "$@"
    else
        /usr/bin/python3 -I -c 'import subprocess, sys; subprocess.run(sys.argv[2:], timeout=int(sys.argv[1]), check=True)' \
            "$seconds" "$@"
    fi
}
shutdown_now() {
    local status=$1
    trap - EXIT ERR
    if (( ${log_active:-0} )); then
        echo "H100 EXIT $status" >>"$run_log" 2>/dev/null || true
    fi
    if [[ -n ${run_log:-} && -f $run_log && ${upload:-} == gs://* ]]; then
        # 明确目标为前缀，避免 gcloud 列举对象来判断目标类型。
        CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False \
            run_bounded 30 gcloud storage cp --if-generation-match=0 "$run_log" "${upload%/}/" >/dev/null 2>&1 || true
    fi
    if (( ${log_active:-0} )); then
        exec 1>&3 2>&4 3>&- 4>&- || true
        log_active=0
        run_bounded 10 cat "$run_log" 2>/dev/null || true
    else
        run_bounded 10 printf 'H100 EXIT %s\n' "$status" 2>/dev/null || true
    fi
    if (( status != 0 )) && [[ -n ${run_log:-} && -f $run_log && -c /dev/ttyS0 ]]; then
        tail -n 80 "$run_log" 2>/dev/null | write_serial tee /dev/ttyS0 >/dev/null 2>&1 || true
    fi
    { sync && sleep 3 && sudo -n systemctl poweroff || sudo -n poweroff || exit 1; } >/dev/null 2>&1
    exit "$status"
}
"""


RUNNER_ARGS = r"""
# 在专用 H100 上从仓库根目录执行。--no-poweroff 只检查参数。
@PINS@
source_uri= source_sha= input_sha=
# LAUNCH_ARGS
phase=stage0 input_uri= upload= baseline_uri= baseline_sha= dry_run=0
while (( $# )); do
    case "$1" in
        --input-uri) input_uri=${2:?缺少 --input-uri 的值} ;;
        --gcs-upload-prefix) upload=${2:?缺少 --gcs-upload-prefix 的值} ;;
        --baseline-uri) baseline_uri=${2:?缺少 --baseline-uri 的值} ;;
        --baseline-sha) baseline_sha=${2:?缺少 --baseline-sha 的值} ;;
        --no-poweroff) trap - EXIT; dry_run=1; shift; continue ;;
        *) echo "未知选项 $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ -n $input_uri && ( -z $upload || $upload == gs://* ) ]] || exit 2
[[ ( -z $baseline_uri && -z $baseline_sha ) || ( -n $baseline_uri && $baseline_sha =~ ^[a-f0-9]{64}$ ) ]] || {
    echo '必须同时提供 --baseline-uri 和有效的 --baseline-sha' >&2; exit 2
}
if (( dry_run )); then exit 0; fi

"""


FETCH_INPUTS = r"""python - "$origin" "$input_uri" "$baseline_uri" <<'CHECK_URI'
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from research.phase_infer_h100 import checked_path
for value in filter(None, sys.argv[2:]):
    uri = urlsplit(value)
    checked_path(unquote(uri.path) if uri.scheme else Path(sys.argv[1]) / value)
CHECK_URI
fetch "$input_uri" ../test.json
if [[ -n $input_sha ]]; then echo "$input_sha  ../test.json" | sha256sum -c -; fi
python -c 'from research.phase_infer_h100 import input_rows; input_rows("../test.json")'
baseline_args=()
if [[ -n $baseline_uri ]]; then
    fetch "$baseline_uri" ../baseline_prediction.json
    echo "$baseline_sha  ../baseline_prediction.json" | sha256sum -c -
    baseline_args=(--baseline ../baseline_prediction.json)
fi
"""


RUN_DIAGNOSTIC = r"""
python -m research.stage0_diag_h100 score-members --work work --input ../test.json --out-dir ../scores --eval-batch 1
python -m research.stage0_diag_h100 combine-scores --input ../test.json --scores-dir ../scores \
    --freeze work/freeze.json --out-dir ../results ${baseline_args[@]+"${baseline_args[@]}"} > ../summary.json
cd "$job"
COPYFILE_DISABLE=1 tar -czf scores.tar.gz scores
if [[ -n $upload ]]; then
    CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False \
        gcloud storage cp --if-generation-match=0 scores.tar.gz results/replay_v1.json results/candidate_U.json \
            results/candidate_headtail_GA.json results/candidate_U_headtail.json results/diag_summary.json "${upload%/}/"
fi
{
    echo '=== STAGE0_RECEIPT_BEGIN ==='
    python - <<'RECEIPT'
import json
with open("results/diag_summary.json") as file:
    summary = json.load(file)
receipt = {key: summary[key] for key in ("n", "input_sha256", "freeze_inference_sha256", "baseline_exact_match")}
receipt["flips_vs_v1"] = {name: candidate["flips_vs_v1"]["total"] for name, candidate in summary["candidates"].items()}
print(json.dumps(receipt, separators=(",", ":")))
RECEIPT
    sha256sum scores.tar.gz results/*.json
    echo '=== STAGE0_RECEIPT_END ==='
} > receipt.log
cat receipt.log
if [[ -c /dev/ttyS0 ]]; then
    write_serial tee /dev/ttyS0 < receipt.log >/dev/null || echo '串口写入失败，继续关机' >&2
fi
"""


LAUNCH_HEAD = r"""#!/usr/bin/env bash
set -Eeuo pipefail
# 在 Mac 仓库根目录执行，可用 --baseline 指定已归档的 V1 预测。
@SETTINGS@
runner=$(dirname "$0")/run_stage0_diag_h100.sh
input=work/official/phase1/testp1.json baseline=
while (( $# )); do
    case "$1" in
        --input) input=${2:?缺少 --input 的值} ;;
        --baseline) baseline=${2:?缺少 --baseline 的值} ;;
        *) echo "未知选项 $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ $input == /* ]] || input="$PWD/$input"
if [[ -n $baseline && $baseline != /* ]]; then baseline="$PWD/$baseline"; fi

sha() { shasum -a 256 < "$1" | cut -d ' ' -f1; }
[[ $(sha "$runner") == "$runner_sha" && $(sha "$freeze") == "$freeze_sha" &&
   $(sha research/stage0_diag_h100.py) == "$tool_sha" &&
   $(sha research/phase_infer_h100.py) == "$phase_tool_sha" ]] || {
    echo '冻结文件或工具已变化，请重新执行 emit-scripts' >&2; exit 1
}
uv run --no-sync python - "$input" "$baseline" <<'VALIDATE'
import sys
from research.phase_infer_h100 import input_rows, validate_submission
if sys.argv[2]:
    validate_submission(sys.argv[1], sys.argv[2])
else:
    input_rows(sys.argv[1])
VALIDATE
input_sha=$(sha "$input")
vm="aigc-stage0-$(date -u +%Y%m%d%H%M%S)-$RANDOM"
prefix="$bucket/stage0_ops/$vm"
echo "$vm $input SHA-256 $input_sha"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git init -q --template= "$stage"
git -C "$stage" fetch -q --depth=1 --no-tags "$PWD" "$git_head"
mkdir "$stage/research"
cp research/phase_infer_h100.py research/stage0_diag_h100.py "$stage/research/"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$stage/source.tar.gz" .git \
    research/phase_infer_h100.py research/stage0_diag_h100.py
source_sha=$(sha "$stage/source.tar.gz")
baseline_args=()
if [[ -n $baseline ]]; then
    baseline_sha=$(sha "$baseline")
    baseline_args=(--baseline-uri "$prefix/baseline_prediction.json" --baseline-sha "$baseline_sha")
fi
{
    sed '/^# LAUNCH_ARGS$/,$d' "$runner"
    printf 'source_uri=%q source_sha=%q input_sha=%q\n' "$prefix/source.tar.gz" "$source_sha" "$input_sha"
    printf 'set --'
    printf ' %q' --input-uri "$prefix/testp1.json" --gcs-upload-prefix "$prefix" \
        ${baseline_args[@]+"${baseline_args[@]}"}
    printf '\n'
    sed '1,/^# LAUNCH_ARGS$/d' "$runner"
} > "$stage/startup.sh"
bash -n "$stage/startup.sh"
gcloud storage cp "$input" "$prefix/testp1.json" --project="$project" --if-generation-match=0
if [[ -n $baseline ]]; then
    gcloud storage cp "$baseline" "$prefix/baseline_prediction.json" --project="$project" --if-generation-match=0
fi
gcloud storage cp "$stage/source.tar.gz" "$prefix/source.tar.gz" --project="$project" --if-generation-match=0

"""


LAUNCH_TAIL = r"""dir="work/stage0_ops/$vm"
echo '# 查看进度，等待 STAGE0_RECEIPT_END 和关机，核对串口 SHA-256'
cmd gcloud compute instances get-serial-port-output "$vm" "${location[@]}"
cmd gcloud compute instances describe "$vm" "${location[@]}" --format='value(status)'
cmd gcloud storage cat "$prefix/run.log" --project="$project"
echo '# 下载分数与报告，重放候选、复验报告并生成提交 ZIP'
cmd mkdir -p "$dir"
results=(replay_v1.json candidate_U.json candidate_headtail_GA.json candidate_U_headtail.json diag_summary.json)
cmd gcloud storage cp "$prefix/scores.tar.gz" "${results[@]/#/$prefix/}" "$dir/" --project="$project"
cmd shasum -a 256 "$dir/scores.tar.gz" "${results[@]/#/$dir/}"
cmd tar -xzf "$dir/scores.tar.gz" -C "$dir"
local_baseline=()
if [[ -n $baseline ]]; then local_baseline=(--baseline "$baseline"); fi
cmd uv run --no-sync python -m research.stage0_diag_h100 combine-scores --input "$input" \
    --scores-dir "$dir/scores" --freeze "$freeze" --out-dir "$dir/local" ${local_baseline[@]+"${local_baseline[@]}"}
for name in "${results[@]}"; do cmd cmp "$dir/$name" "$dir/local/$name"; done
echo '# 完成核验后删除本次 VM 及全部磁盘'
delete_cmd "$zone"
"""


def emit_scripts(freeze, out_dir):
    lock = phase.load_json(freeze)
    members = frozen_members(lock)
    phase.check_manifest(lock)
    head, version = lock["git_head"], lock["torch_version"]
    if not re.fullmatch("[a-f0-9]{40}", head) or not re.fullmatch(r"[0-9.]+\+cu[0-9]+", version):
        raise ValueError("需要完整 git_head 和带 CUDA 后缀的 torch_version")
    models = {(m["model"], m["model_revision"]) for _, m in members}
    if len(models) != 3 or any(not re.fullmatch("[a-f0-9]{40}", revision) for _, revision in models):
        raise ValueError("需要三个固定提交的 Hugging Face 模型")
    pins = f"bucket={phase.BUCKET}\ngit_head={head}\ntorch_version={version}\ncuda_index={version.split('+')[1]}"
    weights = "\n".join(f"{member['weights_sha256']}  work/{member['run']}/best.pt" for _, member in members)

    # 复用 PhaseOps 的串口写入、启动环境、装机、预取和两行顺序检查。
    vm = phase.VM_SCRIPT
    setup = vm[vm.index("write_serial() {"):vm.index("\n# 仅在专用 H100")]
    bootstrap = vm[vm.index("umask 077\n"):vm.index('python - "$origin" "$input_uri"')]
    bootstrap = (bootstrap.replace("/var/tmp/phase-infer.", "/var/tmp/stage0-diag.")
                 .replace("/phase-cache", "/stage0-cache")
                 .replace('cp "$origin/research/phase_infer_h100.py" research/',
                          'cp "$origin/research/phase_infer_h100.py" "$origin/research/stage0_diag_h100.py" research/'))
    prefetch_and_mock = vm[vm.index("python - <<'PREFETCH'"):vm.index('\nout="$job/results/$output"')]
    runner = Path(out_dir) / "run_stage0_diag_h100.sh"
    runner_script = (RUNNER_SHUTDOWN + setup + RUNNER_ARGS + bootstrap + FETCH_INPUTS + prefetch_and_mock + RUN_DIAGNOSTIC)
    runner_script = (runner_script.replace("@PINS@", pins).replace("@WEIGHTS@", weights)
                     .replace("@LOCK@", json.dumps(lock)))
    phase.write_script(runner, runner_script)

    settings = dict(bucket=phase.BUCKET, project=phase.PROJECT, git_head=head, freeze=str(Path(freeze).absolute()),
                    runner_sha=digest(runner), freeze_sha=digest(freeze), tool_sha=digest(__file__),
                    phase_tool_sha=digest(phase.__file__))
    header = "\n".join(f"{key}={shlex.quote(value)}" for key, value in settings.items())
    launch = phase.LAUNCH_SCRIPT
    provision = launch[launch.index("cmd() {"):launch.index('dir="work/phase_ops/$vm"')]
    provision = provision.replace("--max-run-duration=21600s", "--max-run-duration=5400s")
    if "--max-run-duration=5400s" not in provision:
        raise ValueError("无法为 Stage 0 固定 5400 秒运行上限")
    launcher = Path(out_dir) / "launch_stage0_h100.sh"
    phase.write_script(launcher, LAUNCH_HEAD.replace("@SETTINGS@", f"{header}\nzones=({shlex.join(phase.ZONES)})")
                       + provision + LAUNCH_TAIL)
    return dict(scripts=[str(runner), str(launcher)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score-members", help="在离线 H100 上记录首尾裁切分数")
    score.add_argument("--work", type=Path, default=Path("work"))
    score.add_argument("--input", type=Path, required=True)
    score.add_argument("--out-dir", type=Path, required=True)
    score.add_argument("--eval-batch", type=int, default=1)
    score.add_argument("--skip-runtime-check", action="store_true", help="用合成 fixture 在 CPU 上测试")
    combine = commands.add_parser("combine-scores", help="回放 V1，生成候选预测、ZIP 和诊断统计")
    combine.add_argument("--input", type=Path, required=True)
    combine.add_argument("--scores-dir", type=Path, required=True)
    combine.add_argument("--freeze", type=Path, required=True)
    combine.add_argument("--out-dir", type=Path, required=True)
    combine.add_argument("--baseline", "--baseline-pred", type=Path)
    emit = commands.add_parser("emit-scripts", help="生成 Stage 0 H100 启动器和运行脚本")
    emit.add_argument("--freeze", type=Path, default=Path("work/freeze.json"))
    emit.add_argument("--out-dir", type=Path, default=Path("work/stage0_ops"))
    args = parser.parse_args(argv)
    try:
        if args.command == "score-members":
            report = score_members(args.work, args.input, args.out_dir, eval_batch=args.eval_batch,
                                   skip_runtime_check=args.skip_runtime_check)
        elif args.command == "combine-scores":
            report = combine_scores(args.input, args.scores_dir, args.freeze, args.out_dir, baseline=args.baseline)
        else:
            report = emit_scripts(args.freeze, args.out_dir)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

"""复核 Track 1 冻结包与提交文件，生成两阶段 H100 推理和停机脚本。"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

from track1.data import atomic, digest, write

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("HWT", "LGT", "HLT")
BUCKET = "gs://aigc-track1-f18945d2"
PROJECT = "project-f18945d2-9016-4f20-bd2"
ZONES = ("us-central1-a", "us-central1-b", "us-central1-c")
FILES = {"best.pt": "weights_sha256", "config.json": "config_sha256", "dev_predictions.json": "dev_sha256"}


def checked_path(path):
    path = Path(path)
    for candidate in (path, path.resolve()):
        if candidate.name.lower() == "train.json" or any(
                re.search(r"(?:^|[_.-])blind(?:$|[_.-])", part, re.I) for part in candidate.parts):
            raise ValueError(f"禁止使用训练原文或盲评文件：{path}")
    return path


def reject_constant(value):
    raise ValueError(f"JSON 中含非法常量 {value}")


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 对象有重复字段")
    return obj


def load_json(path, report=None, prefix=None):
    blob = checked_path(path).read_bytes()
    if report is not None:
        report[f"{prefix}_bytes"] = len(blob)
        report[f"{prefix}_sha256"] = hashlib.sha256(blob).hexdigest()
    return json.loads(blob.decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=unique_keys)


def eval_batch(lock):
    batches = [m["inference"]["batch"] for m in lock["members"]]
    if len(batches) != 4 or any(type(b) is not int or b != 1 for b in [*batches, lock.get("eval_batch", 1)]):
        raise ValueError("四个成员的 eval_batch 必须均为 1")
    return batches[0]


def input_rows(path, report=None):
    """在启动 VM、下载底座和验收提交时使用同一套输入检查。"""
    rows = load_json(path, report, "input")
    if not isinstance(rows, list) or not rows:
        raise ValueError("测试输入须为非空 JSON 数组")
    ids = set()
    for i, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or type(row.get("id")) not in (str, int)
                or not isinstance(row.get("text"), str)):
            raise ValueError(f"测试第 {i} 行缺少有效的 id 或 text")
        if row["id"] in ids:
            raise ValueError(f"测试第 {i} 行 id 重复")
        ids.add(row["id"])
    return rows


def receipt_path(receipt, *sources):
    path = checked_path(receipt)
    if path.resolve() in {Path(source).resolve() for source in sources if source is not None}:
        raise ValueError("回执不能覆盖输入、预测或冻结文件")
    return path


def validate_submission(input_path, output_path, *, freeze=None, receipt=None, phase="mock"):
    """与 track1.data.test_rows 使用相同的输入类型，指纹取自实际解析的字节。"""
    report = dict(phase=phase)
    rows = input_rows(input_path, report)
    predictions = load_json(output_path, report, "output")
    n = len(rows)
    if not isinstance(predictions, list) or len(predictions) != n:
        raise ValueError(f"预测须为长度等于输入行数 {n} 的 JSON 数组")
    counts, languages = Counter(), Counter()
    for i, (row, pred) in enumerate(zip(rows, predictions, strict=True), 1):
        if not isinstance(pred, dict) or pred.keys() != {"id", "label"}:
            raise ValueError(f"预测第 {i} 行只能含 id 和 label 两个字段")
        if type(pred["id"]) is not type(row["id"]) or pred["id"] != row["id"]:
            raise ValueError(f"预测第 {i} 行 id 或顺序不一致")
        label = pred["label"]
        if type(label) is not int or label not in (0, 1, 2):
            raise ValueError(f"预测第 {i} 行 label 须为整数 0、1 或 2")
        counts[LABELS[label]] += 1
        lang = row.get("lang")
        tag = lang.strip().casefold() if isinstance(lang, str) else ""
        languages[tag or "unknown"] += 1
    routed = languages["ru"] + languages["es"]
    report.update(n=n, class_counts={k: counts[k] for k in LABELS},
                  class_shares={k: counts[k] / n for k in LABELS}, language_counts=dict(languages),
                  route_counts={"ru/es": routed, "GA": n - routed},
                  warnings=[f"{k} 占比超过 90%" for k in LABELS if n >= 100 and counts[k] * 10 > 9 * n])
    if freeze is not None:
        lock = load_json(freeze)
        report.update(ensemble_sha256=lock["ensemble_sha256"], inference_sha256=lock["inference_sha256"],
                      git_head=lock["git_head"], eval_batch=eval_batch(lock))
    if receipt is not None:
        write(receipt_path(receipt, input_path, output_path, freeze), report)
    return report


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def check_digest(path, expected):
    if digest(checked_path(path)) != expected:
        raise ValueError(f"{path} 的 SHA-256 不匹配")


def run_path(run):
    if not re.fullmatch(r"runs/\w[\w.-]*", run):
        raise ValueError("模型路径须在 runs 下")
    return checked_path(run)


def check_manifest(lock):
    """复算 freeze.frozen 的两层指纹，推理指纹生成后才添加参照模型。"""
    spec = lock["ensemble"]
    eval_batch(lock)
    for key, expected in (("bias", [0] * 3), ("temperatures", [1] * 4)):
        if spec[key] != expected or any(type(x) not in (int, float) for x in spec[key]):
            raise ValueError(f"冻结参数 {key} 应为 {expected}")
    if spec["split_sha256"] != lock["split_sha256"]:
        raise ValueError("融合与冻结的 split_sha256 不一致")
    if len({m["run"] for m in lock["members"]}) != 4:
        raise ValueError("冻结模型须有四个不同成员")
    for m, saved in zip(lock["members"], spec["members"], strict=True):
        run_path(m["run"])
        if any(m[key] != saved[key] for key in ("run", "weights_sha256", "config_sha256")):
            raise ValueError(f"{m['run']} 与融合成员指纹不一致")
        if any(not re.fullmatch("[a-f0-9]{64}", saved[key]) for key in FILES.values()):
            raise ValueError(f"{m['run']} 的 SHA-256 格式错误")
    if fingerprint(spec) != lock["ensemble_sha256"]:
        raise ValueError("ensemble_sha256 不匹配")
    inference = {k: v for k, v in lock.items() if k not in ("inference_sha256", "comparison_references")}
    if fingerprint(inference) != lock["inference_sha256"]:
        raise ValueError("inference_sha256 不匹配")


def check_runtime(lock):
    import torch

    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if head != lock["git_head"]:
        raise ValueError(f"git_head 不匹配：{head}")
    if str(torch.__version__) != lock["torch_version"]:
        raise ValueError(f"torch_version 不匹配：{torch.__version__}")
    if lock["device"] != "cuda:0" or not torch.cuda.is_available() or torch.cuda.current_device() != 0:
        raise ValueError("推理需要 cuda:0")
    if lock["autocast"] != "bf16" or not torch.cuda.is_bf16_supported():
        raise ValueError("推理需要 bf16")


def preflight_freeze(work, *, runtime=False):
    work = checked_path(work)
    lock = load_json(work / "freeze.json")
    split = work / "split.json"
    check_digest(split, lock["split_sha256"])
    if lock["source_sha256"] != load_json(split)["source_sha256"]:
        raise ValueError("冻结与切分的 source_sha256 不一致")
    check_digest(ROOT / "uv.lock", lock["uv_lock_sha256"])
    code = {p.name: digest(checked_path(p)) for p in (ROOT / "track1").glob("*.py")}
    pilot = "research/track1_triplet_pilot.py"
    code[pilot] = digest(checked_path(ROOT / pilot))
    if fingerprint(code) != lock["code_sha256"]:
        raise ValueError("code_sha256 不匹配")
    check_manifest(lock)
    for member in lock["ensemble"]["members"]:
        for filename, key in FILES.items():
            check_digest(work / member["run"] / filename, member[key])
    for reference in lock.get("comparison_references", {}).values():
        folder = work / run_path(reference["run"])
        config = folder / "config.json"
        check_digest(config, reference["config_sha256"])
        family = load_json(config).get("family")
        weights = f"{family}.joblib" if family in ("linear", "lexical") else "best.pt"
        check_digest(folder / weights, reference["weights_sha256"])
        check_digest(folder / "dev_predictions.json", reference["dev_sha256"])
    if runtime:
        check_runtime(lock)
    return dict(verdict="PASS", runtime_checked=runtime, members=len(lock["members"]),
                git_head=lock["git_head"], inference_sha256=lock["inference_sha256"])


def unpack_members(archives):
    """复制冻结成员和比较参照的产物，兼容从仓库、work 或 runs 目录打包。"""
    lock = load_json("work/freeze.json")
    members = {run_path(m["run"]) for m in lock["members"]}
    references = {run_path(m["run"]) for m in lock.get("comparison_references", {}).values()}
    wanted = {run / name for run in members for name in FILES}
    allowed = wanted | {run / name for run in references - members
                        for name in (*FILES, "linear.joblib", "lexical.joblib")}
    for archive in archives:
        with tarfile.open(archive, "r|gz") as tar:
            for entry in tar:
                path = Path(entry.name.removeprefix("./").removeprefix("work/"))
                if len(path.parts) == 2:
                    path = Path("runs") / path
                if path in allowed and entry.isfile():
                    dest = checked_path(Path("work") / path)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(entry) as src, dest.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    allowed.remove(path)
                    wanted.discard(path)
    if wanted:
        raise ValueError(f"压缩包缺少成员文件：{sorted(map(str, wanted))}")


OUTPUT_CHECK = r"""valid_output_name() {
    [[ $1 =~ ^[[:alnum:]][[:alnum:]_.-]*\.json$ ]] || return 1
    local LC_ALL=C
    # 255 字节的文件名上限须为 .receipt.json 预留 13 字节。
    (( ${#1} <= 242 )) && [[ $1 != [Tt][Rr][Aa][Ii][Nn].json &&
        ! .$1 =~ [._-][Bb][Ll][Ii][Nn][Dd][._-] ]]
}"""


VM_SCRIPT = r"""#!/usr/bin/env bash
set -Eeuo pipefail
trap 'shutdown_now "$?"' EXIT
shutdown_now() {
    local status=$1
    trap - EXIT ERR
    if (( ${log_active:-0} )); then
        echo "H100 EXIT $status" >>"$run_log" 2>/dev/null || true
        exec 1>&3 2>&4 3>&- 4>&- || true
        log_active=0
        cat "$run_log" || true
    else
        (echo "H100 EXIT $status") || true
    fi
    if [[ -n ${run_log:-} && -f $run_log ]]; then
        if [[ ${upload:-} == gs://* ]]; then
            if command -v timeout >/dev/null; then
                timeout --kill-after=5s 30s gcloud storage cp "$run_log" "${upload%/}/run.log" || true
            else
                /usr/bin/python3 -I -c 'import subprocess, sys; subprocess.run(sys.argv[1:], timeout=30, check=True)' \
                    gcloud storage cp "$run_log" "${upload%/}/run.log" || true
            fi
        fi
        if (( status != 0 )) && [[ -c /dev/ttyS0 ]]; then
            tail -n 80 "$run_log" | write_serial tee /dev/ttyS0 >/dev/null || true
        fi
    fi
    sync && sleep 3 && sudo -n systemctl poweroff || sudo -n poweroff || exit 1
    exit "$status"
}
write_serial() {
    if command -v timeout >/dev/null; then
        sudo -n timeout --kill-after=5s 10s "$@"
    else
        sudo -n /usr/bin/python3 -I -c 'import subprocess, sys; subprocess.run(sys.argv[1:], timeout=10, check=True)' "$@"
    fi
}
run_log= log_active=0
trap 'echo "ERR status=$? line=$LINENO" >&2' ERR
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
export HOME="${HOME:-/root}"
export PATH="$PATH:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin"

# 仅在专用 H100 上运行。手动运行时从仓库根目录启动，--no-poweroff 只检查参数。
# 上传到 GCS 需要对象创建权限。使用签名 PUT 时传预测 URL，另设 RECEIPT_PUT_URL。
@PINS@
@OUTPUT_CHECK@
source_uri= source_sha= input_sha=
# LAUNCH_ARGS
phase= input_uri= output= upload= dry_run=0
while (( $# )); do
    case "$1" in
        --phase) phase=$2 ;;
        --input-uri) input_uri=$2 ;;
        --output-name) output=$2 ;;
        --gcs-upload-prefix) upload=$2 ;;
        --no-poweroff) trap - EXIT; dry_run=1; shift; continue ;;
        *) echo "未知选项 $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ $phase == phase1 || $phase == phase2 ]] && [[ -n $input_uri ]] || exit 2
valid_output_name "$output" || { echo '无效的 --output-name' >&2; exit 2; }
case "$upload" in
    ""|gs://*) ;;
    https://*) [[ ${RECEIPT_PUT_URL:-} == https://* ]] || exit 2 ;;
    *) exit 2 ;;
esac
if (( dry_run )); then exit 0; fi

umask 077
export PYTHONUNBUFFERED=1
unset PYTHONPATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
origin=$PWD
job=$(mktemp -d /var/tmp/phase-infer.XXXXXXXX)
run_log="$job/run.log"
: > "$run_log"
exec 3>&1 4>&2 >>"$run_log" 2>&1
log_active=1

echo "$phase 运行目录 $job"
date -u '+%Y-%m-%dT%H:%M:%SZ'
uname -a
df -h
command -v gcloud python3 uv nvidia-smi || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

available_kib=$(df -Pk /var/tmp | awk 'NR == 2 {print $4}')
nvme_device=/dev/disk/by-id/google-local-nvme-ssd-0
if (( available_kib < 120 * 1024 * 1024 )) && [[ -b $nvme_device ]]; then
    nvme_mount=
    if command -v findmnt >/dev/null; then
        nvme_mount=$(findmnt -rn -o TARGET --first-only --source "$nvme_device" || true)
    fi
    if [[ -n $nvme_mount ]]; then
        # findmnt 的原始输出会对空格等字符使用十六进制转义。
        printf -v nvme_mount '%b' "$nvme_mount"
    else
        nvme_mount=/mnt/nvme
        sudo -n mkdir -p "$nvme_mount"
        sudo -n blkid -p "$nvme_device" >/dev/null || {
            probe_status=$?
            # blkid 状态 2 表示未识别到文件系统或其他签名。
            (( probe_status == 2 )) || exit "$probe_status"
            sudo -n mkfs.ext4 -F "$nvme_device"
        }
        sudo -n mount "$nvme_device" "$nvme_mount"
    fi
    nvme_cache="$nvme_mount/phase-cache"
    sudo -n install -d -m 700 -o "$(id -u)" -g "$(id -g)" "$nvme_cache"
    export HF_HOME="$nvme_cache/hf" UV_CACHE_DIR="$nvme_cache/uv" TMPDIR="$nvme_cache/tmp"
else
    export HF_HOME="$job/hf_cache" UV_CACHE_DIR="$job/uv_cache" TMPDIR="$job/tmp"
fi
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$TMPDIR"
df -h

mkdir "$job/repo" "$job/results"
cd "$job/repo"
fetch() {
    case "$1" in
        gs://*) gcloud storage cp "$1" "$2" ;;
        https://*|http://*) curl -fsSL --retry 3 -o "$2" "$1" ;;
        /*) cp -- "$1" "$2" ;;
        *) cp -- "$origin/$1" "$2" ;;
    esac
}

# 启动器只打包冻结提交的浅仓库和本工具，绝不切换操作机的分支。
if [[ -n $source_uri ]]; then
    fetch "$source_uri" ../source.tar.gz
    echo "$source_sha  ../source.tar.gz" | sha256sum -c -
    tar -xzf ../source.tar.gz
    chown -R "$(id -u):$(id -g)" .git research
else
    git init -q
    git fetch -q --no-tags --depth=1 "$origin" "$git_head"
    mkdir -p research
    cp "$origin/research/phase_infer_h100.py" research/
fi
git checkout --detach "$git_head"
[[ $(git rev-parse HEAD) == "$git_head" ]]
mkdir work
cat > work/freeze.json <<'FREEZE_JSON'
@LOCK@
FREEZE_JSON
for artifact in a41_c41_freeze.tar.gz q35_b.tar.gz split.json; do
    fetch "$bucket/$artifact" "work/$artifact"
done

# 只校验原 uv.lock，按冻结的 CUDA 版本独立安装。flash-linear-attention 提供 fla。
if ! command -v uv >/dev/null; then
    curl -fsSL --retry 3 https://astral.sh/uv/0.9.10/install.sh -o ../install-uv.sh
    UV_UNMANAGED_INSTALL="$job/tools" sh ../install-uv.sh
    export PATH="$job/tools:$PATH"
fi
uv venv --python 3.11 "$job/env"
export PATH="$job/env/bin:$PATH"
uv pip install --python "$job/env/bin/python" --index "https://download.pytorch.org/whl/$cuda_index" \
    --index-strategy unsafe-best-match \
    "torch==$torch_version" 'transformers>=5.27' flash-linear-attention peft accelerate bitsandbytes \
    kernels scipy scikit-learn joblib sentencepiece protobuf
python -c 'from research.phase_infer_h100 import unpack_members; import sys; unpack_members(sys.argv[1:])' \
    work/a41_c41_freeze.tar.gz work/q35_b.tar.gz
sha256sum -c - <<'WEIGHTS'
@WEIGHTS@
WEIGHTS
python -m research.phase_infer_h100 preflight-freeze --work work --check-runtime

python - "$origin" "$input_uri" <<'CHECK_URI'
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit
from research.phase_infer_h100 import checked_path
uri = urlsplit(sys.argv[2])
checked_path(unquote(uri.path) if uri.scheme else Path(sys.argv[1]) / sys.argv[2])
CHECK_URI
fetch "$input_uri" ../test.json
if [[ -n $input_sha ]]; then echo "$input_sha  ../test.json" | sha256sum -c -; fi
python -c 'from research.phase_infer_h100 import input_rows; input_rows("../test.json")'
python - <<'PREFETCH'
import json
import kernels
from huggingface_hub import snapshot_download
from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel

print(f"kernels version: {kernels.__version__}", flush=True)
with open("work/freeze.json") as file:
    members = json.load(file)["members"]
for model, revision in dict.fromkeys((m["model"], m["model_revision"]) for m in members):
    snapshot_download(repo_id=model, revision=revision,
                      allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "pytorch_model.bin"])
if load_finegrained_fp8_kernel() is None:
    raise SystemExit("FP8 kernel 预取未返回内核")
PREFETCH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python - <<'MOCK'
from track1.data import write
rows = [dict(id=1, lang="en", text="The train arrived at noon."),
        dict(id=2, lang="ru", text="Поезд прибыл в полдень.")]
write("../forward.json", rows)
write("../reverse.json", rows[::-1])
MOCK
for order in forward reverse; do
    python -m track1 predict --work work --eval-batch 1 --input "../$order.json" --output "../$order.pred.json"
    python -m research.phase_infer_h100 validate-submission --phase mock \
        --input "../$order.json" --output "../$order.pred.json"
done
python - <<'COMPARE'
from track1.data import read
if read("../forward.pred.json") != read("../reverse.pred.json")[::-1]:
    raise SystemExit("两行预检未通过：反序预测不一致")
COMPARE

out="$job/results/$output"
python -m track1 predict --work work --eval-batch 1 --input ../test.json --output "$out"
python -m research.phase_infer_h100 validate-submission --phase "$phase" --freeze work/freeze.json \
    --input ../test.json --output "$out" --receipt "$out.receipt.json" > ../summary.json
cd "$job/results"
case "$upload" in
    gs://*) gcloud storage cp "$output" "$output.receipt.json" "${upload%/}/" ;;
    https://*)
        curl -fsS --retry 3 -T "$output" "$upload"
        curl -fsS --retry 3 -T "$output.receipt.json" "$RECEIPT_PUT_URL" ;;
esac
{
    echo '=== PHASE_RECEIPT_BEGIN ==='
    python -c 'import json, sys; r = json.load(sys.stdin); r.pop("language_counts"); print(json.dumps(r))' < ../summary.json
    sha256sum "$output" "$output.receipt.json"
    echo '=== PHASE_RECEIPT_END ==='
} > ../receipt.log
cat ../receipt.log
if [[ -c /dev/ttyS0 ]]; then
    write_serial tee /dev/ttyS0 < ../receipt.log >/dev/null || echo '串口写入失败，继续关机' >&2
fi
"""


LAUNCH_SCRIPT = r"""#!/usr/bin/env bash
set -Eeuo pipefail
# 在 Mac 仓库根目录执行 ./work/phase_ops/launch_phase_h100.sh --phase phase1 --input testp1.json
# 可选 --output-name prediction.json。需要 uv、gcloud 和有权读入、创建对象的 VM 服务账号。
# 每次使用独立实例和 GCS 目录。启动器只打印删除命令，下载核验成功后再执行。
@SETTINGS@
@OUTPUT_CHECK@
runner=$(dirname "$0")/run_phase_infer_h100.sh
phase= input= output=prediction.json
while (( $# )); do
    case "$1" in
        --phase) phase=$2 ;;
        --input) input=$2 ;;
        --output-name) output=$2 ;;
        *) echo "未知选项 $1" >&2; exit 2 ;;
    esac
    shift 2
done
case "$phase" in
    phase1) official=testp1.json ;;
    phase2) official=testp2.json ;;
    *) echo '需要 --phase phase1 或 --phase phase2' >&2; exit 2 ;;
esac
input=${input:-$official}
valid_output_name "$output" || { echo '无效的 --output-name' >&2; exit 2; }
[[ $input == /* ]] || input="$PWD/$input"

sha() { shasum -a 256 < "$1" | cut -d ' ' -f1; }
[[ $(sha "$runner") == "$runner_sha" && $(sha "$freeze") == "$freeze_sha" &&
   $(sha research/phase_infer_h100.py) == "$tool_sha" ]] || {
    echo '冻结文件或工具已变化，请重新执行 emit-scripts' >&2; exit 1
}
uv run --no-sync python -c 'import sys; from research.phase_infer_h100 import input_rows; input_rows(sys.argv[1])' "$input"
input_sha=$(sha "$input")
vm="aigc-$phase-$(date -u +%Y%m%d%H%M%S)-$RANDOM"
prefix="$bucket/phase_ops/$vm"
echo "$vm $input SHA-256 $input_sha"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
git init -q --template= "$stage"
git -C "$stage" fetch -q --depth=1 --no-tags "$PWD" "$git_head"
mkdir "$stage/research"
cp research/phase_infer_h100.py "$stage/research/"
COPYFILE_DISABLE=1 tar -C "$stage" -czf "$stage/source.tar.gz" .git research/phase_infer_h100.py
source_sha=$(sha "$stage/source.tar.gz")
{
    sed '/^# LAUNCH_ARGS$/,$d' "$runner"
    printf 'source_uri=%q source_sha=%q input_sha=%q\n' "$prefix/source.tar.gz" "$source_sha" "$input_sha"
    printf 'set -- --phase %q --input-uri %q --output-name %q --gcs-upload-prefix %q\n' \
        "$phase" "$prefix/$official" "$output" "$prefix/results"
    sed '1,/^# LAUNCH_ARGS$/d' "$runner"
} > "$stage/startup.sh"
bash -n "$stage/startup.sh"
gcloud storage cp "$input" "$prefix/$official" --project="$project" --if-generation-match=0
gcloud storage cp "$stage/source.tar.gz" "$prefix/source.tar.gz" --project="$project" --if-generation-match=0

cmd() { printf '%q ' "$@"; printf '\n'; }
delete_cmd() { cmd gcloud compute instances delete "$vm" --project="$project" --zone="$1" --delete-disks=all --quiet; }
for zone in "${zones[@]}"; do
    echo "尝试 $vm $zone"
    if gcloud compute instances create "$vm" --project="$project" --zone="$zone" \
        --machine-type=a3-highgpu-1g --provisioning-model=SPOT --maintenance-policy=TERMINATE \
        --max-run-duration=21600s --instance-termination-action=STOP --discard-local-ssds-at-termination-timestamp=true --no-restart-on-failure \
        --boot-disk-type=pd-balanced --boot-disk-size=200GB --boot-disk-auto-delete \
        --image-family=common-cu129-ubuntu-2404-nvidia-580 --image-project=deeplearning-platform-release \
        --scopes=storage-rw --metadata-from-file=startup-script="$stage/startup.sh" --quiet; then
        break
    fi
    # 创建请求超时时，先排除已成功创建实例的情况，避免跨区重复计费。
    if ! existing=$(gcloud compute instances list --project="$project" --filter="name=$vm" --format='value(zone.basename())'); then
        echo '无法确认实例所在区域，请按以下命令清理' >&2
        for candidate in "${zones[@]}"; do delete_cmd "$candidate"; done
        exit 1
    fi
    if [[ $existing == "$zone" ]]; then break; fi
    if [[ -n $existing ]]; then
        echo '在其他区域查到实例，请按以下命令清理' >&2
        while IFS= read -r found; do
            if [[ -n $found ]]; then delete_cmd "$found"; fi
        done <<< "$existing"
        exit 1
    fi
    zone=
done
[[ -n $zone ]] || { echo '所有区域均未能创建实例' >&2; exit 1; }

location=(--project="$project" --zone="$zone")
dir="work/phase_ops/$vm"
local_receipt="$dir/local/$output.receipt.json"
echo '# 查看进度，等待 PHASE_RECEIPT_END 和关机，核对串口 SHA-256'
cmd gcloud compute instances get-serial-port-output "$vm" "${location[@]}"
cmd gcloud compute instances describe "$vm" "${location[@]}" --format='value(status)'
cmd gcloud storage cat "$prefix/results/run.log" --project="$project"
echo '# 下载与复验，cmp 成功表示输入、输出 SHA-256 和冻结指纹均与回执一致'
cmd mkdir -p "$dir/local"
cmd gcloud storage cp "$prefix/results/$output" "$prefix/results/$output.receipt.json" "$dir/" --project="$project"
cmd uv run --no-sync python -m research.phase_infer_h100 validate-submission --phase "$phase" \
    --input "$input" --output "$dir/$output" --freeze "$freeze" --receipt "$local_receipt"
cmd cmp "$dir/$output.receipt.json" "$local_receipt"
cmd shasum -a 256 "$dir/$output" "$dir/$output.receipt.json"
echo '# 确认核验成功后立即删除本次 VM 及全部磁盘，使本次实例和磁盘费用降至 $0.00/day'
delete_cmd "$zone"
"""


def write_script(path, content):
    def save(tmp):
        tmp.write_text(content, encoding="utf-8")
        subprocess.run(["bash", "-n", str(tmp)], check=True)
        tmp.chmod(0o755)

    atomic(checked_path(path), save)


def emit_scripts(freeze, out_dir, *, bucket=BUCKET, project=PROJECT, zones=ZONES):
    lock = load_json(freeze)
    check_manifest(lock)
    head = lock["git_head"]
    version = lock["torch_version"]
    if not re.fullmatch("[a-f0-9]{40}", head) or not re.fullmatch(r"[0-9.]+\+cu[0-9]+", version):
        raise ValueError("需要完整 git_head 和带 CUDA 后缀的 torch_version")
    models = {(m["model"], m["model_revision"]) for m in lock["members"]}
    if len(models) != 3 or any(not re.fullmatch("[a-f0-9]{40}", rev) for _, rev in models):
        raise ValueError("需要三个固定提交的 Hugging Face 模型")
    bucket = bucket.rstrip("/")
    if not re.fullmatch(r"gs://[a-z0-9._-]+(?:/[\w./-]+)?", bucket):
        raise ValueError("需要 gs:// 存储桶地址")
    pins = f"bucket={bucket}\ngit_head={head}\ntorch_version={version}\ncuda_index={version.split('+')[1]}"
    weights = "\n".join(f"{m['weights_sha256']}  work/{m['run']}/best.pt" for m in lock["members"])
    runner = Path(out_dir) / "run_phase_infer_h100.sh"
    launcher = Path(out_dir) / "launch_phase_h100.sh"
    script = (VM_SCRIPT.replace("@PINS@", pins).replace("@OUTPUT_CHECK@", OUTPUT_CHECK)
              .replace("@WEIGHTS@", weights).replace("@LOCK@", json.dumps(lock)))
    write_script(runner, script)
    settings = dict(bucket=bucket, project=project, git_head=head, freeze=str(Path(freeze).absolute()),
                    runner_sha=digest(runner), freeze_sha=digest(freeze), tool_sha=digest(__file__))
    header = "\n".join(f"{k}={shlex.quote(v)}" for k, v in settings.items())
    script = (LAUNCH_SCRIPT.replace("@OUTPUT_CHECK@", OUTPUT_CHECK)
              .replace("@SETTINGS@", f"{header}\nzones=({shlex.join(zones)})"))
    write_script(launcher, script)
    return dict(scripts=[str(runner), str(launcher)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-submission", help="校验提交并生成回执")
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--freeze", type=Path)
    validate.add_argument("--receipt", type=Path)
    validate.add_argument("--phase", choices=("phase1", "phase2", "mock"), default="mock")
    preflight = commands.add_parser("preflight-freeze", help="检查冻结文件及可选的推理环境")
    preflight.add_argument("--work", type=Path, default=Path("work"))
    preflight.add_argument("--check-runtime", action="store_true")
    emit = commands.add_parser("emit-scripts", help="写出 H100 推理脚本和 Mac 启动器")
    emit.add_argument("--freeze", type=Path, default=Path("work/freeze.json"))
    emit.add_argument("--out-dir", type=Path, default=Path("work/phase_ops"))
    emit.add_argument("--gcs-bucket", default=BUCKET)
    emit.add_argument("--project", default=PROJECT)
    emit.add_argument("--zones", nargs="+", default=ZONES)
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-submission":
            report = validate_submission(args.input, args.output, freeze=args.freeze, phase=args.phase)
            receipt = (receipt_path(args.receipt, args.input, args.output, args.freeze)
                       if args.receipt is not None else None)
            summary = json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n"
            sys.stdout.write(summary)
            sys.stdout.flush()
            if receipt is not None:
                atomic(receipt, lambda tmp: tmp.write_text(summary, encoding="utf-8"))
            return
        elif args.command == "preflight-freeze":
            report = preflight_freeze(args.work, runtime=args.check_runtime)
        else:
            report = emit_scripts(args.freeze, args.out_dir, bucket=args.gcs_bucket,
                                  project=args.project, zones=args.zones)
    except BrokenPipeError:
        raise
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        # 退出时不再尝试刷新已断开的管道。
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        raise SystemExit(1)

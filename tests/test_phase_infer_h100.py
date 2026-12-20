"""只使用合成输入、模拟的云命令和临时目录，验证两阶段推理工具。"""

import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from research import phase_infer_h100 as phase
from track1.data import digest, read, write


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def make_package(work, head="a" * 40):
    source = hashlib.sha256(b"fixture source").hexdigest()
    write(work / "split.json", {"source_sha256": source, "groups": {}})
    split = digest(work / "split.json")
    members, spec_members = [], []
    for i in range(4):
        run = f"runs/member-{i}"
        folder = work / run
        write(folder / "config.json", {"i": i, "split": split})
        write(folder / "dev_predictions.json", [i])
        (folder / "best.pt").write_bytes(bytes([i + 1]))
        common = dict(run=run, weights_sha256=digest(folder / "best.pt"), config_sha256=digest(folder / "config.json"))
        spec_members.append(dict(common, dev_sha256=digest(folder / "dev_predictions.json")))
        model = max(1, i)
        members.append(dict(common, inference={"batch": 1}, model=f"test/model-{model}",
                            model_revision=str(model) * 40, tokenizer_revision=str(model) * 40))
    spec = dict(version=2, members=spec_members, split_sha256=split, weights=[.25] * 4,
                temperatures=[1.] * 4, bias=[0.] * 3)
    code = {p.name: digest(p) for p in (phase.ROOT / "track1").glob("*.py")}
    code["research/track1_triplet_pilot.py"] = digest(phase.ROOT / "research/track1_triplet_pilot.py")
    lock = dict(members=members, ensemble=spec, source_sha256=source, split_sha256=split, ensemble_sha256=sha(spec),
                code_sha256=sha(code), uv_lock_sha256=digest(phase.ROOT / "uv.lock"), git_head=head,
                torch_version="2.15.0+cu132", device="cuda:0", autocast="bf16")
    lock["inference_sha256"] = sha(lock)
    reference = work / "runs/reference"
    write(reference / "config.json", {"family": "linear", "split": split})
    write(reference / "dev_predictions.json", [2])
    (reference / "linear.joblib").write_bytes(b"linear fixture")
    lock["comparison_references"] = {
        "best_single": dict(spec_members[0]),
        "linear": dict(run="runs/reference", weights_sha256=digest(reference / "linear.joblib"),
                       config_sha256=digest(reference / "config.json"), dev_sha256=digest(reference / "dev_predictions.json")),
    }
    write(work / "freeze.json", lock)
    return lock


class PhaseTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.freeze = self.work / "freeze.json"

    def cli(self, *args):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            phase.main(list(map(str, args)))
        return json.loads(stream.getvalue())


class SubmissionTests(PhaseTest):
    def setUp(self):
        super().setUp()
        self.source = self.root / "test.json"
        self.output = self.root / "prediction.json"
        self.receipt = self.root / "results/receipt.json"
        self.rows = [{"id": 1, "text": "один", "lang": " Ru "}, {"id": "1", "text": "dos", "lang": " Eſ "},
                     {"id": "三", "text": "三"}, {"id": 4, "text": "four", "lang": " EN "},
                     {"id": 5, "text": "five", "lang": "zz"}, {"id": 6, "text": "six", "lang": None}]
        self.pred = [dict(id=row["id"], label=i % 3) for i, row in enumerate(self.rows)]
        write(self.source, self.rows)
        write(self.output, self.pred)

    def validate_command(self, *args):
        return [sys.executable, "-m", "research.phase_infer_h100", "validate-submission",
                "--input", self.source, "--output", self.output, "--receipt", self.receipt, *args]

    def test_receipt_matches_stdout_bytes_routes_and_freeze(self):
        lock = make_package(self.work)
        command = self.validate_command("--phase", "phase2", "--freeze", self.freeze)
        stdout = subprocess.check_output(command, cwd=phase.ROOT)
        self.assertEqual(self.receipt.read_bytes(), stdout)
        self.assertEqual(subprocess.check_output(command, cwd=phase.ROOT), stdout)
        self.assertEqual(self.receipt.read_bytes(), stdout)
        result = json.loads(stdout)
        self.assertEqual(result, dict(
            phase="phase2", input_bytes=self.source.stat().st_size, input_sha256=digest(self.source),
            output_bytes=self.output.stat().st_size, output_sha256=digest(self.output), n=6,
            class_counts={"HWT": 2, "LGT": 2, "HLT": 2}, class_shares=dict.fromkeys(phase.LABELS, 1/3),
            language_counts={"ru": 1, "es": 1, "unknown": 2, "en": 1, "zz": 1},
            route_counts={"ru/es": 2, "GA": 4}, warnings=[], ensemble_sha256=lock["ensemble_sha256"],
            inference_sha256=lock["inference_sha256"], git_head=lock["git_head"], eval_batch=1))
        self.assertEqual(read(self.receipt), result)

    def test_wrong_structure_count_order_duplicate_missing_and_extra_keys(self):
        first, *tail = self.pred
        for predictions in (None, {}, self.pred[:-1], self.pred + [first], self.pred[::-1],
                            [tail[0], *tail], [{"id": 999, "label": 0}, *tail], [None, *tail],
                            [{"label": 0}, *tail], [{"id": 1}, *tail], [dict(first, scores=[]), *tail]):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                write(self.output, predictions)
                phase.validate_submission(self.source, self.output)

    def test_strict_id_and_label_types(self):
        for key, values in (("id", (True, 1., "1")), ("label", (True, False, 0., 1., 3, -1, "1", None))):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    write(self.output, [{**self.pred[0], key: value}, *self.pred[1:]])
                    phase.validate_submission(self.source, self.output)

    def test_invalid_input_and_duplicate_input_id_even_with_matching_output(self):
        for first in (dict(id=1), dict(id=True, text="t"), self.rows[-1]):
            with self.subTest(first=first), self.assertRaises(ValueError):
                write(self.source, [first, *self.rows[1:]])
                write(self.output, [dict(id=first["id"], label=0), *self.pred[1:]])
                phase.validate_submission(self.source, self.output)

    def test_non_utf8_non_finite_duplicate_fields_and_invalid_json(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, token):
                self.output.write_text('[{"id":1,"label":' + token + '}]')
                phase.validate_submission(self.source, self.output)
        for blob in (b'\xff', b'[', b'[{"id": 1, "label": 0, "label": 1}]'):
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                self.output.write_bytes(blob)
                phase.validate_submission(self.source, self.output)

    def test_invalid_cli_does_not_replace_existing_receipt(self):
        write(self.receipt, {"old": True})
        write(self.output, self.pred[::-1])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            self.cli("validate-submission", "--input", self.source, "--output", self.output, "--receipt", self.receipt)
        self.assertNotEqual(error.exception.code, 0)
        self.assertEqual(read(self.receipt), {"old": True})

    def test_broken_stdout_pipe_does_not_replace_existing_receipt(self):
        write(self.receipt, {"old": True})
        original = self.receipt.read_bytes()
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as stdout:
            result = subprocess.run(self.validate_command(), cwd=phase.ROOT, stdout=stdout,
                                    stderr=subprocess.PIPE, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.receipt.read_bytes(), original)

    def test_collapse_warning_boundary_without_freeze(self):
        for n, zeros, warn in ((99, 99, False), (100, 90, False), (100, 91, True), (100, 100, True)):
            with self.subTest(n=n, zeros=zeros):
                write(self.source, [dict(id=i, text="x") for i in range(n)])
                write(self.output, [dict(id=i, label=int(i >= zeros)) for i in range(n)])
                report = phase.validate_submission(self.source, self.output)
                self.assertEqual(bool(report["warnings"]), warn)
                self.assertEqual(report["class_counts"]["HLT"], 0)
                self.assertEqual(report["phase"], "mock")
                self.assertNotIn("git_head", report)

    def test_path_guard_rejects_aliases_before_reading_and_receipt_overwrite(self):
        alias = self.root / "alias.json"
        alias.symlink_to(self.root / "blind_predictions.json")
        with self.assertRaisesRegex(ValueError, "禁止"):
            phase.validate_submission(alias, self.output)
        with self.assertRaisesRegex(ValueError, "回执"):
            phase.validate_submission(self.source, self.output, receipt=self.source)
        self.assertEqual(read(self.source), self.rows)


class PreflightTests(PhaseTest):
    def setUp(self):
        super().setUp()
        self.lock = make_package(self.work)

    def test_cpu_requires_no_runtime_or_matching_head(self):
        with patch.object(phase, "check_runtime", side_effect=AssertionError):
            result = self.cli("preflight-freeze", "--work", self.work)
        self.assertEqual((result["verdict"], result["members"], result["runtime_checked"]), ("PASS", 4, False))
        self.freeze.unlink()
        with self.assertRaises(FileNotFoundError):
            phase.preflight_freeze(self.work)

    def test_every_member_file_and_split_are_hashed(self):
        paths = [self.work / "split.json"]
        paths.extend(self.work / m["run"] / name for m in self.lock["members"] for name in phase.FILES)
        for path in paths:
            original = path.read_bytes()
            path.write_bytes(original + b"x")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path.name):
                phase.preflight_freeze(self.work)
            path.write_bytes(original)

    def test_source_hash_matches_split_even_after_recomputing_inference_hash(self):
        self.lock["source_sha256"] = "0" * 64
        self.lock["inference_sha256"] = sha({k: v for k, v in self.lock.items()
                                            if k not in ("inference_sha256", "comparison_references")})
        write(self.freeze, self.lock)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
            self.cli("preflight-freeze", "--work", self.work)
        self.assertIn("source_sha256", err.getvalue())

    def test_checks_all_comparison_reference_hashes(self):
        refs = self.lock["comparison_references"]
        for ref, filename in ((refs["best_single"], "best.pt"), (refs["linear"], "linear.joblib")):
            for path, field in ((filename, "weights_sha256"), ("config.json", "config_sha256"),
                                ("dev_predictions.json", "dev_sha256")):
                original = ref[field]
                ref[field] = "0" * 64
                write(self.freeze, self.lock)
                err = io.StringIO()
                with self.subTest(ref=ref["run"], field=field), contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit):
                        self.cli("preflight-freeze", "--work", self.work)
                    self.assertIn(f"{ref['run']}/{path}", err.getvalue())
                ref[field] = original

    def test_frozen_settings_and_fingerprints(self):
        for path, value, message in (
                (("members", 3, "inference", "batch"), 2, "eval_batch"),
                (("members", 0, "inference", "batch"), True, "eval_batch"),
                (("eval_batch",), 2, "eval_batch"),
                (("ensemble", "bias", 0), .001, "bias"),
                (("ensemble", "temperatures", 2), 1.1, "temperatures"),
                (("code_sha256",), "0" * 64, "code_sha256"),
                (("uv_lock_sha256",), "0" * 64, "uv.lock"),
                (("ensemble", "weights", 2), .3, "ensemble_sha256"),
                (("members", 2, "weights_sha256"), "1" * 64, "成员指纹"),
                (("members", 1, "model_revision"), "b" * 40, "inference_sha256")):
            lock = json.loads(json.dumps(self.lock))
            obj = lock
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            write(self.freeze, lock)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                phase.preflight_freeze(self.work)

    def test_runtime_requires_exact_head_torch_cuda_zero_and_bf16(self):
        cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True, current_device=lambda: 0)
        torch = SimpleNamespace(__version__=self.lock["torch_version"], cuda=cuda)
        with patch.dict(sys.modules, torch=torch), patch.object(
                subprocess, "check_output", return_value=self.lock["git_head"] + "\n"):
            self.assertTrue(self.cli("preflight-freeze", "--work", self.work, "--check-runtime")["runtime_checked"])
            for target, key, value, message in (
                    (subprocess, "check_output", lambda *a, **kw: "old", "git_head"),
                    (torch, "__version__", "2.8", "torch_version"), (cuda, "is_available", lambda: False, "cuda:0"),
                    (cuda, "current_device", lambda: 1, "cuda:0"), (cuda, "is_bf16_supported", lambda: False, "bf16")):
                with self.subTest(message=message), patch.object(target, key, value), self.assertRaisesRegex(ValueError, message):
                    phase.preflight_freeze(self.work, runtime=True)


class ScriptTests(PhaseTest):
    def setUp(self):
        super().setUp()
        self.scripts = self.root / "shell scripts"
        self.runner = self.scripts / "run_phase_infer_h100.sh"
        self.launcher = self.scripts / "launch_phase_h100.sh"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.log = self.root / "calls"
        self.env = dict(os.environ, PATH=f"{self.bin}:/usr/bin:/bin:/usr/sbin:/sbin", LOG=str(self.log),
                        TEST=str(self.root), REAL=sys.executable, REPO=str(phase.ROOT), PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("BASH_ENV", None)
        for command in ("systemctl", "poweroff", "sync", "sleep"):
            self.stub(command, f'echo "{command} $*" >> "$LOG"')
        self.stub("sudo", '[[ $1 == -n ]] || exit 2; shift; "$@"')
        self.stub("gcloud", 'echo "unexpected gcloud $*" >> "$LOG"; exit 71')
        self.stub("tee", 'exec cat >/dev/null')
        self.stub("timeout", '[[ $1 == --kill-after=5s && ( $2 == 30s || $2 == 10s ) ]] || exit 9; shift 2; exec "$@"')
        self.stub("df", '''
if [[ $1 == -Pk && $2 == /var/tmp ]]; then
    printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\nfixture 209715200 83886080 %s 40%% /\n' \
        "${AVAILABLE_KIB:-125829120}"
else
    exec /bin/df "$@"
fi
''')
        self.stub("nvidia-smi", 'echo "H100 fixture, 81559 MiB, 580.0"')
        self.stub("mktemp", 'exec /usr/bin/mktemp -d "$TEST/job.XXXXXXXX"')
        self.stub("sha256sum", 'exec shasum -a 256 "$@"')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def shell(self, *command, status=0, **env):
        result = subprocess.run(["/bin/bash", *command], cwd=self.root, env={**self.env, **env},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout

    def test_real_or_fixture_pins_modes_and_script_order(self):
        freeze = phase.ROOT / "work/freeze.json"
        if not freeze.is_file():
            make_package(self.work)
            freeze = self.freeze
        lock = read(freeze)
        report = self.cli("emit-scripts", "--freeze", freeze, "--out-dir", self.scripts)
        self.assertEqual(report["scripts"], [str(self.runner), str(self.launcher)])
        for path in (self.runner, self.launcher):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o755)
            self.shell("-n", path)
        runner = self.runner.read_text()
        self.assertEqual(runner.splitlines()[2], 'trap \'shutdown_now "$?"\' EXIT')
        self.assertNotIn("mkfifo", runner)
        self.assertIn("sync && sleep 3 && sudo -n systemctl poweroff", runner)
        for key in ("git_head", "torch_version", "code_sha256", "uv_lock_sha256"):
            self.assertIn(lock[key], runner)
        for member in lock["members"]:
            self.assertIn(f'{member["weights_sha256"]}  work/{member["run"]}/best.pt', runner)
            self.assertIn(member["model_revision"], runner)
        stages = ["tar -xzf ../source.tar.gz", 'chown -R "$(id -u):$(id -g)" .git research',
                  "git checkout --detach", "sha256sum -c - <<'WEIGHTS'", "preflight-freeze --work work --check-runtime",
                  "snapshot_download(repo_id=model, revision=revision", "load_finegrained_fp8_kernel()",
                  "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1", "for order in forward reverse",
                  'read("../reverse.pred.json")[::-1]', 'predict --work work --eval-batch 1 --input ../test.json',
                  '--receipt "$out.receipt.json"', "PHASE_RECEIPT_BEGIN", "PHASE_RECEIPT_END",
                  "write_serial tee /dev/ttyS0 < ../receipt.log"]
        indices = [runner.index(s) for s in stages]
        self.assertEqual(indices, sorted(indices))
        launcher = self.launcher.read_text()
        for option in ("--machine-type=a3-highgpu-1g", "--provisioning-model=SPOT", "--max-run-duration=21600s",
                       "--instance-termination-action=STOP", "--discard-local-ssds-at-termination-timestamp=true",
                       "--boot-disk-type=pd-balanced", "--boot-disk-size=200GB",
                       "--metadata-from-file=startup-script=", "--delete-disks=all --quiet", " ".join(phase.ZONES)):
            self.assertIn(option, launcher)

    def test_exit_trap_on_argument_error_setup_failure_and_explicit_dry_run(self):
        make_package(self.work)
        phase.emit_scripts(self.freeze, self.scripts)
        args = ("--phase", "phase1", "--input-uri", "testp1.json", "--output-name", "pred.json")
        self.shell(self.runner, *args, "--no-poweroff")
        self.assertFalse(self.log.exists())
        self.stub("mktemp", "exit 42")
        for cmd, code in ((("--unknown",), 2), (args, 42)):
            self.shell(self.runner, *cmd, status=code)
            self.assertEqual(self.log.read_text().splitlines(), ["sync ", "sleep 3", "systemctl poweroff"])
            self.log.unlink()

    def prepare_launch(self, *options):
        # 用空提交模拟只读的旧版本，当前验证器只存在于未跟踪的 research/ 下。
        subprocess.run(["git", "init", "-q", "--template="], cwd=self.root, check=True)
        commit = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit",
                  "--no-gpg-sign", "--allow-empty", "-qm"]
        subprocess.run([*commit, "fixture"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        subprocess.run([*commit, "newer"], cwd=self.root, check=True)
        (self.root / "research").mkdir()
        shutil.copy(phase.__file__, self.root / "research")
        lock = make_package(self.work, head)
        phase.emit_scripts(self.freeze, self.scripts, bucket="gs://test-bucket", project="test", zones=["zone-a", "zone-b"])
        for i, name in enumerate(("a41_c41_freeze", "q35_b")):
            with tarfile.open(self.root / f"{name}.tar.gz", "w:gz") as tar:
                for member in lock["members"][2*i:2*i+2]:
                    run = member["run"]
                    tar.add(self.work / run, arcname=Path(run).name if i else "work/" + run)
                if i:
                    tar.add(self.work / "runs/reference", arcname="reference")
                tar.add(self.freeze, arcname="../unexpected.json")
        shutil.copy(self.work / "split.json", self.root)
        write(self.root / "test data.json", [dict(id="x", text="ok", lang="ES")])
        self.stub("uv", r'''
if [[ $1 == run ]]; then shift 2; exec "$@"; fi
echo "uv $*" >> "$LOG"
if [[ $1 == pip ]]; then
    printf 'cache dirs\n%s\n%s\n%s\n' "${HF_HOME:-}" "${UV_CACHE_DIR:-}" "${TMPDIR:-}" >> "$LOG"
fi
''')
        self.stub("gcloud", r'''
echo "$*" >> "$LOG"
case "$1 $2" in
    "storage cp")
        if [[ $3 == gs://* && $4 == gs://* ]]; then cp "$TEST/${3##*/}" "$TEST/${4##*/}" "$5"
        elif [[ $3 == gs://* ]]; then cp "$TEST/${3##*/}" "$4"
        elif [[ $4 == gs://* ]]; then
            if [[ $4 == */run.log && ${FAIL_RUN_LOG:-} == 1 ]]; then
                echo 'run.log upload refused' >&2
                exit 77
            fi
            cp "$3" "$TEST/${4##*/}"
        else cp "$3" "$4" "$TEST/"
        fi ;;
    "compute instances")
        if [[ $3 == list ]]; then
            [[ ${LOOKUP:-} != error ]] || exit 3
            [[ -z ${LOOKUP:-} ]] || echo "$LOOKUP"
            exit 0
        fi
        [[ $3 == create ]] || exit 70
        [[ $* == *--zone=zone-b* ]] || exit 1
        for arg in "$@"; do
            case "$arg" in --metadata-from-file=*) cp "${arg#*=startup-script=}" "$TEST/startup.sh" ;; esac
        done ;;
    *) exit 71 ;;
esac
''')
        modules = self.root / "prefetch"
        integration = modules / "transformers/integrations"
        integration.mkdir(parents=True)
        (modules / "transformers/__init__.py").touch()
        (integration / "__init__.py").touch()
        (modules / "kernels.py").write_text('__version__ = "0.99-fixture"\n')
        (modules / "huggingface_hub.py").write_text('''
import os

def snapshot_download(*, repo_id, revision, allow_patterns):
    assert not os.environ.get("HF_HUB_OFFLINE")
    assert not os.environ.get("TRANSFORMERS_OFFLINE")
    with open(os.environ["LOG"], "a") as log:
        print(f"snapshot {repo_id} {revision}", file=log)
''')
        (integration / "finegrained_fp8.py").write_text('''
import os

def load_finegrained_fp8_kernel():
    assert not os.environ.get("HF_HUB_OFFLINE")
    assert not os.environ.get("TRANSFORMERS_OFFLINE")
    with open(os.environ["LOG"], "a") as log:
        print("load FP8 kernel", file=log)
    return None if "EMPTY_FP8" in os.environ else object()
''')
        self.stub("python", r'''
export PYTHONPATH="$REPO"
if [[ $1 == -m && $2 == track1 ]]; then
    [[ $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 && $7 == 1 ]]
    echo "predict $9" >> "$LOG"
    exec "$REAL" - "$9" "${11}" <<'PREDICT'
import os, sys
from track1.data import read, write
src, out = sys.argv[1:]
label = int("reverse" in src and "FLIP" in os.environ)
write(out, [dict(id=r["id"], label=label) for r in read(src)])
PREDICT
elif [[ $1 == -m && $3 == preflight-freeze ]]; then
    git rev-parse HEAD >> "$LOG"
    cd "$REPO"
    exec "$REAL" -m research.phase_infer_h100 preflight-freeze --work "$OLDPWD/work"
elif [[ $1 == - ]]; then
    body=$(cat)
    if [[ $body == *snapshot_download* ]]; then export PYTHONPATH="$TEST/prefetch:$PYTHONPATH"; fi
    shift
    exec "$REAL" -c "$body" "$@"
else
    exec "$REAL" "$@"
fi
''')
        output = self.shell(self.launcher, "--phase", "phase2", "--input", "test data.json", *options)
        self.assertIn(digest(self.root / "test data.json"), output)
        self.assertIn("gcloud compute instances delete", output)
        self.assertIn("cmp ", output)
        calls = self.log.read_text()
        self.assertNotIn("instances delete", calls)
        self.assertLess(calls.index("--zone=zone-a"), calls.index("--zone=zone-b"))
        self.assertIn("testp2.json", calls)
        return head, output

    def test_launcher_startup_checkout_upload_and_successful_shutdown(self):
        head, launch_output = self.prepare_launch()
        log_uri = next(shlex.split(line)[3] for line in launch_output.splitlines()
                       if line.startswith("gcloud storage cat "))
        self.assertRegex(log_uri, r"^gs://test-bucket/phase_ops/aigc-phase2-[^/]+/results/run\.log$")
        output = self.shell("startup.sh")
        calls = self.log.read_text()
        self.assertIn(f" {log_uri}\n", calls)
        self.assertEqual((self.root / "run.log").read_text(), output)
        install = next(line.split() for line in calls.splitlines() if line.startswith("uv pip install "))
        self.assertEqual(install[5:9], ["--index", "https://download.pytorch.org/whl/cu132",
                                         "--index-strategy", "unsafe-best-match"])
        self.assertEqual([arg for arg in install if arg.startswith("torch")], ["torch==2.15.0+cu132"])
        job = Path(install[4]).parents[2]
        self.assertIn(f"cache dirs\n{job}/hf_cache\n{job}/uv_cache\n{job}/tmp\n", calls)
        for directory in ("hf_cache", "uv_cache", "tmp"):
            self.assertTrue((job / directory).is_dir())
        self.assertLess(calls.index(head), calls.index("snapshot test/model-1"))
        self.assertEqual(calls.count("snapshot test/model-"), 3)
        self.assertIn("load FP8 kernel\npredict ../forward.json\npredict ../reverse.json\npredict ../test.json", calls)
        self.assertIn("kernels version: 0.99-fixture", output)
        self.assertTrue(calls.endswith("systemctl poweroff\n"))
        self.assertIn("PHASE_RECEIPT_END", output)
        prediction = self.root / "prediction.json"
        self.assertIn(digest(prediction), output)
        local = phase.validate_submission(self.root / "test data.json", prediction, freeze=self.freeze, phase="phase2")
        self.assertEqual(read(self.root / "prediction.json.receipt.json"), local)
        self.assertFalse(list(self.root.glob("job.*/unexpected.json")))

    def test_reversed_prediction_mismatch_shuts_down_before_official_predict(self):
        self.prepare_launch()
        self.shell("startup.sh", status=1, FLIP="1")
        calls = self.log.read_text()
        self.assertIn("predict ../reverse.json", calls)
        self.assertNotIn("predict ../test.json", calls)
        self.assertTrue(calls.endswith("systemctl poweroff\n"))
        self.assertFalse((self.root / "prediction.json").exists())

    def test_changed_upload_stops_before_model_download(self):
        self.prepare_launch()
        write(self.root / "testp2.json", [dict(id="other", text="changed")])
        self.shell("startup.sh", status=1)
        calls = self.log.read_text()
        self.assertNotIn("snapshot ", calls)
        self.assertNotIn("predict ../", calls)
        self.assertTrue(calls.endswith("systemctl poweroff\n"))

    def test_empty_fp8_kernel_stops_before_offline_prediction(self):
        self.prepare_launch()
        startup = self.root / "startup.sh"
        startup.write_text(startup.read_text().replace("/dev/ttyS0", "/dev/null"))
        self.stub("tee", 'exec cat > "$TEST/serial.log"')
        output = self.shell("startup.sh", status=1, EMPTY_FP8="1")
        calls = self.log.read_text()
        self.assertIn("load FP8 kernel\n", calls)
        self.assertNotIn("predict ", calls)
        self.assertRegex(calls, r"storage cp [^\n]+/run\.log gs://test-bucket/[^\n]+/results/run\.log\n")
        self.assertEqual((self.root / "run.log").read_text(), output)
        self.assertIn("FP8 kernel 预取未返回内核", output)
        self.assertRegex(output, r"ERR status=1 line=\d+")
        self.assertTrue(output.endswith("H100 EXIT 1\n"))
        self.assertEqual((self.root / "serial.log").read_text(), "".join(output.splitlines(keepends=True)[-80:]))
        self.assertTrue(calls.endswith("systemctl poweroff\n"))

    def test_run_log_upload_failure_preserves_original_status_and_shutdown(self):
        self.prepare_launch()
        self.shell("startup.sh", status=1, EMPTY_FP8="1", FAIL_RUN_LOG="1")
        calls = self.log.read_text().splitlines()
        self.assertRegex(calls[-4], r"^storage cp [^ ]+/run\.log gs://[^ ]+/results/run\.log$")
        self.assertEqual(calls[-3:], ["sync ", "sleep 3", "systemctl poweroff"])
        self.assertFalse((self.root / "run.log").exists())

    def test_run_log_upload_and_shutdown_while_child_keeps_log_open(self):
        self.prepare_launch()
        self.stub("uv", '''
if [[ $1 == pip ]]; then
    /bin/sleep 60 &
    echo "$!" > "$TEST/worker.pid"
fi
''')
        output = self.root / "startup.log"
        # 等待启动脚本本身返回，子进程仍可持有原始输出描述符。
        with output.open("wb") as log, subprocess.Popen(
            ["/bin/bash", "startup.sh"], cwd=self.root, env=self.env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        ) as startup:
            try:
                self.assertEqual(startup.wait(timeout=8), 0, output.read_text())
                os.kill(int((self.root / "worker.pid").read_text()), 0)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(startup.pid, signal.SIGKILL)
        calls = self.log.read_text().splitlines()
        self.assertRegex(calls[-4], r"^storage cp [^ ]+/run\.log gs://[^ ]+/results/run\.log$")
        self.assertEqual(calls[-3:], ["sync ", "sleep 3", "systemctl poweroff"])
        self.assertEqual((self.root / "run.log").read_bytes(), output.read_bytes())
        self.assertTrue(output.read_text().endswith("H100 EXIT 0\n"))

    def test_broken_startup_stdout_allows_log_upload_and_shutdown(self):
        self.prepare_launch()
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as stdout:
            result = subprocess.run(["/bin/bash", "startup.sh"], cwd=self.root,
                                    env={**self.env, "EMPTY_FP8": "1"}, stdout=stdout,
                                    stderr=subprocess.PIPE, text=True, timeout=8)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue((self.root / "run.log").read_text().endswith("H100 EXIT 1\n"))
        self.assertTrue(self.log.read_text().endswith("systemctl poweroff\n"))

    def test_low_space_uses_private_nvme_caches_without_reformatting_existing_fs(self):
        self.prepare_launch()
        startup = self.root / "startup.sh"
        runner = startup.read_text().replace("/dev/disk/by-id/google-local-nvme-ssd-0", str(self.root / "ssd"))
        runner = runner.replace('[[ -b $nvme_device ]]', '[[ -f $nvme_device ]]')
        runner = runner.replace("/mnt/nvme", str(self.root / "nvme"))
        startup.write_text(runner)
        (self.root / "ssd").touch()
        self.stub("findmnt", r'''
echo "findmnt $*" >> "$LOG"
[[ -n $NVME_MOUNT ]] || exit 1
printf '%s\n' "$NVME_MOUNT"
''')
        self.stub("blkid", 'echo "blkid $*" >> "$LOG"; exit "$PROBE_STATUS"')
        for command in ("mkfs.ext4", "mount"):
            self.stub(command, f'echo "{command} $*" >> "$LOG"')
        for probe_status, existing_mount in (("2", None), ("0", None), ("9", self.root / "mounted nvme")):
            with self.subTest(probe_status=probe_status, existing_mount=existing_mount):
                self.log.write_text("")
                cache = (existing_mount or self.root / "nvme") / "phase-cache"
                mount_target = str(existing_mount).replace(" ", r"\x20") if existing_mount else ""
                self.shell("startup.sh", AVAILABLE_KIB="125829119", PROBE_STATUS=probe_status,
                           NVME_MOUNT=mount_target)
                calls = self.log.read_text()
                self.assertTrue(calls.startswith("findmnt "), calls)
                self.assertEqual("\nblkid -p " in calls, existing_mount is None)
                self.assertEqual("\nmkfs.ext4 " in calls, probe_status == "2")
                self.assertEqual("\nmount " in calls, existing_mount is None)
                if existing_mount is None:
                    self.assertIn(f"mount {self.root / 'ssd'} {cache.parent}\n", calls)
                self.assertIn(f"cache dirs\n{cache}/hf\n{cache}/uv\n{cache}/tmp\n", calls)
                self.assertEqual(stat.S_IMODE(cache.stat().st_mode), 0o700)
                self.assertTrue((cache / "tmp").is_dir())

    def test_serial_timeout_runs_after_upload_and_allows_poweroff(self):
        self.prepare_launch()
        startup = self.root / "startup.sh"
        runner = startup.read_text().replace("/dev/ttyS0", "/dev/null")
        self.stub("tee", '''
echo 'serial write started' >> "$LOG"
exec "$REAL" -c 'import time; time.sleep(60)'
''')
        self.stub("timeout", '''
if [[ $1 == --kill-after=5s && $2 == 30s ]]; then shift 2; exec "$@"; fi
[[ $1 == --kill-after=5s && $2 == 10s ]] || exit 9
shift 2
exec "$REAL" - "$@" <<'TIMEOUT'
import os, subprocess, sys

try:
    subprocess.run(sys.argv[1:], timeout=1, check=True)
except subprocess.TimeoutExpired:
    with open(os.environ["LOG"], "a") as log:
        print("serial write timed out", file=log)
    sys.exit(124)
TIMEOUT
''')
        self.stub("sudo", '''
[[ $1 == -n ]] || exit 2
shift
if [[ $1 == /usr/bin/python3 ]]; then echo 'Python serial timeout' >> "$LOG"; fi
exec "$@"
''')
        for has_timeout in (True, False):
            with self.subTest(has_timeout=has_timeout):
                script = runner if has_timeout else runner.replace("command -v timeout", "command -v missing-phase-timeout")
                startup.write_text(script)
                self.log.write_text("")
                self.shell("startup.sh")
                calls = self.log.read_text()
                self.assertLess(calls.index("storage cp prediction.json prediction.json.receipt.json"),
                                calls.index("serial write started"))
                if has_timeout:
                    self.assertIn("serial write started\nserial write timed out\nstorage cp ", calls)
                else:
                    self.assertIn("Python serial timeout\nserial write started\nstorage cp ", calls)
                self.assertTrue(calls.endswith("systemctl poweroff\n"))

    def test_failed_create_prints_cleanup_commands_for_possible_instance_zones(self):
        self.prepare_launch()
        for lookup, zones in (("error", ["zone-a", "zone-b"]), ("zone-other", ["zone-other"])):
            with self.subTest(lookup=lookup):
                self.log.write_text("")
                output = self.shell(self.launcher, "--phase", "phase2", "--input", "test data.json",
                                    status=1, LOOKUP=lookup)
                calls = self.log.read_text().splitlines()
                creates = [line.split() for line in calls if line.startswith("compute instances create ")]
                self.assertEqual(len(creates), 1)
                vm = creates[0][3]
                actual = [shlex.split(line) for line in output.splitlines()
                          if line.startswith("gcloud compute instances delete ")]
                self.assertEqual(actual, [["gcloud", "compute", "instances", "delete", vm, "--project=test",
                                           f"--zone={zone}", "--delete-disks=all", "--quiet"] for zone in zones])
                self.assertFalse(any(line.startswith("compute instances delete ") for line in calls))

    def test_output_named_local_receipt_is_downloaded_and_verified_without_collision(self):
        name = "local.receipt.json"
        _, output = self.prepare_launch("--output-name", name)
        self.shell("startup.sh")
        verify = [line for line in output.splitlines() if line.startswith(
            ("mkdir ", "gcloud storage cp ", "uv run ", "cmp "))]
        self.assertEqual(len(verify), 4)
        prediction = shlex.split(verify[-2])
        prediction = self.root / prediction[prediction.index("--output") + 1]
        remote, local = (self.root / path for path in shlex.split(verify[-1])[1:])
        self.assertEqual(prediction.name, name)
        self.assertEqual(local.name, f"{name}.receipt.json")
        self.assertEqual(len({prediction, remote, local}), 3)
        self.shell("-c", "set -e\n" + "\n".join(verify))
        self.assertEqual(read(prediction), [{"id": "x", "label": 0}])
        self.assertEqual(local.read_bytes(), remote.read_bytes())

    def test_invalid_output_names_are_rejected_before_launch(self):
        make_package(self.work)
        phase.emit_scripts(self.freeze, self.scripts)
        for name in ("../prediction.json", "dir/prediction.json", "prediction", "a" * 238 + ".json", "Blind.json"):
            with self.subTest(name=name):
                self.shell(self.launcher, "--phase", "phase1", "--output-name", name, status=2)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()

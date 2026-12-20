"""用合成文本、CPU 模型和命令桩检验 Stage 0 的回放及停机流程。"""

import contextlib
import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from research import phase_infer_h100 as phase
from research import stage0_diag_h100 as stage0
from track1.data import digest, read, write

MODELS = ("Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen3.5-4B-Base", "BAAI/bge-m3")
FAMILIES = ("qwen4-35b-fp8", "qwen4-35b-fp8", "qwen3.5-4b", "bge-m3")
RUSSIAN = "Поезд приехал в город и привёз много новых писем. "
SPANISH = "El tren llegó con los niños para que las familias puedan hablar. "
ENGLISH = "The train was there and with their friends at noon. "


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


class StageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.freeze = self.work / "freeze.json"
        self.input = self.root / "test data.json"
        self.scores = self.root / "fixture scores"
        self.results = self.root / "results"
        self.baseline = self.root / "archive V1.json"

    def make_lock(self, head="a" * 40):
        split_path = self.work / "split.json"
        write(split_path, dict(source_sha256="b" * 64, groups={}))
        members, manifest = [], []
        for i, (alias, model, family) in enumerate(zip(stage0.ALIASES, MODELS, FAMILIES, strict=True)):
            run = f"runs/member-{i}"
            folder = self.work / run
            write(folder / "config.json", dict(alias=alias, family=family, tokens=4, layout="contiguous"))
            write(folder / "dev_predictions.json", [i])
            (folder / "best.pt").write_bytes(bytes([i]))
            common = dict(run=run, config_sha256=digest(folder / "config.json"),
                          weights_sha256=digest(folder / "best.pt"))
            manifest.append(dict(common, dev_sha256=digest(folder / "dev_predictions.json")))
            revision = str(max(1, i)) * 40
            members.append(dict(common, model=model, model_revision=revision, inference=dict(batch=1)))
        spec = dict(members=manifest, temperatures=[1] * 4, bias=[0] * 3, weights=[.25] * 4,
                    split_sha256=digest(split_path))
        code = {p.name: digest(p) for p in (phase.ROOT / "track1").glob("*.py")}
        pilot = "research/track1_triplet_pilot.py"
        code[pilot] = digest(phase.ROOT / pilot)
        lock = dict(ensemble=spec, ensemble_sha256=phase.fingerprint(spec), members=members, git_head=head,
                    torch_version="2.15.0+cu132", device="cuda:0", autocast="bf16", split_sha256=digest(split_path),
                    source_sha256="b" * 64, code_sha256=phase.fingerprint(code), uv_lock_sha256=digest(phase.ROOT / "uv.lock"))
        lock["inference_sha256"] = phase.fingerprint(lock)
        write(self.freeze, lock)
        return lock

    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            stage0.main(list(map(str, args)))
        return output.getvalue()


class LanguageTests(unittest.TestCase):
    def test_language_routing_and_tag_precedence(self):
        for text, lang, expected in (
            (RUSSIAN * 3, None, ("ru", "thirds_unanimous")),
            (SPANISH * 3, "zzz", ("es", "thirds_unanimous")),
            (ENGLISH * 3, " ", ("en", "fallback_GA")),
            ("?!?", 17, ("unknown", "fallback_GA")),
            ("", None, ("unknown", "short")),
            ("да", None, ("unknown", "short")),
            ("я" * 40 + "中" * 40 + "ي" * 40, None, ("mixed", "fallback_GA")),
            (RUSSIAN * 3, " EN ", ("en", "tag")),
            ("x", " eS\n", ("es", "tag")),
        ):
            with self.subTest(lang=lang, expected=expected):
                self.assertEqual(stage0.detect_lang_thirds(text, lang), expected)
        for tag in ("ar", "de", "en", "fr", "pt", "ru", "zh"):
            self.assertEqual(stage0.detect_lang_thirds(SPANISH * 3, tag.upper()), (tag, "tag"))

    def test_character_thirds_use_two_distinct_boundaries(self):
        with patch.object(stage0, "language_bucket", return_value="es") as bucket:
            self.assertEqual(stage0.detect_lang_thirds("你bcdefgh"), ("es", "thirds_unanimous"))
            self.assertEqual([call.args[0] for call in bucket.call_args_list], ["你b", "cde", "fgh"])


class ScoreTests(StageTest):
    def test_single_tokenization_contiguous_prefix_suffix_and_fp32_scores(self):
        import torch

        from track1.network import windows

        self.make_lock()
        rows = [dict(id=1, text="abcdefgh"), dict(id="1", text="abc"), dict(id="二", text="ab"),
                dict(id=4, text="")]
        write(self.input, rows)
        forwards, tokenized = {}, {}
        instances = []
        test = self

        class TinyTokenizer:
            bos_token_id, cls_token_id, eos_token_id, sep_token_id, pad_token_id = None, 101, 102, 0, None

            def __init__(self, alias=None):
                self.alias = alias
                if alias == "B":
                    self.eos_token_id, self.sep_token_id, self.pad_token_id = None, 103, 0

            def __call__(self, text, *, add_special_tokens, verbose, return_offsets_mapping=False):
                test.assertFalse(add_special_tokens or verbose)
                ids = [ord(c) for c in text]
                if not return_offsets_mapping:
                    tokenized.setdefault(self.alias, []).append(text)
                return dict(input_ids=ids, offset_mapping=[(i, i + 1) for i in range(len(text))])

        def tokenizer(cfg, *, local_files_only):
            self.assertTrue(local_files_only)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            return TinyTokenizer(cfg["alias"])

        class Detector:
            def __init__(self, cfg, device, *, local_files_only):
                test.assertEqual(device.type, "cpu")
                test.assertTrue(local_files_only)
                test.assertTrue(all(ref() is None for ref in instances))
                self.calls = forwards[cfg["alias"]] = []
                self.evaluating = False
                instances.append(weakref.ref(self))

            def eval(self):
                self.evaluating = True

            def __call__(self, ids, mask):
                test.assertTrue(self.evaluating and torch.is_inference_mode_enabled())
                test.assertEqual(ids.shape, mask.shape)
                test.assertEqual(ids.shape[0], 1)
                test.assertTrue(mask.bool().all().item())
                self.calls.append(ids[0].tolist())
                return torch.tensor([[0.13, -0.7, 0.31]], dtype=torch.bfloat16), None, None

        restored = []

        def restore_model(model, weights):
            restored.append(weights)

        with (patch.dict(os.environ), patch("track1.network.tokenizer", tokenizer),
              patch("track1.network.Detector", Detector), patch("torch.load", return_value={}) as load,
              patch("track1.train.restore", restore_model), patch.object(phase, "preflight_freeze") as preflight):
            cli_args = ("score-members", "--work", self.work, "--input", self.input, "--out-dir", self.scores)
            self.cli(*cli_args, "--skip-runtime-check")
            preflight.assert_not_called()
            self.assertEqual(restored, [{}] * 4)
            self.assertEqual(load.call_count, 4)
            self.assertEqual(load.call_args.kwargs, dict(map_location="cpu", weights_only=True))

        logits = torch.tensor([0.13, -0.7, 0.31], dtype=torch.bfloat16).float()
        keys = {"id", "token_len", "room", "truncated", "logits", "probs", "suffix_logits", "suffix_probs"}
        for alias, family in zip(stage0.ALIASES, FAMILIES, strict=True):
            tok = TinyTokenizer(alias)
            expected = []
            room = 2 if alias == "B" else 3
            for row in rows:
                text = row["text"]
                prefix, _ = windows(tok, text, 4, family, layout="contiguous")
                expected.extend(prefix)
                if len(text) > room:
                    start = [101] if alias == "B" else []
                    end = [103] if alias == "B" else [102]
                    expected.append(start + list(map(ord, text[-room:])) + end)
            self.assertEqual(forwards[alias], expected)
            self.assertEqual(tokenized[alias], [row["text"] for row in rows])
            records = stage0.read_scores(self.scores / f"{alias}.jsonl", rows)
            for row, record in zip(rows, records, strict=True):
                length = len(row["text"])
                self.assertEqual(record.keys(), keys)
                self.assertEqual((record["token_len"], record["room"], record["truncated"]), (length, room, length > room))
                self.assertEqual(record["logits"], logits.tolist())
                self.assertEqual(record["probs"], logits.softmax(-1).tolist())
                self.assertEqual(record["suffix_logits"], logits.tolist() if length > room else None)
                self.assertEqual(record["suffix_probs"], logits.softmax(-1).tolist() if length > room else None)

    def test_batch_and_runtime_gate(self):
        for wrong in (2, 0, True, 1.):
            with self.subTest(batch=wrong), self.assertRaisesRegex(ValueError, "eval-batch"):
                stage0.score_members(self.work, self.input, self.scores, eval_batch=wrong)
        with (patch.dict(os.environ),
              patch.object(phase, "preflight_freeze", side_effect=ValueError("fixture preflight")) as preflight,
              self.assertRaisesRegex(ValueError, "fixture preflight")):
            stage0.score_members(self.work, self.input, self.scores)
        preflight.assert_called_once_with(self.work, runtime=True)


class CombineFixture(StageTest):
    def make_scores(self):
        self.rows = [dict(id=1, text="x", lang=" RU "), dict(id="1", text=SPANISH * 3),
                     dict(id=3, text=RUSSIAN * 3, lang="en"), dict(id=4, text="?"),
                     dict(id="5", text=RUSSIAN * 3)]
        write(self.input, self.rows)
        self.prediction = [dict(id=row["id"], label=label) for row, label in zip(self.rows, (0, 0, 0, 2, 0), strict=True)]
        write(self.baseline, self.prediction)
        self.records = {}
        for alias in stage0.ALIASES:
            common = [.97, .02, .01] if alias == "B" else [.35, .60, .05]
            first = 3 if alias == "B" else 3072
            third = 4 if alias == "A41" else 3
            probs = (common, common, [.51, .01, .48], [.1, .1, .8], [.8, .1, .1])
            suffix = ([0., 0., 1.], None, [.01, .01, .98], None, None)
            self.records[alias] = [dict(id=row["id"], room=3, token_len=n, truncated=n > 3,
                                        probs=p, suffix_probs=s if n > 3 else None)
                                   for row, n, p, s in zip(self.rows, (first, 3, third, 1, 2), probs, suffix, strict=True)]
            write_jsonl(self.scores / f"{alias}.jsonl", self.records[alias])


class CombineTests(CombineFixture):
    def setUp(self):
        super().setUp()
        self.lock = self.make_lock()
        self.make_scores()

    def combine(self, *, baseline=None):
        return stage0.combine_scores(self.input, self.scores, self.freeze, self.results, baseline=baseline)

    def test_predictions_weights_summary_and_deterministic_submission_zips(self):
        from track1.ensemble import mix

        with patch("track1.ensemble.mix", wraps=mix) as mixture:
            summary = self.combine(baseline=self.baseline)
        self.assertEqual(summary, read(self.results / "diag_summary.json"))
        self.assertEqual(summary["input_sha256"], digest(self.input))
        self.assertEqual(summary["freeze_inference_sha256"], self.lock["inference_sha256"])
        self.assertIs(summary["baseline_exact_match"], True)
        self.assertEqual(summary["n"], 5)
        self.assertEqual(summary["route_breakdown"], dict(ru=2, es=1, GA=2, U_total=3, by_language={
            "ru": {"tag": 1, "thirds_unanimous": 1}, "es": {"thirds_unanimous": 1},
            "en": {"tag": 1}, "unknown": {"short": 1}}))

        want = {
            "replay_v1": [0, 0, 0, 2, 0], "candidate_U": [1, 1, 0, 2, 0],
            "candidate_headtail_GA": [2, 0, 2, 2, 0], "candidate_U_headtail": [2, 1, 2, 2, 0],
        }
        archive_hashes = {}
        for name, labels in want.items():
            prediction_path = self.results / f"{name}.json"
            predictions = read(prediction_path)
            self.assertEqual([p["id"] for p in predictions], [row["id"] for row in self.rows])
            self.assertEqual([p["label"] for p in predictions], labels)
            self.assertEqual(summary["candidates"][name]["output_sha256"], digest(prediction_path))
            archive_path = self.results / f"{name}.zip"
            with ZipFile(archive_path) as archive:
                self.assertEqual(archive.namelist(), ["prediction.json"])
                self.assertEqual(archive.read("prediction.json"), prediction_path.read_bytes())
            archive_hashes[name] = digest(archive_path)

        ga, u = [.25] * 4, [1 / 3, 1 / 3, 1 / 3, 0.]
        calls = [c.args for c in mixture.call_args_list]
        self.assertEqual([c[1] for c in calls], [*(ga, u, ga, u) * 2, *[ga] * 8, ga, u, ga, u])
        self.assertTrue(all(c[2:] == ([1] * 4, [0] * 3) for c in calls))
        self.assertEqual(calls[4][0], calls[6][0])
        self.assertEqual(calls[8][0][1:], calls[10][0][1:])
        self.assertEqual(calls[10][0][0][0], [.26, .01, .73])
        self.assertEqual(read(self.results / "replay_v1.json"), self.prediction)

        stats = summary["token_length_stats"]["A41"]
        self.assertEqual({k: stats[k] for k in ("p50", "p75", "max", "truncated_count", "truncated_share", "over_3071_count")},
                         dict(p50=3, p75=4, max=3072, truncated_count=2, truncated_share=.4, over_3071_count=1))
        self.assertAlmostEqual(stats["p90"], 1844.8)
        self.assertAlmostEqual(stats["p95"], 2458.4)
        expected_rates = dict(all=2 / 5, routed_ru=1 / 2, routed_es=1., other_GA=0., truncated=1 / 2, short=1 / 3)
        for name, rate in expected_rates.items():
            rates = summary["member_disagreement"][name]["rates"]
            self.assertEqual(len(rates), 6)
            self.assertEqual(rates["A41/B"], rate)
            self.assertEqual(rates["A41/C41"], 0.)
        combined = summary["candidates"]["candidate_U_headtail"]
        self.assertEqual(combined["class_counts"], dict(HWT=1, LGT=1, HLT=3))
        self.assertEqual(combined["flips_vs_v1"], dict(total=3, ru=1, es=1, other_GA=1, truncated=2, short=1,
                         transitions={"0->1": 1, "0->2": 2, "1->0": 0, "1->2": 0, "2->0": 0, "2->1": 0}))

        self.assertIsNone(self.combine()["baseline_exact_match"])
        self.assertEqual({name: digest(self.results / f"{name}.zip") for name in want}, archive_hashes)

    def test_replay_matches_predict_ensemble_for_explicit_ru_es_tags(self):
        from track1 import ensemble

        spec = self.lock["ensemble"]
        spec.update(version=2, weights=[.2, .4, .2, .2], routing={
            "tag_normalization": ensemble.ROUTE_NORMALIZATION, "fallback": ensemble.ROUTE_FALLBACK,
            "routes": {lang: {"weights": [.5, 0., .25, .25]} for lang in ("ru", "es")},
        })
        self.lock["ensemble_sha256"] = phase.fingerprint(spec)
        self.lock["inference_sha256"] = phase.fingerprint({k: v for k, v in self.lock.items() if k != "inference_sha256"})
        write(self.freeze, self.lock)
        self.rows[1]["lang"] = " Es "
        self.rows[4]["text"] = RUSSIAN * 4
        write(self.input, self.rows)
        scores_by_run = {}
        for alias, member, probs in zip(stage0.ALIASES, spec["members"],
                                       ([.6, .4, 0.], [0., 1., 0.], [.65, .35, 0.], [.65, .35, 0.]), strict=True):
            records = self.records[alias]
            for i in (0, 1, 4):
                records[i]["probs"] = probs
            write_jsonl(self.scores / f"{alias}.jsonl", records)
            scores_by_run[self.work / member["run"]] = {
                row["text"]: record["probs"] for row, record in zip(self.rows, records, strict=True)
            }

        def predict(run, rows, device, *, single):
            return [scores_by_run[run][row["text"]] for row in rows]

        mix = ensemble.mix
        mixed = []

        def capture_mix(*args):
            result = mix(*args)
            mixed.append(result.tobytes())
            return result

        with patch("track1.ensemble.predict_rows", side_effect=predict):
            expected = ensemble.predict_ensemble(self.work, spec, self.rows, "cpu")
        with patch("track1.ensemble.mix", side_effect=capture_mix):
            self.combine()
        self.assertEqual(b"".join(mixed[::len(stage0.CANDIDATES)]), expected.tobytes())
        self.assertEqual(expected.argmax(axis=1).tolist(), [0, 0, 0, 2, 1])
        self.assertEqual(read(self.results / "replay_v1.json"), [
            dict(id=row["id"], label=int(label)) for row, label in zip(self.rows, expected.argmax(axis=1), strict=True)
        ])

    def test_probability_vector_requires_normalized_probabilities(self):
        for value in ([-1, 2, 3], [-.125, .5, .625], [1.125, 0, 0], [.5, .3, .198], [.5, .3, .202]):
            with self.subTest(value=value):
                self.assertFalse(stage0.probability_vector(value))
        for value in ([0, 1, 0], [.5, .3, .1995], [.5, .3, .2005]):
            with self.subTest(value=value):
                self.assertTrue(stage0.probability_vector(value))

    def test_replay_mismatch_counts_type_label_and_missing_rows_before_writing(self):
        bad = [dict(row) for row in self.prediction]
        bad[1]["label"] = 2
        write(self.baseline, bad)
        with self.assertRaisesRegex(ValueError, "1 行不同"):
            self.combine(baseline=self.baseline)
        self.assertFalse(self.results.exists())
        bad[0]["id"] = True
        bad[2]["label"] = 0.0
        write(self.baseline, bad[:-1])
        with self.assertRaisesRegex(ValueError, "4 行不同"):
            self.combine(baseline=self.baseline)

    def test_strict_score_rows_and_aliases(self):
        a41 = self.scores / "A41.jsonl"
        original = self.records["A41"]
        for records, message in (
            (original[:-1], "有且仅有 5 行"), (original + [original[0]], "有且仅有 5 行"),
            (original[::-1], "id 类型或顺序"), ([dict(original[0], id=True), *original[1:]], "id 类型或顺序"),
            ([dict(original[0], id="1"), *original[1:]], "id 类型或顺序"),
            ([dict(original[0], probs=[.5, .5]), *original[1:]], "probs 须含三个"),
            ([dict(original[0], probs=[True, 0, 0]), *original[1:]], "probs 须含三个"),
            ([dict(original[0], probs=[float("inf"), 0, 0]), *original[1:]], "非法常量"),
            ([dict(original[0], suffix_probs=None), *original[1:]], "suffix_probs 须含三个"),
            ([dict(original[0], truncated=False), *original[1:]], "截断标记无效"),
        ):
            with self.subTest(message=message):
                write_jsonl(a41, records)
                with self.assertRaisesRegex(ValueError, message):
                    self.combine()
        self.assertFalse(self.results.exists())
        broken = dict(self.lock, members=self.lock["members"][::-1])
        with self.assertRaisesRegex(ValueError, "A41"):
            stage0.frozen_members(broken)
        with self.assertRaisesRegex(ValueError, "四个冻结成员"):
            stage0.frozen_members(dict(self.lock, members=self.lock["members"][:3]))

    def test_empty_disagreement_slice(self):
        write(self.input, [self.rows[2]])
        for alias in stage0.ALIASES:
            write_jsonl(self.scores / f"{alias}.jsonl", [self.records[alias][2]])
        summary = self.combine()
        self.assertEqual(summary["member_disagreement"]["routed_es"]["n"], 0)
        self.assertIsNone(summary["member_disagreement"]["routed_es"]["rates"]["A41/B"])

class ScriptTests(CombineFixture):
    def setUp(self):
        super().setUp()
        self.scripts = self.work / "stage0_ops"
        self.runner = self.scripts / "run_stage0_diag_h100.sh"
        self.launcher = self.scripts / "launch_stage0_h100.sh"
        self.log = self.root / "calls.log"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = dict(os.environ, PATH=f"{self.bin}:/usr/bin:/bin:/usr/sbin:/sbin", LOG=str(self.log),
                        TEST=str(self.root), REAL=sys.executable, REPO=str(phase.ROOT), PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("BASH_ENV", None)
        for command in ("systemctl", "poweroff", "sync", "sleep"):
            self.stub(command, f'echo "{command} $*" >> "$LOG"')
        self.stub("sudo", '[[ $1 == -n ]]; shift; exec "$@"')
        self.stub("gcloud", 'echo "unexpected gcloud $*" >> "$LOG"; exit 71')
        self.stub("timeout", r'''
echo "timeout $1 $2 $3" >> "$LOG"
shift 2
if [[ $1 == cat && ${BLOCK_LOG_REPLAY:-0} == 1 ]]; then exit 124; fi
exec "$@"
''')
        self.stub("tee", '[[ $1 == /dev/null ]]; exec cat > "$TEST/serial.log"')
        self.stub("mktemp", 'exec /usr/bin/mktemp -d "$TEST/job.XXXXXXXX"')
        self.stub("df", 'printf "Filesystem blocks Used Available Capacity Mounted\nfixture 999999999 0 999999999 0%% /\n"')
        self.stub("nvidia-smi", 'echo "H100 fixture"')
        self.stub("sha256sum", 'exec shasum -a 256 "$@"')
        self.stub("chown", 'echo "chown $*" >> "$LOG"')

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n", encoding="utf-8")
        path.chmod(0o755)

    def shell(self, *args, status=0, **env):
        proc = subprocess.run(["/bin/bash", *args], cwd=self.root, env={**self.env, **env},
                              capture_output=True, text=True, timeout=40)
        self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
        return proc.stdout + proc.stderr

    def test_script_pins_safety_and_no_poweroff_mode(self):
        lock = self.make_lock()
        report = json.loads(self.cli("emit-scripts", "--freeze", self.freeze, "--out-dir", self.scripts))
        self.assertEqual(report["scripts"], [str(self.runner), str(self.launcher)])
        for path in (self.runner, self.launcher):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o755)
            self.shell("-n", path)
        runner = self.runner.read_text()
        self.assertEqual(runner.splitlines()[2], 'trap \'shutdown_now "$?"\' EXIT')
        self.assertNotIn("mkfifo", runner)
        for fragment in (
            'exec 3>&1 4>&2 >>"$run_log" 2>&1', 'gcloud storage cp --if-generation-match=0 "$run_log" "${upload%/}/"',
            'tail -n 80 "$run_log" 2>/dev/null | write_serial tee /dev/ttyS0 >/dev/null 2>&1 || true',
            'sudo -n timeout --kill-after=5s 10s',
            'sync && sleep 3 && sudo -n systemctl poweroff || sudo -n poweroff || exit 1',
            'tar -xzf ../source.tar.gz\n    chown -R "$(id -u):$(id -g)" .git research',
            '--index "https://download.pytorch.org/whl/$cuda_index"', '--index-strategy unsafe-best-match',
            '"torch==$torch_version"', lock["inference_sha256"], 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
            'STAGE0_RECEIPT_BEGIN', 'STAGE0_RECEIPT_END',
        ):
            self.assertIn(fragment, runner)
        launcher = self.launcher.read_text()
        for flag in ("--machine-type=a3-highgpu-1g", "--provisioning-model=SPOT", "--max-run-duration=5400s",
                     "--no-restart-on-failure", "--instance-termination-action=STOP", "--boot-disk-type=pd-balanced",
                     "--boot-disk-size=200GB", "--boot-disk-auto-delete", "--discard-local-ssds-at-termination-timestamp=true",
                     "--scopes=storage-rw", "--delete-disks=all --quiet"):
            self.assertIn(flag, launcher)
        self.assertNotIn("21600s", launcher)
        self.shell(self.runner, "--no-poweroff", "--input-uri", "input.json")
        self.shell(self.runner, "--no-poweroff", "--input-uri", "input.json", "--baseline-uri", "base.json", status=2)
        self.assertFalse(self.log.exists())

    def prepare_launch(self):
        subprocess.run(["git", "init", "-q", "--template="], cwd=self.root, check=True)
        commit = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit",
                  "--no-gpg-sign", "--allow-empty", "-qm"]
        subprocess.run([*commit, "frozen"], cwd=self.root, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.root, text=True).strip()
        subprocess.run([*commit, "newer"], cwd=self.root, check=True)
        tools = self.root / "research"
        tools.mkdir()
        for module in (phase, stage0):
            shutil.copy(module.__file__, tools)
        lock = self.make_lock(head)
        self.make_scores()
        stage0.emit_scripts(self.freeze, self.scripts)
        bucket = self.root / "bucket"
        bucket.mkdir()
        shutil.copy(self.work / "split.json", bucket)
        for i, name in enumerate(("a41_c41_freeze", "q35_b")):
            with tarfile.open(bucket / f"{name}.tar.gz", "w:gz") as tar:
                for member in lock["members"][2 * i:2 * i + 2]:
                    run = member["run"]
                    tar.add(self.work / run, arcname=run)

        self.stub("uv", r'''
if [[ $1 == run ]]; then shift 2; exec "$@"; fi
echo "uv $*" >> "$LOG"
''')
        self.stub("gcloud", r'''
echo "$*" >> "$LOG"
bucket_path() { printf '%s/bucket/%s\n' "$TEST" "${1#gs://*/}"; }
case "$1 $2" in
    "storage cp")
        shift 2
        if [[ $1 == --if-generation-match=0 ]]; then
            shift
            [[ ${CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED:-} == False && ${!#} == gs://*/ ]]
        elif [[ $1 == scores.tar.gz || $1 == */run.log ]]; then
            exit 72
        fi
        if [[ $1 == gs://* ]]; then
            cp "$(bucket_path "$1")" "$2"
        elif [[ $2 == gs://* && $2 != */ ]]; then
            dest=$(bucket_path "$2")
            mkdir -p "$(dirname "$dest")"
            cp "$1" "$dest"
        else
            dest=$(bucket_path "${!#}")
            mkdir -p "$dest"
            while (( $# > 1 )); do
                cp "$1" "$dest/"
                if [[ $1 == */run.log && ${FAIL_LOG_UPLOAD:-0} == 1 ]]; then exit 77; fi
                shift
            done
        fi ;;
    "compute instances")
        if [[ $3 == list ]]; then exit 0; fi
        [[ $3 == create ]] || exit 70
        [[ $* == *--zone=us-central1-b* ]] || exit 1
        for arg in "$@"; do
            case "$arg" in --metadata-from-file=*) cp "${arg#*=startup-script=}" "$TEST/startup.sh" ;; esac
        done ;;
    *) exit 71 ;;
esac
''')
        prefetch = self.root / "prefetch"
        integrations = prefetch / "transformers" / "integrations"
        integrations.mkdir(parents=True)
        (prefetch / "kernels.py").write_text("__version__ = 'fixture'\n")
        (prefetch / "transformers/__init__.py").touch()
        (integrations / "__init__.py").touch()
        (prefetch / "huggingface_hub.py").write_text('''
import os

def snapshot_download(*, repo_id, revision, allow_patterns):
    assert not os.environ.get("HF_HUB_OFFLINE")
    assert len(revision) == 40 and "*.safetensors" in allow_patterns
    with open(os.environ["LOG"], "a") as log:
        print(f"snapshot {repo_id}", file=log)
''')
        (integrations / "finegrained_fp8.py").write_text('''
import os

def load_finegrained_fp8_kernel():
    assert not os.environ.get("TRANSFORMERS_OFFLINE")
    with open(os.environ["LOG"], "a") as log:
        print("prefetch FP8", file=log)
    return object()
''')
        self.stub("python", r'''
export PYTHONPATH="$REPO"
case "$1 ${2:-} ${3:-}" in
    "-m track1 predict")
        [[ $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 && $7 == 1 ]]
        echo "predict $9" >> "$LOG"
        exec "$REAL" - "$9" "${11}" <<'PREDICT'
import sys
from track1.data import read, write
source, target = sys.argv[1:]
write(target, [dict(id=row["id"], label=row["id"] - 1) for row in read(source)])
PREDICT
        ;;
    "-m research.phase_infer_h100 preflight-freeze")
        [[ $* == *--check-runtime ]]
        git rev-parse HEAD >> "$LOG"
        job=$PWD
        cd "$REPO"
        exec "$REAL" -m research.phase_infer_h100 preflight-freeze --work "$job/work" ;;
    "-m research.stage0_diag_h100 score-members")
        [[ $HF_HUB_OFFLINE == 1 && $TRANSFORMERS_OFFLINE == 1 && $* == *--eval-batch\ 1 ]]
        echo 'score-members' >> "$LOG"
        if [[ ${SCORE_STATUS:-0} != 0 ]]; then echo 'synthetic scoring failure'; exit "$SCORE_STATUS"; fi
        cp -R "$TEST/fixture scores" "$9"
        ;;
    "-m research.stage0_diag_h100 combine-scores")
        echo 'combine-scores' >> "$LOG"
        exec "$REAL" "$@" ;;
    "- "*)
        body=$(cat)
        if [[ $body == *snapshot_download* ]]; then export PYTHONPATH="$TEST/prefetch:$PYTHONPATH"; fi
        shift
        exec "$REAL" -c "$body" "$@" ;;
    *) exec "$REAL" "$@" ;;
esac
''')
        return head

    def launch(self, *, baseline=True):
        args = ("--baseline", self.baseline) if baseline else ()
        output = self.shell(self.launcher, "--input", self.input, *args)
        log_uri = next(shlex.split(line)[3] for line in output.splitlines() if line.startswith("gcloud storage cat "))
        root = self.root / "bucket" / log_uri.split("/", 3)[3].removesuffix("/run.log")
        self.assertRegex(log_uri, r"^gs://aigc-track1-f18945d2/stage0_ops/aigc-stage0-[^/]+/run\.log$")
        self.assertIn("--delete-disks=all --quiet", output)
        self.assertIn("python -m research.stage0_diag_h100 combine-scores", output)
        self.assertIn("cmp ", output)
        return root, output

    def test_stubbed_launch_startup_receipt_and_shutdown(self):
        head = self.prepare_launch()
        upload, launch_output = self.launch()
        startup = self.root / "startup.sh"
        self.assertIn(digest(self.baseline), startup.read_text())
        self.assertIn(digest(self.input), launch_output)
        download = next(shlex.split(line) for line in launch_output.splitlines() if line.startswith("gcloud storage cp "))
        self.assertTrue(all(arg.startswith(phase.BUCKET + "/stage0_ops/") for arg in download[3:-2]), download)
        self.assertEqual(len(download[3:-2]), 6)
        with tarfile.open(upload / "source.tar.gz") as archive:
            self.assertIn(".git/shallow", archive.getnames())
            for name in ("phase_infer_h100.py", "stage0_diag_h100.py"):
                self.assertEqual(archive.extractfile(f"research/{name}").read(), (phase.ROOT / "research" / name).read_bytes())

        output = self.shell(startup)
        calls = self.log.read_text()
        self.assertNotIn("instances delete", calls)
        self.assertLess(calls.index("--zone=us-central1-a"), calls.index("--zone=us-central1-b"))
        self.assertIn("--max-run-duration=5400s", calls)
        self.assertRegex(calls, r"(?m)^chown -R \d+:\d+ \.git research$")
        self.assertLess(calls.index("chown -R "), calls.index("uv venv "))
        self.assertLess(calls.index(head), calls.index("snapshot Qwen/Qwen4"))
        self.assertEqual(calls.count("\nsnapshot "), 3)
        self.assertIn("prefetch FP8\npredict ../forward.json\npredict ../reverse.json\nscore-members\ncombine-scores", calls)
        self.assertIn('"baseline_exact_match":true', output)
        self.assertIn(digest(upload / "scores.tar.gz"), output)
        self.assertIn("=== STAGE0_RECEIPT_BEGIN ===", output)
        self.assertIn("=== STAGE0_RECEIPT_END ===", output)
        self.assertEqual((upload / "run.log").read_text(), output)
        self.assertTrue(calls.endswith("systemctl poweroff\n"))
        self.assertEqual(read(upload / "replay_v1.json"), self.prediction)
        self.assertIn("--index-strategy unsafe-best-match torch==2.15.0+cu132", calls)
        with tarfile.open(upload / "scores.tar.gz") as archive:
            self.assertEqual({Path(name).name for name in archive.getnames() if name.endswith(".jsonl")},
                             {f"{alias}.jsonl" for alias in stage0.ALIASES})

    def test_failures_upload_log_before_bounded_replay_and_serial_and_preserve_status(self):
        self.prepare_launch()
        upload, _ = self.launch(baseline=False)
        self.assertFalse((upload / "baseline_prediction.json").exists())
        startup = self.root / "startup.sh"
        startup.write_text(startup.read_text().replace("/dev/ttyS0", "/dev/null"))
        output = self.shell(startup, status=42, SCORE_STATUS="42", FAIL_LOG_UPLOAD="1", BLOCK_LOG_REPLAY="1")
        self.assertNotIn("H100 EXIT 42", output)
        self.assertIn("synthetic scoring failure", (upload / "run.log").read_text())
        self.assertIn("H100 EXIT 42", (self.root / "serial.log").read_text())
        self.assertFalse((upload / "scores.tar.gz").exists())
        calls = self.log.read_text()
        order = [calls.index(s) for s in ("timeout --kill-after=5s 30s gcloud", "/run.log gs://",
                                          "timeout --kill-after=5s 10s cat", "timeout --kill-after=5s 10s tee",
                                          "systemctl poweroff")]
        self.assertEqual(order, sorted(order))

    def test_all_launcher_hashes_are_checked_before_upload(self):
        self.prepare_launch()
        for path in (self.runner, self.freeze, self.root / "research/stage0_diag_h100.py",
                     self.root / "research/phase_infer_h100.py"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                try:
                    output = self.shell(self.launcher, "--input", self.input, status=1)
                    self.assertIn("重新执行 emit-scripts", output)
                finally:
                    path.write_bytes(original)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()

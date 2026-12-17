import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research import benchmark_h100_q4 as benchmark
from research import h100_48h_queue as queue
from track1.data import digest, read, write
from track1.ensemble import predict_ensemble, validate_mix, validate_routing


def score(confusion):
    confusion = np.asarray(confusion)
    return dict(confusion=confusion.tolist(),
                errors={"HWT->HLT": int(confusion[0, 2]), "HLT->HWT": int(confusion[2, 0])})


def scores(full, normalized=None):
    return dict(full=score(full), format=score(full if normalized is None else normalized))


class C41Tests(unittest.TestCase):
    def setUp(self):
        self.base = np.array([[988, 7, 5], [6, 988, 6], [12, 1, 987]])
        self.perfect = np.eye(3, dtype=int) * 1000

    def test_positive_delta_and_exact_update_count(self):
        for updates, expected in ((5761, "C73"), (5760, "A73"), (None, "A73"), (5761., "A73")):
            with self.subTest(updates=updates):
                report = queue.compare_c41(scores(self.base), scores(self.perfect), updates)
                self.assertEqual(report["next_run"], expected)
                self.assertEqual(report["verdict"], "C41_PASS" if expected == "C73" else "C41_FAIL")
                self.assertGreater(report["full_delta"], 0)

    def test_tied_macro_f1_passes_only_with_both_error_conditions(self):
        order = [0, 2, 1]
        improved = self.base[np.ix_(order, order)]
        result = queue.compare_c41(scores(self.base), scores(improved, self.base), 5761)
        self.assertEqual(result["full_delta"], 0)
        self.assertEqual(result["hlt_to_hwt_reduction"], 6)
        self.assertEqual(result["hwt_to_hlt_increase"], 2)
        self.assertEqual(result["next_run"], "C73")
        self.assertEqual(queue.compare_c41(scores(self.base), scores(self.base), 5761)["next_run"], "A73")

    def test_below_a41_cannot_pass_even_with_better_hlt_boundary(self):
        candidate = self.base.copy()
        candidate[2, :] = [7, 25, 968]
        result = queue.compare_c41(scores(self.base), scores(candidate, self.base), 5761)
        self.assertFalse(result["gates"]["full_dev"])
        self.assertTrue(result["gates"]["improvement"])
        self.assertEqual(result["next_run"], "A73")

    def test_format_drop_boundary_and_excess(self):
        candidate = self.perfect.copy()
        # 三个对称错误使每类的 F1 恰好下降 0.001。
        for label in range(3):
            candidate[label, label] -= 1
            candidate[label, (label + 1) % 3] += 1
        base = scores(self.base, self.perfect)
        result = queue.compare_c41(base, scores(self.perfect, candidate), 5761)
        self.assertEqual(result["format_drop"], .001)
        self.assertEqual(result["next_run"], "C73")
        candidate[0, 0] -= 1
        candidate[0, 2] += 1
        result = queue.compare_c41(base, scores(self.perfect, candidate), 5761)
        self.assertGreater(result["format_drop"], .001)
        self.assertEqual(result["next_run"], "A73")


class GAAdmissionTests(unittest.TestCase):
    def test_c41_admission_gates(self):
        y = np.repeat(np.arange(3), 1000)
        perfect = np.eye(3)[y]
        baseline = perfect.copy()
        baseline[-100:] = [1., 0., 0.]
        low_macro = perfect.copy()
        low_macro[-70:] = [1., 0., 0.]
        low_lgt = perfect.copy()
        low_lgt[1000:1004] = [1., 0., 0.]

        cases = (
            ("pass", baseline, perfect, perfect, 5761, set()),
            ("wrong updates", baseline, perfect, perfect, 5760, {"updates", "c41"}),
            ("float updates", baseline, perfect, perfect, 5761., {"updates", "c41"}),
            ("C41_FAIL", perfect, perfect, perfect, 5761, {"c41"}),
            ("low full", baseline, low_macro, perfect, 5761, {"full_floor"}),
            ("low format", baseline, perfect, low_macro, 5761, {"format_floor"}),
            ("low LGT", baseline, low_lgt, perfect, 5761, {"lgt_floor"}),
        )
        for case, a41, full, normalized, updates, failed in cases:
            with self.subTest(case=case):
                runs = dict(A41=queue.ScoredRun({}, a41, a41, 5761),
                            C41=queue.ScoredRun({}, full, normalized, updates))
                report = queue.candidate_gates("GA", runs, y)
                self.assertEqual(report["run"], "C41")
                self.assertEqual(report["passed"], not failed)
                self.assertEqual({name for name, passed in report["gates"].items() if not passed}, failed)
                self.assertEqual(report["c41"]["verdict"], "C41_FAIL" if "c41" in failed else "C41_PASS")


class FinalGateTests(unittest.TestCase):
    def test_all_ten_gates_and_single_language(self):
        f = Fraction
        limits = dict(full_delta=f(".00050"), clean_delta=f(".00050"), format_delta=f("0"),
                      net_error_reduction=3, hlt_to_hwt_reduction=3, hwt_to_hlt_increase=2,
                      lgt_f1=f(".99900"), long_delta=f("-.002"),
                      languages=dict.fromkeys(queue.LANGUAGES, f("-.0035")),
                      clean_bootstrap=dict(positive_draws=18_000))
        gates = queue.final_gates(limits)
        self.assertEqual(len(gates), 10)
        self.assertTrue(all(gates.values()))
        regressions = dict(full_delta=f(".0004999"), clean_delta=f(".0004999"), format_delta=f("-.0000001"),
                           net_error_reduction=2, hlt_to_hwt_reduction=2, hwt_to_hlt_increase=3,
                           lgt_f1=f(".998999"), long_delta=f("-.002001"),
                           languages=dict(limits["languages"], fr=f("-.003501")),
                           clean_bootstrap=dict(positive_draws=17_999))
        for gate, value in regressions.items():
            with self.subTest(gate=gate):
                actual = queue.final_gates(dict(limits, **{gate: value}))
                self.assertEqual([name for name, passed in actual.items() if not passed], [gate])

    def test_tie_break_and_incumbent_fallback(self):
        perfect = np.eye(3, dtype=int) * 1000
        comparisons = {name: {"passed": True} for name in ("GS", "GC")}
        for errors, expected in ((1, "GS"), (2, "GC")):
            gs = perfect.copy()
            gs[0, 0] -= errors
            gs[0, 2] += errors
            details = dict(GS=dict(clean=score(gs)), GC=dict(clean=score(perfect)))
            with self.subTest(errors=errors):
                self.assertEqual(queue.choose_final(comparisons, details), expected)
        self.assertEqual(queue.choose_final({"GS": {"passed": False}, "GC": {"passed": False}}, {}), "G0")
        self.assertEqual(queue.choose_final({"GC": {"passed": True}}, {}), "GC")

    def test_ga_competes_with_the_existing_winner_on_exact_clean_f1(self):
        cases = (
            ((), dict(GA=0), "G0"),
            (("GA",), dict(GA=0), "GA"),
            (("GS",), dict(GS=1, GA=0), "GS"),
            (("GS", "GA"), dict(GS=1, GA=0), "GA"),
            (("GC", "GA"), dict(GC=0, GA=1), "GC"),
            (("GC", "GA"), dict(GC=1, GA=0), "GA"),
            (("GC", "GA"), dict(GC=0, GA=0), "GC"),
            (("GS", "GC", "GA"), dict(GS=0, GC=0, GA=0), "GS"),
            (("GS", "GC", "GA"), dict(GS=1, GC=0, GA=1), "GS"),
            (("GS", "GC", "GA"), dict(GS=2, GC=0, GA=0), "GC"),
            (("GS", "GC", "GA"), dict(GS=2, GC=1, GA=0), "GA"),
        )
        for passing, errors_by_name, expected in cases:
            with self.subTest(passing=passing, errors=errors_by_name):
                comparisons = {name: dict(passed=name in passing) for name in ("GA", "GC", "GS")}
                details = {name: dict(clean=score([[1000 - errors, 0, errors], [0, 1000, 0], [0, 0, 1000]]))
                           for name, errors in errors_by_name.items()}
                self.assertEqual(queue.choose_final(comparisons, details), expected)

    def test_bootstrap_uses_paired_clusters_and_strict_positive_delta(self):
        rows = [{"source_cluster_id": f"c{i // 3}", "label": i % 3} for i in range(12)]
        truth = np.eye(3)[np.arange(12) % 3]
        baseline = truth.copy()
        baseline[2] = [1., 0., 0.]
        report = queue.paired_bootstrap(rows, dict(G0=baseline, GS=truth, GC=baseline))
        self.assertEqual(report["GC"], dict(positive_draws=0, p_delta_gt_zero=0., ci95=[0., 0.]))
        self.assertEqual(report["GS"]["ci95"][0], 0.)
        self.assertGreater(report["GS"]["ci95"][1], 0.)
        self.assertAlmostEqual(report["GS"]["p_delta_gt_zero"], 1 - (3 / 4) ** 4, delta=.015)


class SpecTests(unittest.TestCase):
    def synthetic_runs(self):
        rows = [dict(source_id=f"{lang}/{group}/{label}", source_cluster_id=f"{lang}/{group}",
                     label=label, target_lang=lang, clean=True)
                for lang in queue.LANGUAGES for group in range(30) for label in range(3)]
        y = np.array([r["label"] for r in rows])
        correct = np.eye(3)[y]
        bad = np.arange(2, len(rows), 45)
        a41, other = correct.copy(), correct.copy()
        a41[bad] = [1., 0., 0.]
        other[bad] = [.45, 0., .55]
        probs = dict(A41=a41, A73=correct, C41=correct, Q35=other, Q3=correct, B=other)
        runs = {alias: queue.ScoredRun(dict(run=f"runs/{name}", weights_sha256="1" * 64,
                                           config_sha256="2" * 64, dev_sha256="3" * 64),
                                     probs[alias], probs[alias], 5761)
                for alias, name in queue.RUNS.items() if alias in probs}
        return rows, runs

    def test_judge_final_writes_valid_specs_for_routed_and_unrouted_challenger(self):
        rows, runs = self.synthetic_runs()
        for decision in (None, {"decision": "ACCEPT"}, {"verdict": "REJECT"}):
            with self.subTest(decision=decision), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                output = work / "48h"
                route = output / "lolo/route_decision.json" if decision else None
                if route is not None:
                    write(route, decision)
                with patch.object(queue, "long_mask", return_value=np.ones(len(rows), dtype=bool)), \
                        patch.object(queue, "load_run", side_effect=lambda work, alias, rows: runs[alias]):
                    result = queue.judge_final(work, rows, ["GS"], route, output)
                self.assertEqual(result, read(output / "decision.json"))
                self.assertEqual(result["selected"], "GS")
                self.assertTrue(result["selection_closed"])
                self.assertFalse(result["refit"])
                self.assertFalse(result["blind_used"])
                self.assertEqual(result["temperature"], 1.)
                self.assertEqual(result["class_bias"], [0, 0, 0])
                self.assertTrue(all(result["comparisons"]["GS"]["gates"].values()))

                final = read(output / "final_spec.json")
                fallback = read(output / "fallback_spec.json")
                for spec in (final, fallback):
                    self.assertEqual(spec["version"], 2)
                    self.assertEqual(spec["split_sha256"], queue.V1_SPLIT_SHA256)
                    validate_routing(spec)
                    validate_mix(spec["weights"], spec["temperatures"], len(spec["members"]), spec["bias"])
                self.assertEqual(final["weights"], [.25] * 4)
                expected = [0., 0., .5, .5] if decision == {"decision": "ACCEPT"} else [.5, 0., .25, .25]
                self.assertEqual(final["routing"]["routes"], dict.fromkeys(("ru", "es"), {"weights": expected}))
                self.assertEqual([r["run"] for r in fallback["members"]],
                                 [runs[alias].member["run"] for alias in ("Q35", "Q3", "B")])
                self.assertEqual(fallback["weights"], [1 / 3] * 3)
                self.assertEqual(fallback["temperatures"], [1.] * 3)
                self.assertEqual(fallback["bias"], [0.] * 3)
                self.assertEqual(fallback["routing"]["routes"], {})

    def test_judge_final_selects_ga_when_only_c41_is_available(self):
        rows, runs = self.synthetic_runs()
        del runs["A73"]
        for flags in ([], ["--challenger", "GA"], ["--challengers", "GA"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                work = Path(directory)
                write(queue.run_folder(work, "C41") / "metrics.json", {})
                stdout = StringIO()
                with patch.object(queue, "load_panel", return_value=rows), \
                        patch.object(queue, "long_mask", return_value=np.ones(len(rows), dtype=bool)), \
                        patch.object(queue, "load_run", side_effect=lambda work, alias, rows: runs[alias]), \
                        redirect_stdout(stdout):
                    queue.main(["judge-final", "--work", directory, *flags])
                result = read(work / "48h/decision.json")
                self.assertEqual(json.loads(stdout.getvalue()), result)
                self.assertEqual(result["selected"], "GA")
                self.assertEqual(result["comparisons"].keys(), {"GA"})
                self.assertTrue(result["comparisons"]["GA"]["passed"])
                self.assertTrue(all(result["comparisons"]["GA"]["gates"].values()))
                self.assertTrue(result["comparisons"]["GA"]["admission"]["passed"])
                final = read(work / "48h/final_spec.json")
                self.assertEqual([member["run"] for member in final["members"]],
                                 [runs[alias].member["run"] for alias in ("A41", "C41", "Q35", "B")])

    def test_validate_routing_for_all_winner_and_lolo_combinations(self):
        members = {alias: {"run": alias} for alias in queue.RUNS}
        cases = (
            ("G0", False, "A41 Q35 B", [.5, .25, .25], None),
            ("G0", True, "A41 Q35 B", [.5, .25, .25], [0., .5, .5]),
            ("GS", False, "A41 A73 Q35 B", [.25] * 4, [.5, 0., .25, .25]),
            ("GS", True, "A41 A73 Q35 B", [.25] * 4, [0., 0., .5, .5]),
            ("GC", False, "A41 C41 C73 Q35 B", [0.] + [.25] * 4, [.5, 0., 0., .25, .25]),
            ("GC", True, "C41 C73 Q35 B", [.25] * 4, [0., 0., .5, .5]),
            ("GA", False, "A41 C41 Q35 B", [.25] * 4, [.5, 0., .25, .25]),
            ("GA", True, "A41 C41 Q35 B", [.25] * 4, [0., 0., .5, .5]),
        )
        for winner, accepted, order, weights, route in cases:
            with self.subTest(winner=winner, lolo_accepted=accepted):
                spec = queue.make_spec(members, winner, accepted)
                validate_routing(spec)
                self.assertEqual([m["run"] for m in spec["members"]], order.split())
                self.assertEqual(spec["weights"], weights)
                expected = {} if route is None else dict.fromkeys(("ru", "es"), {"weights": route})
                self.assertEqual(spec["routing"]["routes"], expected)

    def test_gc_ru_es_fallback_is_bit_identical_to_standalone_g0_on_tied_scores(self):
        members = {alias: {"run": alias} for alias in queue.RUNS}
        rows = [dict(text=lang, lang=lang) for lang in ("ru", "es")]
        # 精确并列时，若最后才加 A41，第 0 类会低一个 ULP，预测随之翻转。
        probabilities = dict(A41=[.18, .10, .72], Q35=[.56, .10, .34], B=[.88, .10, .02])

        def predict(path, batch, device, *, single):
            return np.array([probabilities[path.name]] * len(batch))

        with patch("track1.ensemble.predict_rows", side_effect=predict):
            g0 = predict_ensemble(Path("work"), queue.make_spec(members, "G0", False), rows, "cpu")
            gc = predict_ensemble(Path("work"), queue.make_spec(members, "GC", False), rows, "cpu")
        np.testing.assert_array_equal(g0[:, 0], g0[:, 2])
        self.assertEqual(gc.tobytes(), g0.tobytes())
        np.testing.assert_array_equal(gc.argmax(axis=1), [0, 0])

    def test_ga_ru_es_routes_are_bit_identical_to_standalone_g0_and_r(self):
        members = {alias: {"run": alias} for alias in queue.RUNS}
        rows = [dict(text=lang, lang=lang) for lang in ("ru", "es")]
        probabilities = dict(A41=[.18, .10, .72], C41=[0., 1., 0.], Q35=[.56, .10, .34], B=[.88, .10, .02])

        def predict(path, batch, device, *, single):
            return np.array([probabilities[path.name]] * len(batch))

        with patch("track1.ensemble.predict_rows", side_effect=predict):
            for accepted, recipe in ((False, "G0"), (True, "R")):
                with self.subTest(route_accepted=accepted):
                    reference = predict_ensemble(Path("work"), queue.make_spec(members, recipe, accepted), rows, "cpu")
                    actual = predict_ensemble(Path("work"), queue.make_spec(members, "GA", accepted), rows, "cpu")
                    self.assertEqual(actual.tobytes(), reference.tobytes())

    def test_verified_fallback_is_available_when_a41_cannot_be_loaded(self):
        rows, runs = self.synthetic_runs()
        del runs["A41"]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(queue, "load_run", side_effect=lambda work, alias, rows: runs[alias]):
            work = Path(directory)
            output = work / "48h"
            with self.assertRaisesRegex(KeyError, "A41"):
                queue.judge_final(work, rows, [], None, output)
            validate_routing(read(output / "fallback_spec.json"))
            self.assertFalse((output / "decision.json").exists())


class ArtifactTests(unittest.TestCase):
    def test_verify_weights_cli_checks_the_c41_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            folder = queue.run_folder(work, "C41")
            config = {"split": queue.V1_SPLIT_SHA256}
            write(folder / "config.json", config)
            for key in ("dev_sha256", "format_sha256"):
                write(folder / queue.DIGEST_FILES[key], [{"id": "example", "p": [1, 0, 0]}])
            hashes = {key: digest(folder / name) for key, name in queue.DIGEST_FILES.items()}
            hashes["weights_sha256"] = "fe45992af7d2bc91" + "0" * 48
            write(folder / "metrics.json", hashes)
            args = ["verify-weights", "C41", "--check-prefixes", "--work", directory]
            stdout = StringIO()
            with patch("track1.runs.verify_weights") as verify, redirect_stdout(stdout):
                queue.main(args)
                self.assertEqual(json.loads(stdout.getvalue()), dict(verdict="PASS", runs=[dict(run=folder.name, **hashes)]))
                verify.assert_called_once_with(folder / "best.pt", config, hashes["weights_sha256"])
                write(folder / "metrics.json", dict(hashes, weights_sha256="0" * 64))
                with patch("sys.stderr", new_callable=StringIO) as stderr, self.assertRaises(SystemExit):
                    queue.main(args)
                self.assertIn("fe45992af7d2bc91", stderr.getvalue())
                self.assertEqual(verify.call_count, 1)

    def test_weight_and_three_dev_artifact_hashes_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            folder = queue.run_folder(work, "Q4")
            write(folder / "config.json", {"split": queue.V1_SPLIT_SHA256})
            for key in ("dev_sha256", "format_sha256"):
                write(folder / queue.DIGEST_FILES[key], [{"id": "example", "p": [1, 0, 0]}])
            weights = folder / "best.pt"
            weights.write_bytes(b"dummy adapter")
            hashes = {key: digest(folder / name) for key, name in queue.DIGEST_FILES.items()}
            hashes["weights_sha256"] = digest(weights)
            write(folder / "metrics.json", hashes)
            with patch("track1.runs.verify_weights") as verify:
                self.assertEqual(queue.verify_run(folder, hashes["weights_sha256"][:16])[1], hashes)
                verify.assert_called_once_with(weights, {"split": queue.V1_SPLIT_SHA256}, hashes["weights_sha256"])
                with self.assertRaisesRegex(ValueError, "前缀"):
                    queue.verify_run(folder, "f" * 64)
                for key, filename in queue.DIGEST_FILES.items():
                    path = folder / filename
                    original = path.read_bytes()
                    path.write_bytes(original + b"\n")
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                        queue.verify_run(folder)
                    path.write_bytes(original)
                write(folder / "metrics.json", {"weights_sha256": hashes["weights_sha256"]})
                with self.assertRaisesRegex(ValueError, "config_sha256"):
                    queue.verify_run(folder)

    def test_emitted_scripts_are_executable_and_bash_strict(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory) / "work with spaces"
            report = queue.emit_scripts(work, work / "48h")
            for name in report["scripts"]:
                path = Path(name)
                self.assertTrue(os.access(path, os.X_OK))
                subprocess.run(["bash", "-n", str(path)], check=True)
                script = path.read_text()
                self.assertTrue(script.startswith("#!/usr/bin/env bash\nset -Eeuo pipefail\n"))
                self.assertIn("TZ=Asia/Shanghai", script)
                self.assertIn("HF_HOME=/home/gruppakrovi/hf_cache", script)
                self.assertIn("timeout --signal=TERM --kill-after=60s", script)
            h100 = (work / "48h/run_h100_queue.sh").read_text()
            self.assertIn("judge-c41", h100)
            self.assertIn("C73)", h100)
            self.assertIn("A73)", h100)
            self.assertIn("systemctl poweroff", h100)

    def test_h100_trap_is_first_and_powers_off_on_mkdir_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = Path(queue.emit_scripts(root / "work", root / "scripts")["scripts"][0])
            self.assertTrue(script.read_text().splitlines()[2].startswith("trap "))
            stubs = root / "stubs.sh"
            stubs.write_text("mkdir() { echo 'mkdir failed'; return 42; }\n"
                             "systemctl() { echo \"STOP $*\"; }\n"
                             "poweroff() { echo 'STOP poweroff'; }\n"
                             "sudo() { shift; \"$@\"; }\n")
            result = subprocess.run(["bash", str(script)], env=dict(os.environ, BASH_ENV=str(stubs)),
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 42, result.stdout + result.stderr)
            self.assertEqual(result.stdout.splitlines()[0], "mkdir failed")
            self.assertEqual(result.stdout.splitlines()[-1], "STOP poweroff")

    def test_h100_leaves_shutdown_to_the_queue_holding_the_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = queue.emit_scripts(root / "work", root / "scripts")["scripts"][0]
            stubs = root / "stubs.sh"
            stubs.write_text("flock() { return \"$LOCK_STATUS\"; }\n"
                             "systemctl() { echo \"STOP $*\"; }\n"
                             "poweroff() { echo 'STOP poweroff'; }\n"
                             "sudo() { shift; \"$@\"; }\n")
            for lock_status, exit_code in ((1, 0), (69, 69)):
                with self.subTest(lock_status=lock_status):
                    env = dict(os.environ, BASH_ENV=str(stubs), LOCK_STATUS=str(lock_status))
                    result = subprocess.run(["bash", script], env=env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, exit_code, result.stdout + result.stderr)
                    self.assertEqual("STOP poweroff" in result.stdout.splitlines(), lock_status != 1)

    def test_dorm_cuda_check_after_evening_training_before_morning_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work space"
            dorm = Path(queue.emit_scripts(work, root / "scripts")["scripts"][1]).read_text()
            for night, morning in ((13, 14), (14, 15)):
                with self.subTest(night=night):
                    check = f"check_dorm_cuda '2026-12-{night} 23:25:00' '2026-12-{night} 23:30:00'"
                    self.assertIn(check, dorm)
                    self.assertLess(dorm.rindex(f"run_lolo '2026-12-{night} 23:20:00'"), dorm.index(check))
                    self.assertLess(dorm.index(check), dorm.index(f"wait_slot '2026-12-{morning} 08:30:00'"))

            # 只执行生成的检查函数，用固定时钟和假进程验证等待、清理范围和日志。
            header = dorm.split("\nexec 9>", 1)[0]
            checks = dorm[dorm.index("\nwait_slot()"):dorm.index("\nif ! lolo_ready;")]
            stubs = r'''
date() {
    case "$*" in
        +%s) echo 100 ;;
        -Is) echo simulated ;;
        *23:25:00*) echo 125 ;;
        *23:30:00*) echo 130 ;;
        *) return 1 ;;
    esac
}
sleep() { echo "WAIT $1"; }
ps() {
    printf '99000101 python -m research.fit_native_lolo --work %s --holdout-lang pt\n' "$work"
    printf '99000102 python -m research.fit_native_lolo --work /other/project\n'
    printf '99000103 python -m unrelated --work %s\n' "$work"
}
kill() { echo "KILL $*"; }
timeout() { shift 2; "$@"; }
nvidia-smi() { echo 99000102; }
'''
            result = subprocess.run(["bash", "-c", header + checks + stubs + "\n" + check],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.splitlines()[0], "WAIT 25")
            self.assertEqual([line for line in result.stdout.splitlines() if line.startswith("KILL ")],
                             ["KILL -KILL 99000101"])
            self.assertIn("23:25 CUDA 检查", result.stdout)
            self.assertIn("nvidia-smi CUDA PID：99000102", result.stdout)

    def test_h100_script_runs_each_branch_and_powers_off_with_no_other_task(self):
        commands = {
            "date": 'case "$*" in +%s) echo 100 ;; -Is) echo simulated ;; *\"20:00:00\"*|*\"21:00:00\"*) '
                    'echo 20 ;; *) echo 1000 ;; esac',
            "timeout": 'shift 3; exec "$@"',
            "flock": 'if [[ $# -gt 2 ]]; then shift 2; exec "$@"; fi',
            "systemctl": 'echo "STOP $*" >> "$TRACE"',
            "poweroff": 'echo "STOP poweroff" >> "$TRACE"',
            "sudo": 'shift; exec "$@"',
            "python": r'''
case "$1 $2 $3" in
    '-m research.h100_48h_queue judge-c41') printf '{"next_run":"%s"}\n' "$BRANCH" ;;
    '-m research.h100_48h_queue judge-final') echo final >> "$TRACE" ;;
    '-m track1 run')
        echo "$*" >> "$TRACE"
        if [[ "$*" == *'--seeds 41'* ]]; then name="$C41"; else name="$BRANCH_RUN"; fi
        mkdir -p "$WORK/runs/$name"; echo '{}' > "$WORK/runs/$name/metrics.json" ;;
    *)
        if [[ "$1" == -c && "$2" == *q4_execution* ]]; then echo '4 8'; else exec "$REAL_PYTHON" "$@"; fi ;;
esac''',
        }
        for branch, schedule in (("C73", "0.06 --lr-schedule cosine"), ("A73", "0 --lr-schedule constant")):
            with self.subTest(branch=branch), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                work, binaries = root / "work space", root / "bin"
                binaries.mkdir()
                for name, source in commands.items():
                    executable = binaries / name
                    executable.write_text(f"#!/bin/bash\n{source}\n")
                    executable.chmod(0o755)
                trace = root / "trace"
                env = dict(os.environ, PATH=f"{binaries}:/usr/bin:/bin", PYTHON_BIN=str(binaries / "python"),
                           TRACE=str(trace), WORK=str(work), BRANCH=branch, REAL_PYTHON=sys.executable,
                           C41=queue.RUNS["C41"], BRANCH_RUN=queue.RUNS[branch])
                script = queue.emit_scripts(work, work / "48h")["scripts"][0]
                result = subprocess.run(["bash", script], cwd=root, env=env, timeout=10)
                self.assertEqual(result.returncode, 0, (work / "48h/h100_queue.log").read_text(errors="replace"))
                first, second, final, stop = trace.read_text().splitlines()
                self.assertIn("--seeds 41 --warmup-ratio 0.06 --lr-schedule cosine", first)
                self.assertIn(f"--seeds 73 --warmup-ratio {schedule}", second)
                self.assertEqual(final, "final")
                self.assertEqual(stop, "STOP poweroff")

    def test_benchmark_parses_larger_eval_batches_and_checkpoint_override(self):
        _, args = benchmark.parse_args(["eval-batch", "--eval-batch", "16", "32"])
        self.assertEqual(args.eval_batch, [16, 32])
        _, args = benchmark.parse_args(["train-mb", "--no-grad-checkpointing"])
        self.assertTrue(args.no_grad_checkpointing)
        _, args = benchmark.parse_args(["train-mb"])
        self.assertFalse(args.no_grad_checkpointing)

    def test_benchmark_times_resident_score_separately(self):
        _, args = benchmark.parse_args(["eval-batch", "--eval-batch", "16", "--docs", "3"])
        rows = [dict(id=str(label), text="a" * (label + 1)) for label in range(3)]
        calls = []
        timed = []

        def probabilities(batch, kind, size):
            calls.append((kind, size, len(batch)))
            return np.eye(3)[[int(row["id"]) for row in batch]]

        def measure(_device, operation, docs):
            values = operation()
            timed.append(calls[-1])
            return values, dict(seconds=1., docs=docs)

        def predict(_folder, batch, _device, *, eval_batch, local_files_only):
            return probabilities(batch, "predict_rows", eval_batch)

        def resident(_model, batch, _pad, _device, size):
            return probabilities(batch, "score", size)

        with patch("track1.data.dataset", return_value=rows), \
                patch("track1.train.predict_rows", side_effect=predict), \
                patch("track1.train.score", side_effect=resident), \
                patch("track1.network.tokenizer", return_value=SimpleNamespace(pad_token_id=0)), \
                patch("track1.network.encode", return_value=rows) as encode, \
                patch("track1.network.Detector") as detector, patch("track1.train.restore") as restore, \
                patch("torch.load"), patch.object(benchmark, "clean_cuda"), \
                patch.object(benchmark, "measure", side_effect=measure):
            report = benchmark.eval_batch(args, Path("run"), dict(seed=41, family="bge-m3"), "cuda:0")

        self.assertEqual(timed, [("predict_rows", 1, 3)] * 2 + [("predict_rows", 16, 3)] * 2
                         + [("score", 1, 3), ("score", 16, 3)])
        self.assertEqual(len(calls) - len(timed), 3)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(detector.call_count, 1)
        self.assertEqual(restore.call_count, 1)
        for case in report["results"]:
            self.assertEqual(case["forward_order"]["status"], "OK")
            self.assertEqual(case["resident_score"]["status"], "OK")


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import sys
import tempfile
import zipfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import torch

from track1 import linear
from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, read, verified_split, write
from track1.ensemble import build_ensemble, calibrate, mix, validate_mix
from track1.evaluation import format_metrics, format_text, paired
from track1.experiment import blind, predict_one, sources, train_suite
from track1.freeze import LEGACY, freeze, frozen, predict_target
from track1.network import Detector
from track1.smoke import tiny_models
from track1.runs import completed
from track1.train import report, trainable

CPU = torch.device("cpu")


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.TemporaryDirectory()
        cls.addClassCleanup(root.cleanup)
        cls.models = tiny_models(Path(root.name), ["draft", "generated", "edited"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "raw/train.json", self.work / "split.json"
        groups, assignments = [], {}
        for i in range(12):
            gid = f"g{i}"
            groups.append(dict(group_id=gid, **dict(zip(FIELDS, [f"draft {i}", f"generated {i}", f"edited {i}"]))))
            phase = "train" if i < 4 else "dev" if i < 10 else "blind"
            assignments[gid] = [phase, "zh", f"{phase}-{i//2}"]
        write(self.source, groups)
        write(self.split, dict(source_sha256=digest(self.source), groups=assignments))
        self.rows = dataset(self.source, self.split, "dev")
        self.labels = np.array([r["label"] for r in self.rows])
        self.args = SimpleNamespace(models=["linear"], seeds=[41], batch=1, accum=8, epochs=1, tokens=96, save_steps=100)

    def make_run(self, name, probs, seed=41, candidate="linear", normalized=None, **updates):
        folder = self.work / "runs" / name
        family, _, variant = candidate.rpartition("-")
        cfg = dict(family=family or candidate, candidate=candidate, seed=seed, split=digest(self.split), version=1)
        if family:
            cfg.update(variant=variant, model=self.models[family][0], revision=self.models[family][1], tokens=96, lr=2e-5,
                       batch=1, accum=8, epochs=1, quantized=False, save_steps=100)
        cfg.update(updates)
        write(folder / "config.json", cfg)
        if family:
            torch.save(trainable(Detector(cfg, CPU)), folder / "best.pt")
        else:
            linear.fit(dataset(self.source, self.split, "train"), folder / "linear.joblib", seed)
        report(folder, self.rows, probs, format_predict=lambda _: normalized if normalized is not None else probs)
        return folder

    def suite(self):
        train_suite(self.work, self.source, self.split, self.args, CPU)

    def cli(self, *args):
        with patch.object(sys, "argv", ["track1", *map(str, args), "--work", str(self.work)]), redirect_stdout(StringIO()):
            main()

    def assert_frozen_bias_predictions(self, spec):
        rows = [dict(id=r["id"], text=r["text"]) for r in self.rows[:4]]
        prediction = predict_target(self.work, spec, rows, CPU)
        temperature_only = predict_target(self.work, dict(spec, bias=[0., 0., 0.]), rows, CPU)
        adjusted = np.maximum(temperature_only, 1e-15) * np.exp(spec["bias"])
        np.testing.assert_allclose(prediction, adjusted / adjusted.sum(axis=1, keepdims=True), rtol=1e-14)
        self.assertFalse(np.array_equal(prediction, temperature_only))
        for i, row in enumerate(rows):
            self.assertEqual(predict_target(self.work, spec, [row], CPU).tobytes(), prediction[i].tobytes())
        order = [2, 0, 3, 1]
        self.assertEqual(predict_target(self.work, spec, [rows[i] for i in order], CPU).tobytes(),
                         prediction[order].tobytes())

    def test_legacy_cache_global_winner_and_checkpoint_cadence(self):
        strong = self.make_run("legacy-xlm", np.eye(3)[self.labels], candidate="xlm-A")
        legacy_cfg = dict(family="linear", candidate="linear", seed=41, split=digest(self.split), version=1)
        key = hashlib.sha256(json.dumps(legacy_cfg, sort_keys=True).encode()).hexdigest()[:12]
        weak = self.make_run(f"linear-41-{key}", np.eye(3)[self.labels * 0])
        old = {"dir": "runs/legacy-xlm", "macro_f1": 1., "candidate": "xlm-A", "seed": 41}
        write(self.work / "winner.json", old)
        write(self.work / "comparison.json", dict(study={"version": 1}, runs=[old]))
        # 旧 study 缺少 save_steps，且旧版 metrics 只有总分。
        write(weak / "metrics.json", {"macro_f1": 1/6})
        self.args.save_steps = 7
        with patch("track1.experiment.linear.fit", side_effect=AssertionError("完整的旧缓存应命中")):
            self.suite()
        self.assertEqual(read(self.work / "winner.json"), old)
        comparison = read(self.work / "comparison.json")
        self.assertEqual(comparison["study"]["save_steps"], 7)
        self.assertEqual([r["candidate"] for r in comparison["runs"]], ["linear"])
        self.assertEqual(len(comparison["global_runs"]), 2)
        result = read(weak / "metrics.json")
        self.assertEqual(result["paired_by_cluster"]["best_single"]["run"], old["dir"])
        self.assertAlmostEqual(result["paired_by_cluster"]["best_single"]["delta"], -5/6)
        self.assertIn("light_hlt", result["slices"])
        (strong / "best.pt").unlink()
        (weak / "linear.joblib").unlink()
        with patch("track1.experiment.linear.fit", wraps=linear.fit) as fit:
            self.suite()
            fit.assert_called_once()
        self.assertTrue((weak / "linear.joblib").stat().st_size)
        self.assertEqual(read(self.work / "winner.json")["candidate"], "linear")

    def test_interrupted_cache_repair_invalidates_completion_marker(self):
        self.suite()
        folder = self.work / read(self.work / "winner.json")["dir"]
        (folder / "linear.joblib").unlink()

        def interrupt(rows, path, seed):
            path.write_bytes(b"unfinished retraining")
            raise InterruptedError

        with patch("track1.experiment.linear.fit", side_effect=interrupt), self.assertRaises(InterruptedError):
            self.suite()
        self.assertFalse((folder / "metrics.json").exists())
        with self.assertRaises((ValueError, FileNotFoundError)):
            freeze(self.work, run_dir=folder)
        self.assertFalse((self.work / "freeze.json").exists())
        with patch("track1.experiment.linear.fit", wraps=linear.fit) as fit:
            self.suite()
            fit.assert_called_once()
        self.assertEqual(read(self.work / "winner.json")["macro_f1"], 1.)

    def test_order_gate_does_not_pool_different_budgets(self):
        for seed, cadence in ((41, 100), (73, 7)):
            for v in "BCD":
                p = np.eye(3)[self.labels if v == "C" else self.labels * 0]
                self.make_run(f"q-{seed}-{v}", p, candidate=f"qwen-{v}", seed=seed, save_steps=cadence)
        self.args.models = []
        self.suite()
        self.assertEqual(read(self.work / "winner.json")["candidate"], "qwen-B")
        for v in "BCD":
            p = np.eye(3)[self.labels if v == "C" else self.labels * 0]
            self.make_run(f"paired-73-{v}", p, candidate=f"qwen-{v}", seed=73, save_steps=100)
        self.suite()
        self.assertEqual(read(self.work / "winner.json")["candidate"], "qwen-C")

    def test_unpaired_c_and_control_cannot_be_promoted(self):
        partial = np.eye(3)[self.labels].copy()
        partial[0] = [0, 1, 0]
        for seed in (41, 73):
            for variant in "BCD":
                p = partial if variant == "C" else np.eye(3)[self.labels * 0]
                self.make_run(f"{seed}-{variant}", p, seed, f"qwen-{variant}")
        orphan = self.make_run("99-C", np.eye(3)[self.labels], 99, "qwen-C")
        self.make_run("99-B", partial, 99, "qwen-B")
        self.make_run("99-other-D", partial, 99, "qwen-D", save_steps=7)
        self.args.models = []
        self.suite()
        winner = read(self.work / "winner.json")
        self.assertEqual(winner["candidate"], "qwen-C")
        self.assertIn(winner["seed"], {41, 73})
        other = self.work / "runs/41-B"
        for rejected in (orphan, self.work / "runs/41-D"):
            with self.assertRaises(ValueError):
                freeze(self.work, run_dir=rejected)
            with self.assertRaises(ValueError):
                build_ensemble(self.work, self.source, self.split, [other, rejected], self.work / "blend")
        # 手写融合方案也要逐个检查成员。
        path = self.work / "ensemble.json"
        build_ensemble(self.work, self.source, self.split, [other, self.work / "runs/73-B"], path)
        spec = read(path)["ensemble"]
        control = self.work / "runs/41-D"
        spec["members"][0] = dict(run="runs/41-D", config_sha256=digest(control / "config.json"),
                                  weights_sha256=digest(control / "best.pt"), dev_sha256=digest(control / "dev_predictions.json"))
        write(path, spec)
        with self.assertRaisesRegex(ValueError, "qwen-D"):
            freeze(self.work, ensemble=path)
        self.assertFalse((self.work / "freeze.json").exists())

    def test_same_seed_c_runs_have_independent_promotion_evidence(self):
        top = np.eye(3)[self.labels]
        middle = top.copy()
        middle[0] = [0, 1, 0]
        low = np.eye(3)[self.labels * 0]
        for seed in (41, 73):
            self.make_run(f"{seed}-B", low, seed, "qwen-B")
            self.make_run(f"{seed}-D", middle, seed, "qwen-D")
        # 弱 C 胜 B，但与 D 打平。另一个同种子目录胜出也不能给它晋级资格。
        weak = self.make_run("41-C-a", middle, 41, "qwen-C")
        strong = self.make_run("41-C-z", top, 41, "qwen-C")
        self.make_run("41-C-copy", top, 41, "qwen-C")
        self.make_run("41-D-weaker", low, 41, "qwen-D")
        base = self.work / "runs/41-B"
        output = self.work / "ensemble.json"
        with self.assertRaisesRegex(ValueError, "qwen-C"):
            freeze(self.work, run_dir=strong)
        self.make_run("73-C", top, 73, "qwen-C")
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "qwen-C"):
                build_ensemble(self.work, self.source, self.split, [weak, base], output)
            with self.assertRaisesRegex(ValueError, "qwen-C"):
                freeze(self.work, run_dir=weak)
            build_ensemble(self.work, self.source, self.split, [strong, base], output)
            spec = read(output)["ensemble"]
            scores = read(weak / "metrics.json")
            spec["members"][0] = dict(run=str(weak.relative_to(self.work)), **{
                key: scores[key] for key in ("weights_sha256", "config_sha256", "dev_sha256")})
            forged = self.work / "weak-spec.json"
            write(forged, spec)
            with self.assertRaisesRegex(ValueError, "qwen-C"):
                freeze(self.work, ensemble=forged)
            _, fp = freeze(self.work, ensemble=output)
            self.assertEqual(fp["members"][0]["run"], str(strong.relative_to(self.work)))
            (self.work / "freeze.json").unlink()
            # 反转两个 C 目录的扫描顺序，判定应跟随目录内的预测。
            if weak.name == "41-C-a":
                moved = self.work / "runs/41-C-zz"
                weak.rename(moved)
                weak = moved

    def test_xlm_requires_all_backbone_parameters(self):
        path = self.make_run("xlm", np.eye(3)[self.labels], candidate="xlm-A")
        file = path / "best.pt"
        original = torch.load(file, weights_only=True)
        # 旧产物不依赖哈希；新产物即使有与残缺文件相符的哈希，也必须检查模型结构。
        for missing in ("core.embeddings.position_embeddings.weight", "core.encoder.layer.0.attention.self.query.bias",
                        "core.encoder.layer.1.output.LayerNorm.weight", "core.encoder.layer.1."):
            state = {k: v for k, v in original.items() if not k.startswith(missing)}
            self.assertLess(len(state), len(original))
            torch.save(state, file)
            for hashes in ({}, {"weights_sha256": digest(file)}):
                write(path / "metrics.json", dict(macro_f1=1., **hashes))
                with self.subTest(missing=missing, hashed=bool(hashes)), self.assertRaisesRegex(ValueError, "XLM-R"):
                    completed(self.work, path, self.rows, digest(self.split))

    def test_normalized_text_cannot_cross_splits_under_distinct_cluster_ids(self):
        raw, split = read(self.source), read(self.split)
        for left, right in ((0, 4), (0, 10), (4, 10)):
            groups = [r.copy() for r in raw]
            groups[left][FIELDS[0]] = "ＡＢ  Straße"
            groups[right][FIELDS[2]] = "ab\tSTRASSE "
            write(self.source, groups)
            write(self.split, dict(split, source_sha256=digest(self.source)))
            before = self.split.read_bytes()
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, "文本"):
                verified_split(self.split, self.source)
            with self.assertRaisesRegex(ValueError, "文本"):
                dataset(self.source, self.split, "train")
            with patch("track1.experiment.official", return_value=self.source), self.assertRaisesRegex(ValueError, "文本"):
                sources(self.work)
            self.assertEqual(self.split.read_bytes(), before)
        # 空串与同折重复遵循原聚类口径。
        raw[0][FIELDS[0]] = raw[2][FIELDS[1]] = "同折"
        raw[0][FIELDS[2]], raw[4][FIELDS[2]], raw[10][FIELDS[2]] = "", " ", "\t"
        write(self.source, raw)
        write(self.split, dict(split, source_sha256=digest(self.source)))
        self.assertEqual(verified_split(self.split, self.source), read(self.split))

    def test_weight_readability_and_recorded_hashes(self):
        probs = np.eye(3)[self.labels]
        for candidate, filename in (("linear", "linear.joblib"), ("xlm-A", "best.pt"), ("qwen-B", "best.pt")):
            folder = self.make_run(candidate, probs, candidate=candidate)
            path = folder / filename
            original = path.read_bytes()
            scores = read(folder / "metrics.json")
            check = lambda: completed(self.work, folder, self.rows, digest(self.split))
            self.assertEqual(scores["weights_sha256"], digest(path))
            check()
            path.write_bytes(original + b"tampered")
            with self.assertRaisesRegex(ValueError, "指纹"):
                check()
            # 模拟没有指纹的原版 run：要能读出符合模型的权重结构。
            write(folder / "metrics.json", {"macro_f1": 1.})
            for blob in (original[:64], b"not model weights"):
                path.write_bytes(blob)
                with self.assertRaisesRegex(ValueError, "权重"):
                    check()
            path.write_bytes(original)
            check()
            if filename == "linear.joblib":
                idf, model = joblib.load(path)
                joblib.dump((idf[:4], model), path)
            else:
                state = torch.load(path, weights_only=True)
                state["classifier.weight"] = torch.tensor([1.])
                torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "权重"):
                check()
            if filename == "best.pt":
                path.write_bytes(original)
                with zipfile.ZipFile(path) as archive:
                    name = next(n for n in archive.namelist() if "/data/" in n)
                    data = archive.read(name)
                offset = original.index(data) + len(data)//2
                path.write_bytes(original[:offset] + bytes([original[offset] ^ 1]) + original[offset+1:])
                with self.assertRaisesRegex(ValueError, "CRC"):
                    check()

    def test_reused_split_disallows_cross_phase_clusters(self):
        split = read(self.split)
        for left, right in (("g0", "g4"), ("g0", "g10"), ("g4", "g10")):
            original = split["groups"][right][2]
            split["groups"][right][2] = split["groups"][left][2]
            write(self.split, split)
            with self.assertRaisesRegex(ValueError, "来源簇"):
                dataset(self.source, self.split, "train")
            with patch("track1.experiment.official", return_value=self.source), self.assertRaisesRegex(ValueError, "来源簇"):
                sources(self.work)
            split["groups"][right][2] = original

    def test_blind_keeps_frozen_comparators_and_checks_cached_raw(self):
        weak = np.eye(3)[self.labels * 0]
        target = self.make_run("target", weak, candidate="xlm-A")
        baseline = self.make_run("baseline", weak)
        partial = np.eye(3)[self.labels].copy()
        partial[0] = [0, 1, 0]
        ref = self.make_run("best", partial, candidate="xlm-B")
        _, fp = freeze(self.work, run_dir=target, device=CPU)
        refs = fp["comparison_references"]
        for key, folder, filename in (("linear", baseline, "linear.joblib"), ("best_single", ref, "best.pt")):
            self.assertEqual(refs[key]["weights_sha256"], digest(folder / filename))
            self.assertEqual(refs[key]["dev_sha256"], digest(folder / "dev_predictions.json"))
            self.assertEqual(refs[key]["config_sha256"], digest(folder / "config.json"))
        self.make_run("late-best", np.eye(3)[self.labels], 73)
        cached = blind(self.work, CPU)
        self.assertEqual(cached["metrics"]["paired_by_cluster"]["best_single"]["run"], "runs/best")
        self.assertEqual(cached["metrics"]["paired_by_cluster"]["linear"]["run"], "runs/baseline")
        original = self.source.read_bytes()
        self.source.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "数据版本"):
            blind(self.work, CPU)
        self.source.unlink()
        with self.assertRaises(FileNotFoundError):
            blind(self.work, CPU)
        self.source.write_bytes(original)
        self.assertEqual(blind(self.work, CPU), cached)
        artifacts = (ref / "best.pt", baseline / "linear.joblib", ref / "dev_predictions.json")
        for artifact in artifacts:
            old = artifact.read_bytes()
            artifact.write_bytes(old + b" ")
            with self.assertRaisesRegex(ValueError, "指纹"):
                blind(self.work, CPU)
            artifact.write_bytes(old)

    def test_alignment_and_invalid_completed_artifacts(self):
        probs = np.eye(3)[self.labels]
        path = self.make_run("x", probs)
        f = path / "dev_predictions.json"
        original = read(f)
        write(f, original[::-1])
        with self.assertRaisesRegex(ValueError, "指纹"):
            completed(self.work, path, self.rows, digest(self.split))
        write(path / "metrics.json", {"macro_f1": 1.})
        np.testing.assert_array_equal(completed(self.work, path, self.rows, digest(self.split)).probs, probs)
        for bad in [original[:-1], original + original[:1], [dict(original[0], p=[.2]*3)] + original[1:],
                    [dict(original[0], p=[-1, 1, 1])] + original[1:]]:
            write(f, bad)
            with self.assertRaises(ValueError):
                completed(self.work, path, self.rows, digest(self.split))
        write(f, original)
        write(path / "metrics.json", {"macro_f1": 0})
        with self.assertRaises(ValueError):
            completed(self.work, path, self.rows, digest(self.split))
        with self.assertRaises(ValueError):
            completed(self.work, path, self.rows, "other split")

    def test_frozen_single_and_cached_blind_verify_current_files(self):
        self.suite()
        folder = self.work / read(self.work / "winner.json")["dir"]
        self.cli("freeze", "--run-dir", folder)
        record = read(self.work / "freeze.json")
        self.assertEqual(record["weights_sha256"], digest(folder / "linear.joblib"))
        self.assertEqual(record["source_sha256"], digest(self.source))
        self.assertEqual(record["split_sha256"], digest(self.split))
        self.assertEqual(record["uv_lock_sha256"], digest(Path(__file__).resolve().parents[1] / "uv.lock"))
        self.assertEqual(len(record["git_head"]), 40)
        self.assertIn("model_revision", record)
        self.assertIn("tokenizer_revision", record)
        self.assertEqual(record["inference"]["decision"], "argmax")
        first = blind(self.work, CPU, run_dir=folder)
        self.assertEqual(first["metrics"]["macro_f1_ci95"], [first["metrics"]["macro_f1"]]*2)
        self.assertEqual(first["metrics"]["paired_by_cluster"]["linear"]["ci95"], [0., 0.])
        self.assertEqual(first["metrics"]["train_quartiles"], read(folder / "metrics.json")["train_quartiles"])
        with patch("track1.experiment.predict_target", side_effect=AssertionError("盲评重复推理")):
            self.assertEqual(first, blind(self.work, CPU))
        split = self.split.read_bytes()
        self.split.write_bytes(split + b" ")
        with self.assertRaisesRegex(ValueError, "切分"):
            blind(self.work, CPU)
        self.split.write_bytes(split)
        write(self.work / "freeze.json", dict(record, git_head="forged"))
        with self.assertRaisesRegex(ValueError, "指纹"):
            blind(self.work, CPU)
        write(self.work / "freeze.json", record)
        (folder / "linear.joblib").write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "指纹"):
            blind(self.work, CPU)
        (self.work / "freeze.json").unlink()
        with self.assertRaisesRegex(ValueError, "freeze.json"):
            blind(self.work, CPU)

    def test_legacy_blind_and_freeze(self):
        path = self.make_run("legacy", np.eye(3)[self.labels])
        _, fp = frozen(self.work, run_dir=path)
        legacy = {k: fp[k] for k in LEGACY}
        write(self.work / "freeze.json", legacy)
        cached = dict(frozen=legacy, metrics={"n": 4})
        write(self.work / "blind.json", cached)
        self.assertEqual(blind(self.work, CPU), cached)
        self.assertEqual(read(self.work / "freeze.json"), legacy)
        with self.split.open("a") as f:
            f.write(" ")
        with self.assertRaises(ValueError):
            blind(self.work, CPU)

    def test_format_slice_blind_replays_normalized_text(self):
        raw = read(self.source)
        for group in raw:
            group[FIELDS[0]] = "＊  " + group[FIELDS[0]]
        write(self.source, raw)
        write(self.split, dict(read(self.split), source_sha256=digest(self.source)))
        self.rows = dataset(self.source, self.split, "dev")
        self.suite()
        folder = self.work / read(self.work / "winner.json")["dir"]
        blind_rows = dataset(self.source, self.split, "blind")
        dev_probs = linear.predict(self.rows, folder / "linear.joblib")
        norm_dev = linear.predict([dict(r, text=format_text(r["text"])) for r in self.rows], folder / "linear.joblib")
        self.assertEqual(read(folder / "metrics.json")["slices"]["format_normalized"],
                         format_metrics(self.rows, dev_probs, norm_dev))
        seen = []

        def infer(work, target, rows, device):
            seen.append([r["text"] for r in rows])
            return np.eye(3)[[2 if r["text"].startswith("＊") else r["label"] for r in rows]]

        with patch("track1.experiment.predict_target", side_effect=infer):
            result = blind(self.work, CPU)
        self.assertEqual(seen, [[r["text"] for r in blind_rows], [format_text(r["text"]) for r in blind_rows]])
        diagnostic = result["metrics"]["slices"]["format_normalized"]
        self.assertEqual((diagnostic["label_flips"], diagnostic["label_flip_rate"], diagnostic["macro_f1"]), (2, 1/3, 1.))

    def test_oof_calibration_and_pairing(self):
        groups = read(self.source)
        for group in groups:
            group[FIELDS[0]] = "•  " + group[FIELDS[0]]
        write(self.source, groups)
        write(self.split, dict(read(self.split), source_sha256=digest(self.source)))
        self.rows = dataset(self.source, self.split, "dev")
        p = .25 * np.eye(3)[self.labels] + .25
        strength = np.linspace(.9, .97, len(p))[:, None]
        q = strength * np.eye(3)[(self.labels + 1) % 3] + (1 - strength) / 3
        pn, qn = np.roll(p, 1, axis=1), np.roll(q, 1, axis=1)
        a = self.make_run("accurate", p, normalized=pn)
        b = self.make_run("confident", q, seed=73, normalized=qn)
        output = self.work / "blend.json"
        with patch("track1.ensemble.calibrate", wraps=calibrate) as fit, patch(
                "track1.ensemble.predict_rows", side_effect=AssertionError("离线融合应复用归一化开发概率")):
            doc = build_ensemble(self.work, self.source, self.split, [a, b], output, folds=8)
        self.assertEqual(doc["ensemble"]["method"], "calibrated_oof")
        self.assertEqual([len(call.args[1]) for call in fit.call_args_list], [12, 12, 12, 18])
        oof, oof_norm = np.empty_like(p), np.empty_like(p)
        seen = set()
        for fold, call in zip(doc["folds"], fit.call_args_list[:3], strict=True):
            clusters = set(fold["held_out_clusters"])
            self.assertFalse(seen & clusters)
            seen.update(clusters)
            mask = [r["cluster"] in clusters for r in self.rows]
            np.testing.assert_array_equal(call.args[0][1], q[~np.array(mask)])
            oof[mask] = mix([p[mask], q[mask]], fold["weights"], fold["temperatures"])
            oof_norm[mask] = mix([pn[mask], qn[mask]], fold["weights"], fold["temperatures"])
        for method, prob, norm in (("equal", (p+q)/2, (pn+qn)/2), ("calibrated_oof", oof, oof_norm)):
            self.assertEqual(doc["metrics"][method]["slices"]["format_normalized"], format_metrics(self.rows, prob, norm))
        self.assertEqual(seen, {r["cluster"] for r in self.rows})
        np.testing.assert_array_equal([r["calibrated_oof"] for r in doc["dev_predictions"]], oof)
        for key, prob in (("equal", (p+q)/2), ("calibrated_oof", oof)):
            scores = doc["metrics"][key]["paired_by_cluster"]["strongest_member"]
            expected = paired(self.rows, prob, p)
            self.assertEqual(scores, dict(run="runs/accurate", **expected))
        with self.assertRaises(ValueError):
            build_ensemble(self.work, self.source, self.split, [a, a], output)
        with self.assertRaises(ValueError):
            build_ensemble(self.work, self.source, self.split, [a, b], output, folds=1)
        (a / "linear.joblib").write_bytes(b"changed after calibration")
        with self.assertRaisesRegex(ValueError, "校准"):
            freeze(self.work, ensemble=output)

    def test_offline_cli_ensemble_freeze_predict_invariance(self):
        self.suite()
        self.args.seeds = [73]
        self.suite()
        dirs = sorted((self.work / "runs").iterdir())
        path = self.work / "ensemble.json"
        self.cli("ensemble", "--run-dirs", *dirs, "--output", path)
        self.cli("freeze", "--ensemble", path)
        spec, fp = frozen(self.work)
        self.assertEqual(len(fp["members"]), 2)
        self.assertNotIn("bias", spec)
        self.assertTrue(all("bias" not in fold for fold in read(path)["folds"]))
        self.cli("blind", "--ensemble-spec", path)
        self.assertEqual(read(self.work / "blind.json")["frozen"], fp)
        path.unlink()
        rows = [{"text": r["text"], "id": i, "lang": None} for i, r in enumerate(self.rows)]
        p = predict_target(self.work, spec, rows, CPU)
        self.assertEqual(p.tobytes(), predict_target(self.work, dict(spec, bias=[0., 0., 0.]), rows, CPU).tobytes())
        np.testing.assert_array_equal(p[::-1], predict_target(self.work, spec, rows[::-1], CPU))
        np.testing.assert_array_equal(p[:1], predict_target(self.work, spec, rows[:1], CPU))
        self.assertEqual(predict_one(rows[0]["text"], work=self.work), p[0].argmax())
        input_path, output = self.work / "test.json", self.work / "submission.json"
        for batch in (rows[::-1], rows[:1], []):
            write(input_path, batch)
            self.cli("predict", "--input", input_path, "--output", output)
            self.assertEqual(read(output), [dict(id=r["id"], label=int(p[r["id"]].argmax())) for r in batch])
        with patch("track1.experiment.predict_target", side_effect=AssertionError("盲评重复推理")):
            self.assertEqual(blind(self.work, CPU)["frozen"], fp)
        modified = dict(fp, ensemble=dict(spec, temperatures=[2., 3.]))
        write(self.work / "freeze.json", modified)
        with self.assertRaisesRegex(ValueError, "指纹"):
            blind(self.work, CPU)
        write(self.work / "freeze.json", fp)
        with self.assertRaises(ValueError):
            blind(self.work, CPU, run_dir=dirs[0])
        for w, t in (([-1, 2], [1, 1]), ([.5]*2, [1, 0]), ([1], [1]), ([.5]*2, [1, float("nan")])):
            with self.assertRaises(ValueError):
                validate_mix(w, t, 2)

    def test_single_run_bias_cli_freeze_and_prediction_order(self):
        raw = np.array([[.34, .07, .59], [.08, .52, .40], [.05, .06, .89]])[self.labels]
        folder = self.make_run("biased", raw, candidate="xlm-B")
        path = self.work / "ensemble.json"
        with self.assertRaisesRegex(ValueError, "至少两个"):
            self.cli("ensemble", "--run-dirs", folder)
        self.cli("ensemble", "--run-dirs", folder, "--calibrate-bias")
        doc = read(path)
        self.assertEqual(doc["ensemble"]["method"], "calibrated_oof")
        self.assertEqual(doc["metrics"]["calibrated_oof"]["macro_f1"], 1.)
        self.cli("freeze", "--ensemble", path)
        spec, fp = frozen(self.work)
        self.assertEqual(fp["ensemble"], doc["ensemble"])
        self.assertEqual(spec["weights"], [1.])
        self.assertGreater(spec["bias"][0], 0.)
        self.assertEqual(spec["bias"][2], 0.)

        self.assert_frozen_bias_predictions(spec)
        changed = dict(spec, bias=[0., 0., 0.])
        write(path, changed)
        with self.assertRaisesRegex(ValueError, "指纹"):
            frozen(self.work, ensemble=path)
        for bad in (None, [1., 0.], [0., 0., 1.], [0., "x", 0.]):
            with self.subTest(bias=bad), self.assertRaisesRegex(ValueError, "偏置"):
                write(path, dict(spec, bias=bad))
                frozen(self.work, ensemble=path)
        for bad in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "偏置"):
                validate_mix([1.], [1.], 1, [0., bad, 0.])
        del changed["bias"]
        write(path, changed)
        with self.assertRaisesRegex(ValueError, "成员"):
            frozen(self.work, ensemble=path)

    def test_multimodel_bias_oof_cluster_isolation_and_format_slice(self):
        groups = read(self.source)
        for group in groups:
            group[FIELDS[0]] = "•  " + group[FIELDS[0]]
        write(self.source, groups)
        write(self.split, dict(read(self.split), source_sha256=digest(self.source)))
        self.rows = dataset(self.source, self.split, "dev")
        # 每个成员只能区分一种类别。两者都高估 HLT，并且每条概率可追溯到原行。
        p = np.array([[.33, .04, .63], [.06, .12, .82], [.06, .12, .82]])[self.labels]
        q = np.array([[.10, .08, .82], [.06, .35, .59], [.10, .08, .82]])[self.labels]
        p += np.arange(len(p))[:, None] * np.array([.0001, -.0001, 0.])
        q += np.arange(len(q))[:, None] * np.array([0., .0001, -.0001])
        probs = np.stack([p, q])
        normalized = np.roll(probs, 1, axis=1)
        dirs = [self.make_run("first", p, normalized=normalized[0]),
                self.make_run("second", q, normalized=normalized[1])]
        with patch("track1.ensemble.calibrate", wraps=calibrate) as fit:
            doc = build_ensemble(self.work, self.source, self.split, dirs, self.work / "ensemble.json",
                                 folds=3, calibrate_bias=True)

        oof, formatted, unadjusted = (np.empty_like(p) for _ in range(3))
        held_count = np.zeros(len(p), dtype=int)
        self.assertEqual(len(fit.call_args_list), 4)
        for fold, call in zip(doc["folds"], fit.call_args_list[:-1], strict=True):
            held = np.array([r["cluster"] in fold["held_out_clusters"] for r in self.rows])
            held_count += held
            np.testing.assert_array_equal(call.args[0], probs[:, ~held])
            np.testing.assert_array_equal(call.args[1], self.labels[~held])
            weights, temperatures, bias = (np.array(fold[k]) for k in ("weights", "temperatures", "bias"))
            self.assertTrue((weights > 0).all())
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertEqual(bias[2], 0.)
            for inputs, output in ((probs, oof), (normalized, formatted)):
                scaled = inputs[:, held] ** (1 / temperatures[:, None, None])
                mixture = (weights[:, None, None] * scaled / scaled.sum(axis=2, keepdims=True)).sum(axis=0)
                adjusted = mixture * np.exp(bias)
                output[held] = adjusted / adjusted.sum(axis=1, keepdims=True)
                if inputs is normalized:
                    unadjusted[held] = mixture
        np.testing.assert_array_equal(held_count, np.ones(len(p)))
        np.testing.assert_array_equal(fit.call_args.args[0], probs)
        np.testing.assert_array_equal(fit.call_args.args[1], self.labels)
        np.testing.assert_allclose([r["calibrated_oof"] for r in doc["dev_predictions"]], oof, rtol=1e-13)
        report = doc["metrics"]["calibrated_oof"]
        self.assertEqual(report["macro_f1"], 1.)
        self.assertEqual(report["slices"]["format_normalized"], format_metrics(self.rows, oof, formatted))
        self.assertNotEqual(report["slices"]["format_normalized"], format_metrics(self.rows, oof, unadjusted))
        self.assertEqual(doc["ensemble"]["method"], "calibrated_oof")
        self.assertEqual(doc["ensemble"]["bias"][2], 0.)
        self.cli("freeze", "--ensemble", self.work / "ensemble.json")
        self.assert_frozen_bias_predictions(frozen(self.work)[0])

    def test_single_bias_recovers_empirical_nll_minimum(self):
        counts = np.array([[6, 3, 1], [2, 5, 3], [2, 3, 5]])
        observed = counts / counts.sum(axis=1, keepdims=True)
        bias = np.array([1.2, -.7, 0.])
        raw = (observed / np.exp(bias)) ** 1.7
        raw /= raw.sum(axis=1, keepdims=True)
        probs = np.repeat(raw, counts.sum(axis=1), axis=0)
        labels = np.concatenate([np.repeat(np.arange(3), row) for row in counts])
        params = calibrate([probs], labels, calibrate_bias=True)
        np.testing.assert_allclose(params[1], [1.7], atol=1e-4)
        np.testing.assert_allclose(params[2], bias, atol=1e-4)
        np.testing.assert_allclose(mix([raw], *params), observed, atol=1e-5)

    def test_bias_tie_freezes_equal_and_zero_bias_preserves_exact_zeros(self):
        folder = self.make_run("perfect", np.eye(3)[self.labels])
        path = self.work / "ensemble.json"
        self.cli("ensemble", "--run-dirs", folder, "--calibrate-bias")
        spec, _ = freeze(self.work, ensemble=path)
        self.assertEqual(spec["method"], "equal")
        self.assertEqual((spec["weights"], spec["temperatures"], spec["bias"]), ([1.], [1.], [0.]*3))
        raw = np.array([[0., .2, .8]], dtype=np.float32)
        for bias in (None, spec["bias"]):
            self.assertEqual(mix([raw], [1.], [1.], bias).tobytes(), raw.astype(float).tobytes())

    def test_v2_lock_requires_exact_commit_code_and_weights(self):
        folder = self.make_run("frozen", np.eye(3)[self.labels])
        _, fp = freeze(self.work, run_dir=folder)
        lock = self.work / "freeze.json"
        self.assertEqual(frozen(self.work)[1], fp)
        for field in ("git_head", "code_sha256", "weights_sha256"):
            with self.subTest(field=field):
                write(lock, {**fp, field: "0" * len(fp[field])})
                with self.assertRaisesRegex(ValueError, "指纹"):
                    frozen(self.work)

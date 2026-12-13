import argparse
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from research import fit_native_lolo as fit, lolo_routing as lolo
from track1 import data


class TinyDetector(torch.nn.Module):
    family = "bge-m3"

    def __init__(self, cfg, device):
        super().__init__()
        self.head = torch.nn.Linear(1, 3, device=device)

    def forward(self, ids, mask):
        logits = self.head(ids.float())
        return logits, logits[:, 0], None


class NativeLoloTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.device = torch.device("cpu")
        self.out_root = self.work / "48h/lolo"
        self.groups_by_name = {}
        self.groups = {}

        def group(name, phase, lang, cluster=None):
            gid = f"train-{len(self.groups):05}"
            self.groups_by_name[name] = gid
            self.groups[gid] = [phase, lang, cluster or name]

        group("en", "train", "en")
        for lang in (*lolo.LANGUAGES, "ru", "es", "unknown"):
            group(lang, "train", lang)
            group(f"{lang}-neighbor", "train", "de", cluster=lang)
        group("dev-pt", "dev", "pt", "dev-pt")
        group("dev-pt-neighbor", "dev", "fr", "dev-pt")
        group("dev-ar", "dev", "ar")
        for i in range(35):
            group(f"dev-en-{i}", "dev", "en")
        group("sealed", "blind", "pt")
        self.source = self.work / "raw/train.json"
        self.source.parent.mkdir()
        raw = [dict(group_id=gid, **{key: f"{name}/{label} body" for label, key in enumerate(data.FIELDS)})
               for name, gid in self.groups_by_name.items()]
        self.source.write_text("[\n  " + ",\n  ".join(json.dumps(row) for row in raw) + "\n]\n")
        self.source_sha = data.digest(self.source)
        split = lolo.json_bytes(dict(source_sha256=self.source_sha, groups=self.groups))
        (self.work / "split.json").write_bytes(split)
        trusted = patch.object(lolo, "OFFICIAL_SPLIT_SHA256", lolo.sha256(split))
        trusted.start()
        self.addCleanup(trusted.stop)
        for lang in lolo.LANGUAGES:
            lolo.prepare_lolo(self.work, lang)

    def args(self, lang="pt", model="B", **kwargs):
        return argparse.Namespace(**dict(dict(work=self.work, out_root=None, holdout_lang=lang, model=model,
                                               micro_batch=1, eval_batch=1, source_run_dir=None), **kwargs))

    def partition(self, lang):
        return lolo.native_partition(self.work, *lolo.official_train_dev(self.work), lang)

    def write_a1(self):
        records = []
        for lang, band in zip(lolo.LANGUAGES, lolo.A1_BANDS, strict=True):
            gid = self.groups_by_name[lang]
            records.append(dict(id=f"{gid}/0", parent_group_id=gid, source_cluster_id=lang, lang=lang, label=2,
                                engine="fixture", edit_band=band, text=f"{lang} unseen polish"))
        data.write(self.work / lolo.A1_FILE, records)

    def test_zero_holdout_cluster_leakage_and_only_authorized_rows_decoded(self):
        decode = json.loads
        for lang in lolo.LANGUAGES:
            with self.subTest(lang=lang):
                train_groups, panels, audit = self.partition(lang)
                self.assertNotIn(self.groups_by_name[f"{lang}-neighbor"], train_groups)
                self.assertEqual(set(panels["excluded_train"]), {self.groups_by_name[lang]})
                self.assertEqual(set(audit["cluster_overlap"].values()), {0})

                def authorized_only(blob):
                    self.assertNotIn(b"sealed/", blob)
                    return decode(blob)

                with patch.object(fit.json, "loads", side_effect=authorized_only):
                    rows, monitor, targets = fit.load_native_rows(self.work, self.source_sha, self.groups, train_groups,
                                                                  panels, {}, lang)
                self.assertTrue(all(row["cluster"] != lang for row in rows))
                self.assertEqual(len(monitor), 96)
                self.assertTrue(all(row["lang"] != lang and row["cluster"] != f"dev-{lang}" for row in monitor))
                self.assertTrue(all(row["lang"] == lang for row in targets["dev"]))

    def test_all_suspicious_languages_remove_entire_train_clusters(self):
        for lang in lolo.LANGUAGES:
            train_groups, _, audit = self.partition(lang)
            for suspicious in ("ru", "es", "unknown"):
                with self.subTest(lang=lang, suspicious=suspicious):
                    self.assertNotIn(self.groups_by_name[suspicious], train_groups)
                    self.assertNotIn(self.groups_by_name[f"{suspicious}-neighbor"], train_groups)
            self.assertEqual(audit["suspicious_clusters"], 3)
            self.assertEqual(audit["training_groups_sha256"], lolo.sha256(lolo.json_bytes(train_groups)))
            self.assertNotEqual(audit["training_groups_sha256"], audit["parent_lolo_split_sha256"])

    def test_augmentation_is_inference_only_with_one_targeted_prediction_call(self):
        self.write_a1()

        def fixed_fit(folder, cfg, rows, monitor, device, micro_batch):
            self.assertTrue(all("aug_kind" not in row and "unseen polish" not in row["text"] for row in rows))
            self.assertNotIn("augmentation", cfg)
            self.assertEqual(len(monitor), 96)
            return cfg["epochs"] * math.ceil(len(rows) / 8), "fixture-weights"

        def predict(folder, rows, device, *, eval_batch):
            self.assertEqual(eval_batch, 2)
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(row["lang"] == "pt" for row in rows))
            self.assertEqual([row["aug_kind"] for row in rows if "aug_kind" in row], ["a1"])
            return np.eye(3)[[row["label"] for row in rows]]

        with (patch.object(fit, "fit_final_weights", side_effect=fixed_fit),
              patch.object(fit.train, "predict_rows", side_effect=predict) as inference):
            manifest_path = fit.run(self.args(eval_batch=2), self.device)
        inference.assert_called_once()
        manifest = data.read(manifest_path)
        self.assertEqual(manifest["counts"]["train"]["docs"], 9)
        self.assertEqual(manifest["expected_updates"], 4)
        self.assertEqual(manifest["completion"]["updates"], 4)
        self.assertEqual(manifest["a1_docs"], 1)
        self.assertEqual(manifest["cli"]["eval_batch"], 2)
        self.assertEqual([len(data.read(manifest_path.parent / f"{p}.json")) for p in (*lolo.NATIVE_PANELS, "a1")],
                         [3, 3, 1])
        self.assertFalse((self.work / "runs").exists())

    def run_tiny_training(self, folder, interrupt_at=None):
        folder.mkdir(exist_ok=True)
        cfg = dict(fit.verified_recipe("B"), save_steps=1)
        rows = [{"label": i % 3} for i in range(9)]
        monitor = [dict(id=f"dev-{i}", text=str(i), label=i) for i in range(3)]
        real_fit = fit.train.fit_neural

        def encode(tok, rows, cfg, supervised=True):
            return [dict(tokens=[[row["label"] + 1]], extent=-1., label=row["label"]) for row in rows]

        def train_steps(*args, **kwargs):
            self.assertEqual(kwargs["stop_at"], 4)
            if interrupt_at is not None:
                real_fit(*args, **dict(kwargs, stop_at=interrupt_at))
                raise InterruptedError("模拟断点后中断")
            return real_fit(*args, **kwargs)

        with (patch.object(fit.network, "tokenizer", return_value=SimpleNamespace(pad_token_id=0)),
              patch.object(fit.network, "encode", side_effect=encode),
              patch.object(fit.train, "Detector", TinyDetector),
              patch.object(fit.train, "score", return_value=np.eye(3)),
              patch.object(fit.train, "verify_weights"), patch.object(fit, "verify_weights") as verify,
              patch.object(fit.train, "fit_neural", side_effect=train_steps), redirect_stdout(io.StringIO())):
            updates, sha = fit.fit_final_weights(folder, cfg, rows, monitor, self.device, 1)
            verify.assert_called_once_with(folder / "best.pt", cfg)
            return updates, sha

    def test_final_update_overwrites_first_epoch_monitor_best(self):
        folder = self.work / "fixed"
        updates, final_sha = self.run_tiny_training(folder)
        state = torch.load(folder / "resume.pt", weights_only=True)
        self.assertEqual((state["best_dev"]["epoch"], state["updates"], updates), (1, 4, 4))
        self.assertNotEqual(bytes(state["best_dev"]["weights_sha256"].tolist()).hex(), final_sha)
        final = torch.load(folder / "best.pt", weights_only=True)
        for name, weights in state["weights"].items():
            torch.testing.assert_close(final[name], weights, rtol=0, atol=0)

    def test_interrupted_resume_matches_uninterrupted_and_complete_skips_fit(self):
        full, resumed = self.work / "full", self.work / "resumed"
        expected, _ = self.run_tiny_training(full)
        with self.assertRaises(InterruptedError):
            self.run_tiny_training(resumed, interrupt_at=3)
        self.assertEqual(torch.load(resumed / "resume.pt", weights_only=True)["updates"], 3)
        actual, _ = self.run_tiny_training(resumed)
        self.assertEqual(actual, expected)
        final = torch.load(full / "best.pt", weights_only=True)
        recovered = torch.load(resumed / "best.pt", weights_only=True)
        for name in final:
            torch.testing.assert_close(final[name], recovered[name], rtol=0, atol=0)
        with patch.object(fit.train, "fit_neural", side_effect=AssertionError("已完成断点不得重新训练")):
            cfg = dict(fit.verified_recipe("B"), save_steps=1)
            with patch.object(fit, "verify_weights"):
                self.assertEqual(fit.fit_final_weights(resumed, cfg, [{}] * 9, [], self.device, 1)[0], actual)

    def test_prediction_ids_align_and_reject_duplicates_missing_and_cross_language(self):
        targets = {"excluded_train": [dict(id="pt-train/0", lang="pt")],
                   "dev": [dict(id="pt-dev/0", lang="pt")], "a1": []}
        train = dict(id="pt-train/0", p=[1, 0, 0])
        dev = dict(id="pt-dev/0", p=[0, 1, 0])
        self.assertEqual(fit.split_predictions([dev, train], targets, "pt"),
                         {"excluded_train": [train], "dev": [dev], "a1": []})
        for bad, reason in (([train, train], "重复"), ([train], "缺少"),
                            ([train, dict(dev, id="ar-dev/0")], "切片外")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                fit.split_predictions(bad, targets, "pt")
        with self.assertRaisesRegex(ValueError, "跨语种"):
            fit.split_predictions([dev, train], dict(targets, dev=[dict(targets["dev"][0], lang="ar")]), "pt")

    def complete_predictions(self, lang, direction):
        def finish(folder, cfg, rows, *args):
            updates = cfg["epochs"] * math.ceil(len(rows) / 8)
            fit.train.save_state(folder / "resume.pt", dict(updates=updates))
            (folder / "best.pt").write_bytes(b"fixture verified checkpoint")
            return updates, data.digest(folder / "best.pt")

        def predict(folder, rows, *args, **kwargs):
            out = np.eye(3)[[row["label"] for row in rows]]
            for i, row in enumerate(rows):
                if row["label"] == 2 and row["group"] == self.groups_by_name[lang] and "aug_kind" not in row:
                    g_miss = [1., 0., 0.] if folder.name == "Q4" else [.1, 0., .9]
                    r_miss = [0., 0., 1.] if folder.name == "Q4" else [.55, 0., .45]
                    out[i] = g_miss if direction > 0 else r_miss
                if "aug_kind" in row:
                    out[i] = [1., 0., 0.]
            return out

        for model in lolo.NATIVE_MODELS:
            with (patch.object(fit, "fit_final_weights", side_effect=finish),
                  patch.object(fit.train, "predict_rows", side_effect=predict)):
                fit.run(self.args(lang, model), self.device)

    def test_clones_present_source_configs_for_all_models(self):
        configs = {}
        for model, (candidate, run_id) in fit.RUNS.items():
            path = self.work / "runs" / f"{candidate}-41-{run_id}" / "config.json"
            recipe = fit.verified_recipe(model)
            data.write(path, {"warmup_ratio": 0., "lr_schedule": "constant", **recipe})
            configs[model] = path, recipe
        self.complete_predictions("pt", 1)
        _, _, audit = self.partition("pt")
        for model, (path, recipe) in configs.items():
            with self.subTest(model=model):
                folder = self.out_root / "pt" / model
                manifest = data.read(folder / "manifest.json")
                self.assertEqual(manifest["source_config"],
                                 dict(run_id=fit.RUNS[model][1], path=str(path.resolve()), sha256=data.digest(path)))
                expected = dict(recipe, split=audit["training_groups_sha256"])
                self.assertEqual(manifest["config"], expected)
                self.assertEqual(data.read(folder / "config.json"), expected)

    def test_model_runs_require_matching_weights_and_final_resume_checkpoint(self):
        self.complete_predictions("pt", 1)
        folder = self.out_root / "pt/B"
        resume, weights = folder / "resume.pt", folder / "best.pt"
        updates = data.read(folder / "manifest.json")["expected_updates"]
        predictions = {("pt", "B", "dev"): folder / "dev.json"}

        for path, invalid in ((resume, None), (resume, b"bad checkpoint"), (resume, {"updates": updates - 1}),
                              (weights, None), (weights, b"wrong weights")):
            with self.subTest(path=path.name, invalid=invalid):
                original = path.read_bytes()
                try:
                    if invalid is None:
                        path.unlink()
                    elif isinstance(invalid, dict):
                        fit.train.save_state(path, invalid)
                    else:
                        path.write_bytes(invalid)
                    for root in (self.out_root, None):
                        report = lolo.evaluate_48h(self.work, root, "pt-only", predictions=predictions)
                        self.assertEqual(report["decision"], "REJECT_ABORT_AR")
                        self.assertFalse(report["checks"]["complete_models"])
                        self.assertIn(path.name, report["error"])
                finally:
                    path.write_bytes(original)
        report = lolo.evaluate_48h(self.work, self.out_root, "pt-only", predictions=predictions)
        self.assertEqual(report["decision"], "PROCEED_AR")
        self.assertTrue(report["checks"]["complete_models"])

    def test_exact_r_minus_g_pt_abort_and_full_gate(self):
        self.write_a1()
        self.complete_predictions("pt", -1)
        reject = lolo.evaluate_48h(self.work, self.out_root, "pt-only")
        self.assertEqual(reject["decision"], "REJECT_ABORT_AR")
        self.assertEqual(set(reject["by_language"]), {"pt"})
        self.assertAlmostEqual(reject["by_language"]["pt"]["excluded_train"]["delta"], -4/9)
        self.complete_predictions("pt", 1)
        proceed = lolo.evaluate_48h(self.work, self.out_root, "pt-only")
        self.assertEqual(proceed["decision"], "PROCEED_AR")
        self.assertAlmostEqual(proceed["by_language"]["pt"]["excluded_train"]["delta"], 4/9)
        self.assertEqual(lolo.evaluate_48h(self.work, self.out_root, "full")["decision"], "REJECT")
        self.complete_predictions("ar", 1)
        report = lolo.evaluate_48h(self.work, self.out_root, "full")
        self.assertEqual(report["decision"], "ACCEPT")
        self.assertTrue(report["lang_tag_allowed"])
        self.assertTrue(all(report["checks"].values()))
        np.testing.assert_allclose(report["excluded_train_ci95"], [4/9, 4/9])
        self.assertEqual(report["pooled_dev_lgt_delta"], 0)
        self.assertEqual(report["a1"]["pooled"]["R"]["overall"]["parents"], 2)
        self.assertEqual(report["a1"]["pooled"]["R"]["overall"]["a1_hlt_recall"], 0)
        self.assertEqual(report["a1"]["pooled"]["R"]["by_edit_band"]["light"]["parents"], 1)

        for stage, decision in (("pt-only", "REJECT_ABORT_AR"), ("full", "REJECT")):
            with (self.subTest(stage=stage),
                  patch.object(lolo, "official_train_dev", side_effect=AssertionError("政策禁止时不得读取语种标签"))):
                blocked = lolo.evaluate_48h(self.work, self.out_root, stage, lang_tag_allowed=False)
                self.assertFalse(blocked["lang_tag_allowed"])
                self.assertFalse(blocked["checks"]["lang_tag_allowed"])
                self.assertEqual(blocked["decision"], decision)

        # 概率文件损坏时，只有用于准入的原生切片会使准入失败。
        (self.out_root / "ar/B/a1.json").write_text("[]")
        report = lolo.evaluate_48h(self.work, self.out_root, "full")
        self.assertEqual(report["decision"], "ACCEPT")
        self.assertIn("SHA-256", report["a1"]["ar"]["error"])
        (self.out_root / "ar/B/dev.json").write_text("[]")
        report = lolo.evaluate_48h(self.work, self.out_root, "full")
        self.assertEqual(report["decision"], "REJECT")
        self.assertFalse(report["checks"]["complete_models"])

import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, extent, load_augmentation, normalize, read, write
from track1.experiment import augmentation_options, run_config, sources, train_suite
from track1.network import MODELS, encode, tokenizer, training_loss
from track1.smoke import examples, tiny_models
from track1.train import augmentation_draws, epoch_indices, fit_neural


class AugTrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        words, _ = examples()
        cls.models = tiny_models(Path(tmp.name), words)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "train.json", self.work / "split.json"
        _, groups = examples()
        assignments = {}
        for i, (row, phase) in enumerate(zip(groups[:4], ("train", "train", "dev", "blind"))):
            gid = row["group_id"]
            assignments[gid] = [phase, "en", groups[0]["group_id"] if i == 1 else gid]
        groups[3][FIELDS[0]] = "BLIND_SENTINEL"
        write(self.source, groups[:4])
        self.source.write_bytes(self.source.read_bytes().replace(b"BLIND_SENTINEL", b"\xff"))
        write(self.split, dict(groups=assignments, source_sha256=digest(self.source)))
        self.native, self.dev = [dataset(self.source, self.split, phase) for phase in ("train", "dev")]
        gid, cluster = self.native[3]["group"], self.native[3]["cluster"]
        self.a1 = dict(id=f"{gid}/0", parent_group_id=gid, source_cluster_id=cluster, label=2,
                       lang="en", engine="edit", edit_band="light", text=self.native[3]["text"] + " word1")
        self.a2 = [dict(id=f"{gid}/{i}", parent_group_id=gid, source_cluster_id=cluster, label=i,
                        lang="ru", source_lang="en", text=f"текст {i}", engine="mt") for i in range(3)]
        self.files = [self.work / "a1.json", self.work / "a2.json"]
        write(self.files[0], [self.a1])
        write(self.files[1], self.a2)
        self.args = SimpleNamespace(models=["xlm-B"], seeds=[41], tokens=16, batch=2, accum=1, epochs=1, save_steps=9)

    def suite(self, **kwargs):
        args = SimpleNamespace(**dict(vars(self.args), **kwargs))
        train_suite(self.work, self.source, self.split, args, torch.device("cpu"), self.models, False)

    def test_legacy_id_and_sampling(self):
        cfg = run_config("xlm-B", 41, dict(split="sha", quantized=True), self.args, MODELS)
        self.assertEqual(hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12], "826f56069315")
        indices = list(range(12))
        random.Random(42).shuffle(indices)
        self.assertEqual(epoch_indices(list(range(12)), [], 0, 42), indices)
        native, aug = list(range(6)), [6, 7, 8]
        for share, draws in ((None, 3), (0., 0), (.25, 2), (.5, 6)):
            self.assertEqual(augmentation_draws(len(native), len(aug), share), draws)
            order = epoch_indices(native, aug, draws, 41)
            self.assertEqual(len(order), len(native) + draws)
            self.assertEqual(sorted(i for i in order if i < 6), native)
            self.assertLessEqual(max(order.count(i) for i in aug) - min(order.count(i) for i in aug), 1)
            self.assertEqual(order, epoch_indices(native, aug, draws, 41))

    def test_reject_leak_and_mismatched_provenance_before_fitting(self):
        dev = self.dev[0]
        for bad, reason in [
            (dict(id=dev["id"], parent_group_id=dev["group"], source_cluster_id=dev["cluster"]), "dev"),
            (dict(source_cluster_id=dev["cluster"]), "dev"),
            (dict(parent_group_id=dev["group"]), "dev"),
            (dict(source_cluster_id="unknown"), "train"),
            (dict(parent_group_id=self.native[0]["group"]), "train"),
            (dict(id="demo-03/0", parent_group_id="demo-03", source_cluster_id="demo-03"), "train"),
            (dict(source_sha256="invalid"), "sha256"),
            (dict(lang="es"), "A1"),
        ]:
            with self.subTest(bad=bad):
                write(self.files[0], [dict(self.a1, **bad)])
                with self.assertRaisesRegex(ValueError, reason), patch("track1.experiment.tokenizer") as tok:
                    self.suite(aug_train=self.files)
                tok.assert_not_called()
                self.assertFalse((self.work / "runs").exists())
        with patch("track1.experiment.official", return_value=self.source), patch("track1.experiment.prepare") as prepare:
            sources(self.work, require_split=True)  # 盲折含非法 UTF-8，只能扫描组元数据。
            self.split.unlink()
            with self.assertRaisesRegex(ValueError, "split.json"):
                sources(self.work, require_split=True)
            prepare.assert_not_called()

    def test_computed_and_masked_targets_and_weighted_gradients(self):
        rows, manifest = load_augmentation(self.files, self.native, self.dev)
        self.assertEqual(manifest["by_kind"], dict(a1=1, a2=3))
        cfg = run_config("xlm-B", 41, dict(split="sha", quantized=False), self.args, self.models)
        tok = tokenizer(cfg)
        for mode in ("mask", "computed"):
            cfg["augmentation"] = dict(aug_edit_mode=mode)
            items = encode(tok, rows, cfg)
            a1 = next(r for r in items if r["aug_kind"] == "a1")
            value = extent(normalize(self.native[3]["text"]), normalize(self.a1["text"]))
            self.assertGreater(value, 0)
            self.assertEqual(a1["extent"], value if mode == "computed" else -1.)
            a2 = [r for r in items if r["aug_kind"] == "a2"]
            self.assertEqual([r["label"] for r in a2], [0, 1, 2])
            self.assertTrue(all(r["extent"] == -1. and r["order"] == [-1]*6 for r in a2))

            mixed = [encode(tok, self.native[:1], cfg)[0], a1, *a2]
            logits = torch.randn(5, 3, requires_grad=True)
            edit = torch.zeros(5, requires_grad=True)
            order = torch.zeros(5, 6, requires_grad=True)
            loss = training_loss((logits, edit, order), mixed, "B", .25)
            labels = torch.tensor([0, 2, 0, 1, 2])
            ce = F.cross_entropy(logits, labels, reduction="none")
            expected = (ce[0] + .25 * ce[1:].sum()) / 5
            aux = .5**2 / 2
            if mode == "computed":
                aux = (aux + .25 * (.5 - value)**2 / 2) / 2
            torch.testing.assert_close(loss, expected + .5 * aux)
            loss.backward()
            self.assertTrue(all(logits.grad[i].abs().sum() > 0 for i in range(5)))
            self.assertTrue(torch.equal(edit.grad[2:], torch.zeros(3)))
            self.assertEqual(bool(edit.grad[1]), mode == "computed")
            outputs = (logits[2:], edit[2:], order[2:])
            torch.testing.assert_close(training_loss(outputs, a2, "C", .25), .25 * ce[2:].mean())

    def test_source_copy_rejected_before_json_decode(self):
        copy = self.work / "renamed-augmentation.json"
        blob = self.source.read_bytes()
        copy.write_bytes(blob)
        self.assertFalse(copy.samefile(self.source))
        loads = json.loads

        def check_input(data, *args, **kwargs):
            if data == blob:
                self.fail("官方原始文件副本进入了 JSON 解码器")
            return loads(data, *args, **kwargs)

        with patch("track1.data.json.loads", side_effect=check_input), self.assertRaisesRegex(ValueError, "盲折"):
            self.suite(aug_train=[self.files[0], copy])

    def test_dev_document_text_with_valid_train_provenance(self):
        for dev in self.dev:
            for record in (self.a1, self.a2[1]):
                for text in (dev["text"], " \t" + "\n\u00a0".join(dev["text"].split()) + "\r"):
                    with self.subTest(dev=dev["id"], parent=record["id"], exact=text == dev["text"]):
                        write(self.files[0], [dict(record, text=text)])
                        with self.assertRaisesRegex(ValueError, "dev"), patch("track1.experiment.fit_neural") as fit:
                            self.suite(aug_train=self.files[:1])
                        fit.assert_not_called()

    def test_dev_text_canonical_unicode_collision(self):
        dev = [dict(self.dev[0], text="Café")]
        write(self.files[0], [dict(self.a1, text="Cafe\u0301")])
        with self.assertRaisesRegex(ValueError, "正文与官方 dev"):
            load_augmentation(self.files[:1], self.native, dev)

    def test_undrawn_rows_do_not_change_native_order_targets(self):
        cfg = run_config("xlm-B", 41, dict(split="sha", quantized=False), self.args, self.models)
        cfg.update(variant="D", batch=12)
        tok = tokenizer(cfg)
        native = encode(tok, self.native, cfg)
        for i, item in enumerate(native):
            item.update(label=2, lang="en", coverage=.5, order=[i % 2] * 6)
        extra = [dict(native[0], aug_kind="a1", order=[0] * 6) for _ in range(12)]

        def first_batch(items, options, name):
            with patch("track1.train.training_loss", wraps=training_loss) as loss:
                fit_neural(self.work / name, dict(cfg, **options), items, [], [], tok.pad_token_id,
                           torch.device("cpu"), stop_at=1)
                return loss.call_args.args[1]

        a0 = first_batch(native, {}, "native")
        zero = first_batch(native + extra, dict(augmentation=dict(aug_share=0.)), "zero")
        self.assertEqual(zero, a0)
        # 两次正占比训练抽到同一行，改变其余增强行的顺序标签不能改变该批次。
        indices = epoch_indices(list(range(6)), list(range(6, 18)), 1, cfg["seed"])
        changed = [row if i in indices else dict(row, order=[1] * 6) for i, row in enumerate(native + extra)]
        options = dict(augmentation=dict(aug_share=1 / 7))
        expected = first_batch(native + extra, options, "partial")
        self.assertEqual(expected, first_batch(changed, options, "changed"))
        path = self.work / "partial" / "resume.pt"
        old = torch.load(path, weights_only=True)
        del old["order_shuffle_pool"]
        torch.save(old, path)
        with patch("track1.train.restore", side_effect=AssertionError("使用了含旧顺序目标的权重")):
            self.assertEqual(first_batch(native + extra, options, "partial"), expected)

    def test_old_completed_order_pool_is_retrained_under_same_id(self):
        opts = dict(models=["qwen-D"], aug_train=self.files, aug_share=0.)
        self.suite(**opts)
        folder, = (self.work / "runs").iterdir()
        runtime = read(folder / "runtime.json")
        self.assertEqual(runtime.pop("order_shuffle_pool"), "drawn_epoch_rows")
        write(folder / "runtime.json", runtime)
        with patch("track1.experiment.fit_neural", wraps=fit_neural) as fit:
            self.suite(**opts)
            self.assertEqual(fit.call_args.args[0], folder)
        with patch("track1.experiment.fit_neural", side_effect=AssertionError("重复训练")):
            self.suite(**opts)

    def test_float32_loss_weight_bounds(self):
        items = [dict(label=0, aug_kind="a2")]
        outputs = torch.zeros(1, 3), None, None
        for weight in (0., -1., float("nan"), float("inf"), float("-inf"), 100.01, 1e300, 1e-100):
            with self.subTest(weight=weight):
                with patch("track1.experiment.dataset") as load, self.assertRaisesRegex(ValueError, "aug.loss.weight"):
                    self.suite(aug_train=self.files, aug_loss_weight=weight)
                load.assert_not_called()
                with self.assertRaisesRegex(ValueError, "aug.loss.weight"):
                    training_loss(outputs, items, "A", weight)
        for weight in (2.**-149, .25, 100.):
            args = SimpleNamespace(**vars(self.args), aug_train=self.files, aug_loss_weight=weight)
            self.assertEqual(augmentation_options(args)["aug_loss_weight"], weight)
            self.assertGreater(training_loss(outputs, items, "A", weight).item(), 0.)

    def test_cpu_run_id_manifest_and_blind_isolation(self):
        self.suite()
        base, = (self.work / "runs").iterdir()
        original = digest(base / "best.pt")
        opts = dict(aug_train=self.files, aug_share=.4, aug_loss_weight=.5, aug_edit_mode="computed")
        self.suite(**opts)
        folder, = set((self.work / "runs").iterdir()) - {base}
        manifest = read(folder / "augmentation_manifest.json")
        config = read(folder / "config.json")["augmentation"]
        self.assertEqual(config["file_sha256"], sorted(digest(p) for p in self.files))
        self.assertEqual((manifest["parent_groups"], manifest["source_clusters"], manifest["dev_cluster_overlap"]), (1, 1, 0))
        self.assertEqual((manifest["native_rows"], manifest["aug_draws_per_epoch"]), (6, 4))
        self.assertEqual(manifest["exact_dev_text_overlaps"], 0)
        self.assertEqual(read(folder / "runtime.json")["updates"], 5)
        self.assertEqual(read(folder / "metrics.json")["n"], len(self.dev))
        self.assertEqual(digest(base / "best.pt"), original)
        self.assertEqual(read(base / "metrics.json")["train_quartiles"], read(folder / "metrics.json")["train_quartiles"])
        del manifest["exact_dev_text_overlaps"]
        write(folder / "augmentation_manifest.json", manifest)
        with patch("track1.experiment.fit_neural", side_effect=AssertionError("不应重复训练")):
            self.suite(**dict(opts, aug_train=list(reversed(self.files))))
        self.assertEqual(read(folder / "augmentation_manifest.json")["exact_dev_text_overlaps"], 0)
        for change in (dict(aug_share=.5), dict(aug_loss_weight=.25), dict(aug_edit_mode="mask"), {}):
            if not change:
                with self.files[0].open("ab") as f:
                    f.write(b"\n")
            self.suite(**dict(opts, **change))
        self.assertEqual(len(list((self.work / "runs").iterdir())), 6)

    def test_invalid_options_and_duplicate_rows(self):
        for change in (dict(aug_share=1.), dict(aug_loss_weight=float("nan")), dict(models=["linear"]),
                       dict(aug_share=.5, aug_train=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.suite(**dict(dict(aug_train=self.files), **change))
        with self.assertRaisesRegex(ValueError, "重复"):
            load_augmentation(self.files * 2, self.native, self.dev)
        write(self.files[0], self.a2 + [self.a2[0]])
        with self.assertRaisesRegex(ValueError, "重复"):
            load_augmentation(self.files[:1], self.native, self.dev)

    def test_cli_repeatable_files_and_official_split_guard(self):
        flags = ["track1", "run", "--work", str(self.work), "--aug-train", str(self.files[0]),
                 "--aug-train", str(self.files[1]), "--aug-share", ".25", "--aug-loss-weight", ".5",
                 "--aug-edit-mode", "computed"]
        with (patch.object(sys, "argv", flags), patch("torch.cuda.is_available", return_value=True),
              patch("track1.__main__.sources", return_value=(self.source, self.split)) as prepare_sources,
              patch("track1.__main__.train_suite") as suite):
            main()
        prepare_sources.assert_called_once_with(self.work.resolve(), require_split=True)
        args = suite.call_args.args[3]
        self.assertNotIn("linear", args.models)
        self.assertEqual((args.aug_train, args.aug_share, args.aug_loss_weight, args.aug_edit_mode),
                         (self.files, .25, .5, "computed"))
        with (patch("track1.experiment.DIGEST", digest(self.source)), self.assertRaisesRegex(ValueError, "指纹"),
              patch("track1.experiment.dataset", side_effect=AssertionError("不应解码正文"))):
            self.suite(aug_train=self.files)
        with self.assertRaisesRegex(ValueError, "盲折"):
            self.suite(aug_train=[self.source])

    def test_augmented_resume_replays_epoch_draws(self):
        cfg = run_config("xlm-B", 41, dict(split="sha", quantized=False), self.args, self.models)
        cfg.update(epochs=2, augmentation=dict(aug_share=.6, aug_loss_weight=.5, aug_edit_mode="computed"))
        rows, _ = load_augmentation(self.files, self.native, self.dev)
        tok = tokenizer(cfg)
        args = (cfg, encode(tok, self.native + rows, cfg), encode(tok, self.dev, cfg, supervised=False),
                self.dev, tok.pad_token_id, torch.device("cpu"))
        full, resumed = self.work / "full", self.work / "resumed"
        fit_neural(full, *args)
        fit_neural(resumed, *args, stop_at=10)
        state = torch.load(resumed / "resume.pt", weights_only=True)
        self.assertEqual((state["epoch"], state["offset"]), (1, 4))
        fit_neural(resumed, *args)
        self.assertEqual(read(full / "dev_predictions.json"), read(resumed / "dev_predictions.json"))
        weights = torch.load(resumed / "best.pt", weights_only=True)
        for k, v in torch.load(full / "best.pt", weights_only=True).items():
            self.assertTrue(torch.equal(weights[k], v))

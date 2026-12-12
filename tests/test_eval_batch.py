import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from track1.__main__ import main
from track1.data import dataset, digest, load_augmentation, normalize, read, substitute_augmentation, write
from track1.evaluation import format_probabilities, format_text
from track1.experiment import predict_one, train_suite
from track1.freeze import freeze, frozen, predict_target
from track1.network import DECODERS, Detector, encode, tokenizer
from track1.smoke import examples, tiny_models
from track1.train import EVAL_CHUNK, epoch_indices, fit_neural, predict_rows, save_state, score, trainable

CPU = torch.device("cpu")
HAS_QWEN4 = importlib.util.find_spec("transformers.models.qwen4_moe") is not None


class EvalBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        words, cls.groups = examples()
        with torch.random.fork_rng():
            torch.manual_seed(11)
            cls.models = tiny_models(Path(tmp.name), words)
        cls.models["bge-m3"] = cls.models["xlm"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "source.json", self.work / "split.json"
        groups = self.groups[:6]
        write(self.source, groups)
        parts = {r["group_id"]: ["train" if i < 3 else "dev", "en", r["group_id"]] for i, r in enumerate(groups)}
        write(self.split, dict(groups=parts, source_sha256=digest(self.source)))
        self.native, self.dev = [dataset(self.source, self.split, phase) for phase in ("train", "dev")]
        for i, row in enumerate(self.dev):
            if i % 3 == 1:
                row["text"] = "  - " + row["text"] + "\r\n"
        self.args = SimpleNamespace(models=["xlm-B"], seeds=[41], tokens=20, batch=2, accum=1, epochs=1, save_steps=3)
        self.edits = self.work / "a1.json"
        self.a1 = [dict(id=r["id"], parent_group_id=r["group"], source_cluster_id=r["cluster"], lang=r["lang"],
                        label=2, edit_band="light", engine="edit", text=r["text"] + " word7")
                   for r in self.native[::3][:2]]
        write(self.edits, self.a1)

    def config(self, family, **options):
        path, revision = self.models.get(family, (None, None))
        return dict(dict(family=family, variant="B", model=path, revision=revision, quantized=False, tokens=20,
                         batch=1, accum=3, epochs=2, seed=41, save_steps=3, lr=.001), **options)

    def training_inputs(self, cfg, rows):
        tok = tokenizer(cfg)
        return cfg, encode(tok, rows, cfg), encode(tok, self.dev, cfg, supervised=False), self.dev, tok.pad_token_id, CPU

    def test_best_dev_reuse_after_update_and_completed_checkpoint_resume(self):
        cfg = self.config("xlm")
        args = self.training_inputs(cfg, self.native[:6])
        normalized = [dict(r, text=format_text(r["text"])) for r in self.dev]
        changed = sum(a["text"] != b["text"] for a, b in zip(self.dev, normalized))
        folder = self.work / "run"
        write(folder / "config.json", cfg)
        resume = folder / "resume.pt"
        with (patch("track1.train.score", wraps=score) as scoring,
              patch("track1.train.metrics", return_value={"macro_f1": .8})):
            fit_neural(folder, *args, stop_at=3)
        self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [len(self.dev)])
        checkpoint = torch.load(resume, weights_only=True)
        cached = checkpoint["best_dev"]
        self.assertEqual((checkpoint["epoch"], checkpoint["offset"], cached["epoch"]), (1, 3, 1))
        self.assertEqual(bytes(cached["weights_sha256"].tolist()).hex(), digest(folder / "best.pt"))

        with (patch("track1.train.score", wraps=score) as scoring,
              patch("track1.train.metrics", return_value={"macro_f1": .7}),
              patch("track1.train.report", side_effect=InterruptedError), self.assertRaises(InterruptedError)):
            fit_neural(folder, *args)
        self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [len(self.dev)])
        completed = torch.load(resume, weights_only=True)
        self.assertEqual((completed["epoch"], completed["best_dev"]["epoch"]), (2, 1))

        with patch("track1.train.score", wraps=score) as scoring:
            fit_neural(folder, *args)
        self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [changed])
        ordinary = np.array([r["p"] for r in read(folder / "dev_predictions.json")])
        formatted = np.array([r["p"] for r in read(folder / "dev_format_predictions.json")])
        self.assertEqual(ordinary.tobytes(), cached["probs"].numpy().tobytes())
        self.assertEqual(ordinary.tobytes(), predict_rows(folder, self.dev, CPU).tobytes())
        self.assertEqual(formatted.tobytes(), predict_rows(folder, normalized, CPU).tobytes())

        # 旧断点没有内容指纹时，需用同一最佳权重补算一次原文。
        completed["best_dev"].pop("dev_content_sha256")
        for legacy in (completed, {k: v for k, v in completed.items() if k != "best_dev"}):
            save_state(resume, legacy)
            with patch("track1.train.score", wraps=score) as scoring:
                fit_neural(folder, *args)
            self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [len(self.dev), changed])
            self.assertEqual(formatted.tolist(), [r["p"] for r in read(folder / "dev_format_predictions.json")])

    def test_resume_rescores_dev_when_order_or_text_changes(self):
        cfg = self.config("xlm", epochs=1)
        args = self.training_inputs(cfg, self.native[:6])
        folder = self.work / "run"
        write(folder / "config.json", cfg)
        resume = folder / "resume.pt"
        with patch("track1.train.report", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            fit_neural(folder, *args)
        checkpoint = torch.load(resume, weights_only=True)
        tok = tokenizer(cfg)
        changed = [dict(self.dev[0], text=self.dev[0]["text"] + " word7"), *self.dev[1:]]
        for change, rows in (("order", self.dev[::-1]), ("text", changed)):
            with self.subTest(change=change):
                save_state(resume, checkpoint)
                dev = encode(tok, rows, cfg, supervised=False)
                expected = predict_rows(folder, rows, CPU)
                with patch("track1.train.score", wraps=score) as scoring:
                    fit_neural(folder, cfg, args[1], dev, rows, tok.pad_token_id, CPU)
                self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [len(dev), 3])
                predictions = read(folder / "dev_predictions.json")
                self.assertEqual([r["id"] for r in predictions], [r["id"] for r in rows])
                np.testing.assert_array_equal([r["p"] for r in predictions], expected)

    def test_rejects_cache_when_best_weight_file_changes(self):
        args = self.training_inputs(self.config("xlm"), self.native[:6])
        folder = self.work / "run"
        with patch("track1.train.report", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            fit_neural(folder, *args)
        path = folder / "best.pt"
        weights = torch.load(path, weights_only=True)
        expected = weights["classifier.bias"].clone()
        weights["classifier.bias"] += 5
        save_state(path, weights)
        with patch("track1.train.score", wraps=score) as scoring:
            fit_neural(folder, *args)
        self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [len(self.dev)] * 2 + [3])
        torch.testing.assert_close(torch.load(path, weights_only=True)["classifier.bias"], expected, rtol=0, atol=0)

    def test_resume_promotes_best_weight_after_checkpoint_commit(self):
        args = self.training_inputs(self.config("xlm", epochs=1), self.native[:6])
        folder = self.work / "run"
        replace = Path.replace

        def interrupt(path, target):
            if target == folder / "best.pt":
                raise InterruptedError
            return replace(path, target)

        with patch.object(Path, "replace", interrupt), self.assertRaises(InterruptedError):
            fit_neural(folder, *args)
        state = torch.load(folder / "resume.pt", weights_only=True)
        self.assertEqual(state["epoch"], 1)
        expected = bytes(state["best_dev"]["weights_sha256"].tolist()).hex()
        self.assertEqual(expected, digest(folder / "best.pending.pt"))
        with patch("track1.train.score", wraps=score) as scoring:
            fit_neural(folder, *args)
        self.assertEqual([len(c.args[1]) for c in scoring.call_args_list], [3])
        self.assertEqual(expected, digest(folder / "best.pt"))
        self.assertFalse((folder / "best.pending.pt").exists())

    def check_batch_parity(self, cfg, *, count=21):
        tok = tokenizer(cfg)
        lengths = [0, 21, 1, 4, 19, 9, 8, 2, 11, 3, 10, 6, 15]
        rows = [dict(text=" ".join(f"word{(i + j) % 240}" for j in range(lengths[i % len(lengths)])))
                for i in range(count)]
        items = encode(tok, rows, cfg, supervised=False)
        model = Detector(cfg, CPU, local_files_only=True)
        decoder = cfg["family"] in DECODERS
        pad = tok.eos_token_id if decoder else tok.pad_token_id
        vocab_size = model.core.get_input_embeddings().num_embeddings
        self.assertTrue(0 <= pad < vocab_size)
        self.assertTrue(all(0 <= token < vocab_size for item in items for seq in item["tokens"] for token in seq))
        orders = (list(range(len(items))), list(reversed(range(len(items)))),
                  list(range(0, len(items), 2)) + list(range(1, len(items), 2)))
        for dtype, atol, rtol in ((torch.float32, 2e-6, 1e-5), (torch.bfloat16, 2e-3, 8e-3)):
            with patch("track1.train.amp", side_effect=lambda device: torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16)):
                expected = score(model, items, pad, CPU, 1)
                for order in orders:
                    ordered = [items[i] for i in order]
                    for size in (1, 4, 8):
                        with self.subTest(family=cfg["family"], layout=model.layout, order=order[:4], size=size, dtype=dtype):
                            observed = []
                            with model.register_forward_pre_hook(lambda _, inputs: observed.append(inputs)):
                                result = score(model, ordered, pad, CPU, size)
                            np.testing.assert_allclose(result, expected[order], atol=atol, rtol=rtol)
                            self.assertEqual(len(observed), sum(math.ceil(min(EVAL_CHUNK, count - start) / size)
                                                                for start in range(0, count, EVAL_CHUNK)))
                            expected_sequences = []
                            for start in range(0, count, EVAL_CHUNK):
                                part = ordered[start:start + EVAL_CHUNK]
                                if size > 1:
                                    part = sorted(part, key=lambda item: max(map(len, item["tokens"])))
                                expected_sequences.extend(seq for item in part for seq in item["tokens"])
                            actual = []
                            for ids, mask in observed:
                                for row_ids, row_mask in zip(ids, mask.bool(), strict=True):
                                    actual.append(row_ids[row_mask].tolist())
                                    self.assertTrue(torch.all(row_ids[~row_mask] == pad))
                                    side = row_mask.flip(0) if decoder and size > 1 else row_mask
                                    self.assertTrue(torch.all(side[:-1] >= side[1:]))
                                    if decoder:
                                        self.assertEqual(actual[-1][-1], tok.eos_token_id)
                            self.assertEqual(actual, expected_sequences)

        folder = self.work / cfg["family"]
        write(folder / "config.json", cfg)
        save_state(folder / "best.pt", trainable(model))
        baseline = predict_rows(folder, rows, CPU)
        for size in (4, 8):
            np.testing.assert_allclose(predict_target(self.work, folder, rows[::-1], CPU, eval_batch=size),
                                       baseline[::-1], rtol=1e-5, atol=2e-6)

    def test_batch_parity_xlm_bge_qwen_including_chunk_boundary(self):
        self.check_batch_parity(self.config("xlm"), count=EVAL_CHUNK + 5)
        self.check_batch_parity(self.config("bge-m3", layout="contiguous"))
        self.check_batch_parity(self.config("qwen"))
        self.check_batch_parity(self.config("qwen", layout="contiguous"))

    @unittest.skipUnless(HAS_QWEN4, "需要带 Qwen4 的 Transformers")
    def test_batch_parity_real_qwen4(self):
        from tokenizers.models import WordLevel

        from tests.test_qwen_candidates import QwenCandidates

        base = self.work / "qwen4-base"
        model = QwenCandidates.tiny_multimodal(SimpleNamespace(work=base))
        tok = tokenizer(self.config("qwen"))
        vocab_size = model.config.text_config.vocab_size
        vocab = {word: token for word, token in tok.get_vocab().items() if 0 <= token < vocab_size}
        tok.backend_tokenizer.model = WordLevel(vocab, unk_token=tok.unk_token)
        tok.save_pretrained(base / "tokenizer-compat")
        self.check_batch_parity(self.config("qwen4-35b", model=str(base), layout="contiguous"))

    def test_format_reuse_without_changes(self):
        rows = [dict(text="word1 word2")]
        probs = np.array([[.3, .3, .4]])
        with patch("track1.train.predict_rows", side_effect=AssertionError) as predict:
            self.assertIs(format_probabilities(rows, probs, predict), probs)
        predict.assert_not_called()

    def test_augmentation_rejects_format_normalized_dev_collision(self):
        dev_text = self.dev[1]["text"]
        text = "1. " + format_text(dev_text)
        self.assertNotIn(normalize(text), {normalize(row["text"]) for row in self.dev})
        self.assertEqual(normalize(format_text(text)), normalize(format_text(dev_text)))
        write(self.edits, [dict(self.a1[0], text=text)])
        with self.assertRaisesRegex(ValueError, "正文与官方 dev 文本重叠"):
            load_augmentation([self.edits], self.native, self.dev)

    def suite(self, **options):
        args = SimpleNamespace(**dict(vars(self.args), **options))
        train_suite(self.work, self.source, self.split, args, CPU, self.models, False)
        return [self.work / run["dir"] for run in read(self.work / "comparison.json")["runs"]]

    def test_substitution_preserves_slots_ids_and_resume(self):
        edits, _ = load_augmentation([self.edits], self.native, self.dev)
        replaced = substitute_augmentation(self.native, edits)
        self.assertEqual([r["id"] for r in self.native], [r["id"] for r in replaced])
        changed = {r["group"]: r["text"] for r in edits}
        for native, actual in zip(self.native, replaced, strict=True):
            expected = (dict(native, text=changed[native["group"]], aug_kind="a1")
                        if native["label"] == 2 and native["group"] in changed else native)
            self.assertEqual(actual, expected)
        base, = self.suite()
        with patch("track1.experiment.fit_neural", side_effect=AssertionError("运行身份相同")):
            self.assertEqual(self.suite(eval_batch=8, aug_mode="substitute"), [base])
        append, = self.suite(aug_train=[self.edits])
        self.assertEqual(self.suite(aug_train=[self.edits], aug_mode="append"), [append])
        substitute, = self.suite(aug_train=[self.edits], aug_mode="substitute", eval_batch=4)
        cfg = read(substitute / "config.json")
        self.assertEqual(cfg["augmentation"]["file_sha256"], [digest(self.edits)])
        self.assertEqual(cfg["augmentation"]["aug_mode"], "substitute")
        self.assertNotIn("eval_batch", cfg)
        self.assertNotIn("eval_batch", read(self.work / "comparison.json")["study"])
        self.assertEqual(len({base, append, substitute}), 3)
        self.assertEqual([read(path / "runtime.json")["updates"] for path in (base, append, substitute)], [5, 6, 5])
        manifest = read(substitute / "augmentation_manifest.json")
        self.assertEqual((manifest["native_rows"], manifest["substituted_rows"], manifest["aug_draws_per_epoch"]), (9, 2, 0))
        self.assertEqual(read(base / "metrics.json")["train_quartiles"], read(substitute / "metrics.json")["train_quartiles"])
        changed_mode, = self.suite(aug_train=[self.edits], aug_mode="substitute", aug_edit_mode="computed")
        self.edits.write_bytes(self.edits.read_bytes() + b"\n")
        changed_hash, = self.suite(aug_train=[self.edits], aug_mode="substitute")
        self.assertEqual(len({substitute, changed_mode, changed_hash}), 3)

        args = self.training_inputs(dict(cfg, epochs=2), replaced)
        resumed, full = self.work / "resume", self.work / "full"
        with patch("track1.train.epoch_indices", wraps=epoch_indices) as schedule:
            fit_neural(resumed, *args, stop_at=7)
            checkpoint = torch.load(resumed / "resume.pt", weights_only=True)
            self.assertEqual((checkpoint["epoch"], checkpoint["offset"]), (1, 4))
            fit_neural(resumed, *args)
        self.assertTrue(all(c.args[:3] == (list(range(9)), [], 0) for c in schedule.call_args_list))
        fit_neural(full, *args)
        self.assertEqual(read(resumed / "runtime.json")["updates"], 10)
        torch.testing.assert_close(torch.load(resumed / "best.pt", weights_only=True),
                                   torch.load(full / "best.pt", weights_only=True), rtol=0, atol=0)
        for name in ("dev_predictions.json", "dev_format_predictions.json"):
            self.assertEqual(read(resumed / name), read(full / name))

    def test_substitution_rejects_bad_parents_and_append_options(self):
        dev = self.dev[0]
        bad_cases = (([dict(self.a1[0], id="missing/0")], "train"),
                     ([dict(self.a1[0], id=dev["id"], parent_group_id=dev["group"], source_cluster_id=dev["cluster"])], "dev"),
                     ([self.a1[0], dict(self.a1[0], engine="second")], "父组重复"))
        for rows, reason in bad_cases:
            write(self.edits, rows)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.suite(aug_train=[self.edits], aug_mode="substitute")
        with self.assertRaisesRegex(ValueError, "仅用于.*append"):
            self.suite(aug_train=[self.edits], aug_mode="substitute", aug_share=.2)
        write(self.edits, self.a1)
        edits, _ = load_augmentation([self.edits], self.native, self.dev)
        with self.assertRaisesRegex(ValueError, "缺少 HLT"):
            substitute_augmentation([r for r in self.native if r["label"] != 2], edits)
        with self.assertRaisesRegex(ValueError, "仅支持 A1"):
            substitute_augmentation(self.native, [dict(edits[0], aug_kind="a2")])

    def test_cli_and_frozen_inference_batch(self):
        flags = ["track1", "run", "--work", str(self.work), "--aug-train", str(self.edits),
                 "--aug-mode", "substitute", "--eval-batch", "8"]
        with (patch.object(sys, "argv", flags), patch("torch.cuda.is_available", return_value=True),
              patch("track1.__main__.sources", return_value=(self.source, self.split)),
              patch("track1.__main__.train_suite") as suite):
            main()
        args = suite.call_args.args[3]
        self.assertEqual((args.aug_mode, args.eval_batch), ("substitute", 8))
        folder, = self.suite()
        target, info = freeze(self.work, folder, device=CPU, eval_batch=8)
        self.assertEqual(info["inference"]["batch"], 8)
        self.assertEqual(frozen(self.work, device=CPU, eval_batch=8), (target, info))
        self.assertEqual(frozen(self.work, device=CPU), (target, info))
        self.assertEqual(freeze(self.work, device=CPU), (target, info))
        with self.assertRaisesRegex(ValueError, "冻结指纹不匹配"):
            frozen(self.work, device=CPU, eval_batch=1)
        baseline = predict_rows(folder, self.dev, CPU)
        batched = predict_target(self.work, target, self.dev, CPU, eval_batch=8)
        np.testing.assert_allclose(batched, baseline, rtol=1e-5, atol=2e-6)
        for row, probs in zip(self.dev, batched, strict=True):
            self.assertEqual(predict_one(row["text"], row["lang"], work=self.work), probs.argmax())
        path, output = self.work / "input.json", self.work / "output.json"
        write(path, self.dev)
        with patch.object(sys, "argv", ["track1", "predict", "--work", str(self.work),
                                       "--input", str(path), "--output", str(output)]):
            main()
        self.assertEqual(read(output), [dict(id=row["id"], label=int(p.argmax()))
                                       for row, p in zip(self.dev, batched, strict=True)])

        member = {key: info[key] for key in ("run", "config_sha256", "weights_sha256")}
        member["dev_sha256"] = digest(folder / "dev_predictions.json")
        spec = dict(version=1, split_sha256=info["split_sha256"], members=[member],
                    weights=[1.], temperatures=[1.], bias=[0., 0., 0.])
        path = self.work / "ensemble.json"
        write(path, spec)
        (self.work / "freeze.json").unlink()
        target, info = freeze(self.work, ensemble=path, device=CPU, eval_batch=8)
        self.assertEqual(info["members"][0]["inference"]["batch"], 8)
        self.assertEqual(frozen(self.work, device=CPU), (target, info))
        probs = predict_target(self.work, target, self.dev, CPU, eval_batch=8)
        np.testing.assert_allclose(probs, batched, rtol=1e-5, atol=2e-6)
        self.assertEqual(predict_one(self.dev[0]["text"], work=self.work), probs[0].argmax())

    def test_global_ensemble_skips_zero_weight_members(self):
        spec = dict(version=1, members=[dict(run="skipped"), dict(run="used")],
                    weights=[0., 1.], temperatures=[1., 1.])
        rows = [dict(text="word1"), dict(text="word2")]
        expected = np.array([[.15, .25, .6], [.4, .2, .4]])
        with patch("track1.ensemble.predict_rows", return_value=expected) as predict:
            result = predict_target(self.work, spec, rows, CPU, eval_batch=8)
        predict.assert_called_once_with(self.work / "used", rows, CPU, single=True, eval_batch=8)
        np.testing.assert_array_equal(result, expected)

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from track1.__main__ import main
from track1.data import dataset, prepare, read, write
from track1.ensemble import build_ensemble
from track1.experiment import run_config, train_suite
from track1.freeze import freeze, frozen, predict_target
from track1.network import MODELS, Detector, encode, tokenizer, windows
from track1.smoke import examples, tiny_models
from track1.train import fit_neural, step_lr

CPU = torch.device("cpu")


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        words, groups = examples()
        cls.models = tiny_models(cls.root, words)
        cls.models["xlm-large"] = cls.models["xlm"]
        cls.source, cls.split = cls.root / "raw/train.json", cls.root / "split.json"
        write(cls.source, groups)
        prepare(cls.source, cls.split)
        cls.train = dataset(cls.source, cls.split, "train")[:9]
        cls.rows = dataset(cls.source, cls.split, "dev")

    def config(self, family, **updates):
        model, revision = self.models[family]
        cfg = dict(family=family, quantized=False, variant="B", tokens=12, batch=2, accum=2, seed=11,
                   epochs=2, save_steps=2, lr=.001, model=model, revision=revision)
        return dict(cfg, **updates)

    def test_layout_boundaries_and_limits(self):
        tok = tokenizer(self.config("xlm"))
        text = " ".join(f"word{i}" for i in range(20))
        ids = tok(text, add_special_tokens=False)["input_ids"]
        default = windows(tok, text, 8, "xlm")
        self.assertEqual(default, windows(tok, text, 8, "xlm", "windows"))
        self.assertEqual(len(default[0]), 4)
        for layout, expected in (("contiguous", ids[:6]), ("head_tail", ids[:3]+ids[-3:])):
            sequences, spans = windows(tok, text, 8, "xlm-large", layout)
            self.assertEqual(sequences, [[tok.bos_token_id, *expected, tok.eos_token_id]])
            self.assertEqual(tok(" ".join(spans), add_special_tokens=False)["input_ids"], expected)
            for short in ("", "word0", "word0 word1", "word0 word1 word2"):
                seqs, _ = windows(tok, short, 8, "qwen", layout)
                self.assertEqual(seqs, [tok(short, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]])
        tokenizer(self.config("xlm-large", tokens=127))
        for layout in ("windows", "contiguous", "head_tail"):
            with self.assertRaisesRegex(ValueError, "127"):
                tokenizer(self.config("xlm-large", tokens=128, layout=layout))
        with self.assertRaises(ValueError):
            tokenizer(self.config("qwen", tokens=1))

    def test_lora_targets_and_rank_in_real_backbone(self):
        for mode, rank in (("default", 16), ("extended", 4)):
            cfg = self.config("qwen", lora_rank=rank, lora_targets=mode)
            params = dict(Detector(cfg, CPU).named_parameters())
            adapters = {k.split(".lora_A.")[0].split(".")[-1] for k in params if ".lora_A." in k}
            self.assertIn("in_proj_qkv", adapters)
            self.assertEqual(adapters & {"in_proj_a", "in_proj_b", "in_proj_z"},
                             {"in_proj_a", "in_proj_b", "in_proj_z"} if mode == "extended" else set())
            self.assertTrue(all(v.shape[0] == rank for k, v in params.items() if ".lora_A." in k))

    def test_grad_checkpointing_existing_backbones(self):
        for family in ("xlm", "xlm-large", "qwen"):
            with self.subTest(family=family):
                cfg = self.config(family)
                self.assertFalse(Detector(cfg, CPU).core.is_gradient_checkpointing)
                model = Detector(dict(cfg, grad_checkpointing=True), CPU)
                self.assertFalse(model.core.config.use_cache)
                layers = [m for m in model.core.modules() if getattr(m, "gradient_checkpointing", False)]
                self.assertTrue(layers)
                self.assertTrue(all(m._gradient_checkpointing_func.keywords["use_reentrant"] is False for m in layers))
                seq = torch.ones((4, 6), dtype=torch.long)
                model(seq, torch.ones_like(seq))[0].sum().backward()
                gradients = [p.grad for p in model.core.parameters() if p.grad is not None]
                self.assertTrue(any(torch.count_nonzero(grad) for grad in gradients))

    def test_sweep_flags_and_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            def parse(flags):
                with patch.object(sys, "argv", ["track1", "run", "--work", tmp, *flags]), patch(
                        "track1.__main__.sources", return_value=(self.source, self.split)), patch(
                        "track1.__main__.train_suite") as suite, patch("torch.cuda.is_available", return_value=True):
                    main()
                    return suite.call_args.args[3]

            default = parse([])
            self.assertEqual(default.models, ["linear", "xlm-A", "xlm-B", "qwen-A", "qwen-B", "qwen-C", "qwen-D"])
            self.assertEqual(default.layout, "windows")
            self.assertEqual((default.lr, default.lr_schedule, default.warmup_ratio), (None, "constant", 0.))
            args = parse(["--models", "xlm-large-B", "qwen-A", "--lr", ".0003", "--layout", "contiguous",
                          "--lora-rank", "4", "--lora-targets", "extended", "--warmup-ratio", ".15",
                          "--lr-schedule", "cosine"])
        study = dict(split="sha", quantized=True)
        old = run_config("qwen-A", 41, study, default, MODELS)
        self.assertEqual(old, dict(family="qwen", candidate="qwen-A", variant="A", seed=41, split="sha", version=1,
                                   quantized=True, lr=1e-4, model="Qwen/Qwen3.5-4B-Base",
                                   revision="1001bb4d826a52d1f399e183466143f4da7b741b", tokens=96, accum=8,
                                   batch=1, epochs=1, save_steps=100))
        self.assertEqual(MODELS["xlm"][1], "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089")
        self.assertEqual(MODELS["xlm-large"][0], "FacebookAI/xlm-roberta-large")
        cfg = run_config("xlm-large-B", 41, dict(study, **vars(args)), args, MODELS)
        self.assertEqual((cfg["family"], cfg["variant"], cfg["lr"], cfg["tokens"]), ("xlm-large", "B", .0003, 96))
        self.assertNotIn("lora_targets", cfg)

    def test_cosine_warmup_and_exact_resume(self):
        cfg = self.config("qwen", lr=1., warmup_ratio=.25, lr_schedule="cosine", layout="head_tail", variant="C")
        rates = [step_lr(cfg, i, 8) for i in range(8)]
        np.testing.assert_allclose(rates[:3], [.5, 1., 1.])
        self.assertAlmostEqual(rates[5], .5)
        self.assertTrue(all(a > b for a, b in zip(rates[2:], rates[3:])))
        self.assertEqual([step_lr({"lr": .125}, i, 8) for i in range(8)], [.125]*8)
        cfg["lr"] = .001
        tok = tokenizer(cfg)
        items = encode(tok, self.train, cfg)
        dev = encode(tok, self.rows, cfg, supervised=False)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "full", Path(tmp) / "resume"
            args = (cfg, items, dev, self.rows, tok.pad_token_id, CPU)
            fit_neural(first, *args)
            fit_neural(second, *args, stop_at=4)
            state = torch.load(second / "resume.pt", weights_only=True)
            self.assertEqual((state["epoch"], state["lr_steps"]), (1, 4))
            fit_neural(second, *args)
            self.assertEqual(read(first / "dev_predictions.json"), read(second / "dev_predictions.json"))
            restored = torch.load(second / "best.pt", weights_only=True)
            for key, value in torch.load(first / "best.pt", weights_only=True).items():
                self.assertTrue(torch.equal(value, restored[key]))

    def test_contiguous_neural_frozen_ensemble_exact_probabilities(self):
        args = SimpleNamespace(models=["linear", "xlm-large-B"], seeds=[41], batch=4, accum=2, tokens=24,
                               epochs=1, save_steps=20, layout="contiguous", lr=.0007, warmup_ratio=.1,
                               lr_schedule="cosine")
        train_suite(self.root, self.source, self.split, args, CPU, models=self.models, quantized=False)
        runs = read(self.root / "comparison.json")["runs"]
        model = next(self.root / r["dir"] for r in runs if r["candidate"] == "xlm-large-B")
        cfg = read(model / "config.json")
        self.assertEqual(cfg["layout"], args.layout)
        self.assertEqual(cfg["lr"], args.lr)
        self.assertEqual(cfg["lr_schedule"], args.lr_schedule)
        self.assertEqual(cfg["warmup_ratio"], args.warmup_ratio)
        path = self.root / "ensemble.json"
        doc = build_ensemble(self.root, self.source, self.split, [r["dir"] for r in runs], path)
        # 行为测试固定非平凡的温度与权重，让极小开发集上的平局也覆盖温度缩放路径。
        write(path, dict(doc["ensemble"], weights=[.37, .63], temperatures=[.85, 1.35]))
        freeze(self.root, ensemble=path, device=CPU)
        spec, fp = frozen(self.root, device=CPU)
        neural = next(m for m in fp["members"] if m["model"] != "linear")
        self.assertIn("tokenizer.json", neural["local_base_sha256"])
        self.assertEqual(neural["inference"]["batch"], 1)
        rows = [dict(text=s) for s in ("", "word1 word2", "word3 " * 500)]
        probs = predict_target(self.root, spec, rows, CPU)
        np.testing.assert_array_equal(probs[::-1], predict_target(self.root, spec, rows[::-1], CPU))
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(probs[i:i+1], predict_target(self.root, spec, [row], CPU))

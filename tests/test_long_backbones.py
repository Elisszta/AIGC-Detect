import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sentencepiece as spm
import torch
from transformers import DebertaV2Config, DebertaV2Model, XLMRobertaConfig, XLMRobertaModel, XLMRobertaTokenizer

from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, extent, read, write
from track1.ensemble import build_ensemble
from track1.experiment import blind, run_config, train_suite
from track1.freeze import freeze, frozen, predict_target
from track1.network import MODELS, Detector, batch, encode, tokenizer, windows
from track1.runs import completed
from track1.train import fit_neural, predict_rows

CPU = torch.device("cpu")


class LongBackbones(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        base = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=24)
        bge, md = cls.root / "bge", cls.root / "md"
        words = ["draft", "edited", "generated", "中文", "النص"]
        vocab = [(s, 0.) for s in ["<s>", "<pad>", "</s>", "<unk>", "<mask>", *["▁" + w for w in words]]]
        tok = XLMRobertaTokenizer(vocab=vocab, model_max_length=8192)
        tok.save_pretrained(bge)
        XLMRobertaModel(XLMRobertaConfig(**base, vocab_size=len(tok), max_position_embeddings=8194),
                        add_pooling_layer=False).save_pretrained(bge)
        md.mkdir()
        spm.SentencePieceTrainer.train(sentence_iterator=iter(words), model_prefix=str(md / "spm"), vocab_size=320,
                                       byte_fallback=True, hard_vocab_limit=False, minloglevel=2, pad_id=0, bos_id=1, eos_id=2, unk_id=3,
                                       pad_piece="[PAD]", bos_piece="[CLS]", eos_piece="[SEP]", unk_piece="[UNK]")
        sp = spm.SentencePieceProcessor(model_file=str(md / "spm.model"))
        DebertaV2Model(DebertaV2Config(**base, vocab_size=len(sp)+1, relative_attention=True, position_buckets=32,
                                      norm_rel_ebd="layer_norm", share_att_key=True, pos_att_type=["p2c", "c2p"],
                                      position_biased_input=False)).half().save_pretrained(md)
        cls.models = {"bge-m3": (str(bge), None), "mdeberta": (str(md), None)}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "raw/train.json", self.work / "split.json"
        raw, groups = [], {}
        for i, phase in enumerate(["train"]*3 + ["dev"]*3 + ["blind"]*2):
            gid = str(i)
            texts = [f"draft 中文 {i}", f"generated النص {i}", f"• edited  中文 {i}"]
            raw.append(dict(group_id=gid, **dict(zip(FIELDS, texts))))
            groups[gid] = [phase, "zh", gid]
        write(self.source, raw)
        write(self.split, dict(source_sha256=digest(self.source), groups=groups))
        self.rows = dataset(self.source, self.split, "dev")
        self.args = SimpleNamespace(batch=2, accum=1, tokens=16, epochs=2, save_steps=5, seeds=[41])
        self.study = dict(split=digest(self.split), quantized=False, layout="contiguous", grad_checkpointing=True)

    def config(self, family, **options):
        return run_config(family + "-B", 41, dict(self.study, **options), self.args, self.models)

    def test_cli_and_legacy_run_hashes(self):
        def parse(*flags):
            with patch.object(sys, "argv", ["track1", "run", "--work", str(self.work), *flags]), patch(
                    "track1.__main__.sources", return_value=(self.source, self.split)), patch(
                    "track1.__main__.train_suite") as suite, patch("torch.cuda.is_available", return_value=True):
                main()
            return suite.call_args.args[3]

        default = parse()
        self.assertIsNone(default.lora_rank)
        self.assertFalse(default.grad_checkpointing)
        self.assertEqual(default.edit_target, "ngram3")
        args = parse("--models", "bge-m3-A", "bge-m3-B", "mdeberta-A", "mdeberta-B", "--lora-rank", "16",
                     "--grad-checkpointing", "--edit-target", "multiscale")
        self.assertTrue(args.grad_checkpointing)
        self.assertEqual(args.edit_target, "multiscale")
        self.assertEqual(self.config("bge-m3", lora_rank=args.lora_rank)["lora_rank"], 16)
        self.assertNotIn("lora_rank", self.config("bge-m3"))
        self.assertNotIn("lora_rank", self.config("mdeberta", lora_rank=4))
        self.assertEqual(MODELS["bge-m3"], ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"))
        self.assertEqual(MODELS["mdeberta"], ("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d"))
        # 用修改前的 run_config 生成，覆盖所有既有候选，包括显式指定 Qwen 默认秩的情况。
        names = ["linear", "xlm-A", "xlm-B", "qwen-A", "qwen-B", "qwen-C", "qwen-D",
                 "xlm-large-A", "xlm-large-B", "lexical", "lexical-style"]
        cases = [
            (dict(edit_target="ngram3", grad_checkpointing=False, lora_rank=16),
             "db579a34a94d 41afb03ad8c0 acbdb05f745c 3bf856330cba 4bf3fca4c0c6 bafcda67dc4d e581a59e399b "
             "5980c1884934 871dc7c1a9a5 d718d432441e de858fb00921"),
            (dict(lora_rank=4, layout="contiguous", lr_schedule="cosine", warmup_ratio=.1, lora_targets="extended"),
             "db579a34a94d fa9ac4af90b1 ea350fa19be4 7c3cbb808ba8 50bf1e9b372b 191966a39489 cfb24855f2cc "
             "24e699cce1f6 f9107f85b759 d718d432441e de858fb00921"),
        ]
        for options, expected in cases:
            for name, key in zip(names, expected.split(), strict=True):
                cfg = run_config(name, 41, dict(split="sha", quantized=True, **options), default, MODELS)
                self.assertEqual(hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12], key, name)

    def test_bge_long_layout_and_trainable_parameters(self):
        cfg = self.config("bge-m3")
        tok = tokenizer(dict(cfg, tokens=8192), local_files_only=True)
        with self.assertRaisesRegex(ValueError, "8192"):
            tokenizer(dict(cfg, tokens=8193))
        text = "draft " * 2100
        ids = tok(text, add_special_tokens=False)["input_ids"]
        for rank, limit in ((None, 1024), (4, 1024), (4, 2048)):
            with self.subTest(rank=rank, tokens=limit):
                sequences, spans = windows(tok, text, limit, "bge-m3", "contiguous")
                self.assertEqual(sequences, [[tok.bos_token_id, *ids[:limit-2], tok.eos_token_id]])
                self.assertEqual(sum(len(span.split()) for span in spans), limit - 2)
                model = Detector(dict(cfg, lora_rank=rank, tokens=limit), CPU)
                self.assertFalse(model.core.config.use_cache)
                self.assertTrue(model.core.is_gradient_checkpointing)
                layer = model.core.encoder.layer[0]
                self.assertIs(layer._gradient_checkpointing_func.keywords["use_reentrant"], False)
                model(*batch([dict(tokens=sequences)], tok.pad_token_id, CPU))[0].sum().backward()
                params = dict(model.core.named_parameters())
                trained = {k for k, v in params.items() if v.requires_grad}
                if rank:
                    modules = {k.split(".lora_")[0].removeprefix("encoder.layer.0.") for k in trained}
                    self.assertEqual(modules, {"attention.self.query", "attention.self.key", "attention.self.value",
                                               "attention.output.dense", "intermediate.dense", "output.dense"})
                    self.assertTrue(all(torch.count_nonzero(params[k].grad) for k in trained if ".lora_B." in k))
                else:
                    self.assertEqual(trained, params.keys())
                    self.assertGreater(torch.count_nonzero(model.core.get_input_embeddings().weight.grad), 0)

    def test_mdeberta_spm_offsets_limits_and_model(self):
        cfg = self.config("mdeberta")
        tok = tokenizer(dict(cfg, tokens=512), local_files_only=True)
        self.assertIsInstance(tok.sp, spm.SentencePieceProcessor)
        self.assertEqual((tok.pad_token_id, tok.cls_token_id, tok.sep_token_id), (0, 1, 2))
        sp = spm.SentencePieceProcessor(model_file=str(Path(cfg["model"]) / "spm.model"))
        text = "draft 中文 النص"
        encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        self.assertEqual(encoded.input_ids, sp.encode(text))
        self.assertEqual(len(encoded.offset_mapping), len(encoded.input_ids))
        self.assertTrue(all(0 <= a <= b <= len(text) for a, b in encoded.offset_mapping))
        with self.assertRaisesRegex(ValueError, "512"):
            tokenizer(dict(cfg, tokens=513))
        model = Detector(cfg, CPU)
        self.assertIsInstance(model.core, DebertaV2Model)
        self.assertEqual(model.core.get_input_embeddings().weight.dtype, torch.float32)
        self.assertIs(model.core.encoder.layer[0]._gradient_checkpointing_func.keywords["use_reentrant"], False)
        sequences, _ = windows(tok, text * 100, 512, "mdeberta", "contiguous")
        self.assertEqual((len(sequences[0]), sequences[0][0], sequences[0][-1]), (512, 1, 2))
        self.assertEqual(model(*batch([dict(tokens=sequences)], 0, CPU))[0].shape, (1, 3))

    def test_mdeberta_sentencepiece_parity(self):
        cfg = self.config("mdeberta")
        tok = tokenizer(cfg, local_files_only=True)
        sp = spm.SentencePieceProcessor(model_file=str(Path(cfg["model"]) / "spm.model"))
        self.assertTrue(any(sp.is_byte(i) for i in sp.encode("𠀀")))
        specials = ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"]
        for text in ["ｄｒａｆｔ", "ﬁ", "draft\u00a0edited", "  中文\tالنص  ", "𠀀👩🏽", "", "\u00a0",
                     *specials, "[CLS]ｄｒａｆｔ[MASK]ﬁ[SEP]中文[PAD][UNK]"]:
            with self.subTest(text=text):
                ids = sp.encode(text)
                encoded = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                self.assertEqual(encoded.input_ids, ids)
                self.assertEqual(encoded.offset_mapping, [(p.begin, p.end) for p in sp.encode_as_immutable_proto(text).pieces])
                framed = sp.encode(text, add_bos=True, add_eos=True)
                self.assertEqual(tok.encode(text), framed)
                with_specials = tok(text, return_offsets_mapping=True)
                self.assertEqual(with_specials.input_ids, framed)
                self.assertEqual(with_specials.offset_mapping, [(0, 0), *encoded.offset_mapping, (0, 0)])
                self.assertEqual(windows(tok, text, 512, "mdeberta", "contiguous")[0], [framed])
        self.assertEqual(tok.convert_tokens_to_ids(specials), [sp.bos_id(), sp.eos_id(), sp.pad_id(), sp.unk_id(), len(sp)])

    def test_multiscale_targets_and_masks(self):
        # 最后一个字符替换，各阶的相似度是 (7-n)/(8-n)。
        cos = [(7-n)/(8-n) for n in range(1, 8)]
        original, edited = "abcdefg", "abcdefX"
        self.assertAlmostEqual(extent(original, edited), 1 - sum(cos[:3])/3)
        multi = 1 - sum(n*c for n, c in enumerate(cos, 1))/28
        self.assertAlmostEqual(extent(original, edited, "multiscale"), multi)
        self.assertAlmostEqual(extent("ab", "ac", "multiscale"), 1 - .5/3)
        self.assertAlmostEqual(extent("aaab", "baaa", "multiscale"), .59)
        for text, other, expected in [("", "x", -1), ("中", "中", 0), ("文", "字", 1), (original, original, 0)]:
            self.assertEqual(extent(text, other, "multiscale"), expected)
        cfg = self.config("bge-m3", edit_target="multiscale")
        tok = tokenizer(cfg)
        rows = [dict(group="g", lang="en", original=original, text=t, label=y)
                for y, t in [(0, original), (1, edited), (2, edited), (2, "ABCDEFG"), (2, " ")]]
        vals = [v["extent"] for v in encode(tok, rows, cfg)]
        np.testing.assert_allclose(vals, [0., 1., multi, -1., -1.])
        self.assertEqual(encode(tok, [dict(text=edited)], cfg, supervised=False), [dict(tokens=encode(tok, rows, cfg)[2]["tokens"])])

    def test_resume_and_completed_weight_integrity(self):
        for family, rank in [("bge-m3", None), ("bge-m3", 4), ("mdeberta", None)]:
            with self.subTest(family=family, rank=rank):
                cfg = self.config(family, lora_rank=rank, edit_target="multiscale")
                training = dataset(self.source, self.split, "train")[:4]
                if family == "bge-m3":
                    cfg["tokens"] = 1024
                    training[1]["text"] = "generated " * 1100
                tok = tokenizer(cfg)
                items = encode(tok, training, cfg)
                dev = encode(tok, self.rows, cfg, supervised=False)
                args = cfg, items, dev, self.rows, tok.pad_token_id, CPU
                baseline, resume = [self.work / f"{family}-{rank}-{s}" for s in ("full", "resume")]
                for folder in (baseline, resume):
                    write(folder / "config.json", cfg)
                fit_neural(baseline, *args, stop_at=4)
                fit_neural(resume, *args, stop_at=3)
                checkpoint = torch.load(resume / "resume.pt", weights_only=True)
                self.assertEqual((checkpoint["epoch"], checkpoint["offset"]), (1, 2))
                fit_neural(resume, *args, stop_at=4)
                final = torch.load(baseline / "resume.pt", weights_only=True)
                replay = torch.load(resume / "resume.pt", weights_only=True)
                for k, v in final["weights"].items():
                    self.assertTrue(torch.equal(v, replay["weights"][k]), k)
                self.assertTrue(torch.equal(final["rng"], replay["rng"]))
                for folder in (baseline, resume):
                    fit_neural(folder, *args)
                self.assertEqual(read(baseline / "dev_predictions.json"), read(resume / "dev_predictions.json"))
                best = torch.load(resume / "best.pt", weights_only=True)
                for k, v in torch.load(baseline / "best.pt", weights_only=True).items():
                    self.assertTrue(torch.equal(v, best[k]), k)
                run = completed(self.work, resume, self.rows, digest(self.split))
                np.testing.assert_array_equal(run.probs[::-1], predict_rows(resume, self.rows[::-1], CPU))
                np.testing.assert_array_equal(run.probs[1:2], predict_rows(resume, self.rows[1:2], CPU))
                # 刷新摘要，确保结构校验独立识别缺层、错秩、冗余主干和检测头。
                path = resume / "best.pt"
                key = next(k for k in best if k.startswith("core.") and (not rank or ".lora_B." in k))
                for state in ({k: v for k, v in best.items() if k != key}, dict(best, **{key: best[key][:1]}),
                              dict(best, **{"core.unexpected": torch.ones(1)}), dict(best, unexpected=torch.ones(1))):
                    torch.save(state, path)
                    metrics = dict(read(resume / "metrics.json"), weights_sha256=digest(path))
                    write(resume / "metrics.json", metrics)
                    with self.assertRaisesRegex(ValueError, "权重"):
                        completed(self.work, resume, self.rows, digest(self.split))

    def test_lexical_style_ensemble_freeze_blind_and_predict(self):
        args = self.args
        args.models = ["bge-m3-A", "bge-m3-B", "mdeberta-A", "mdeberta-B", "lexical-style"]
        args.grad_checkpointing, args.edit_target, args.layout, args.epochs = True, "multiscale", "contiguous", 1
        args.lora_rank = 4
        train_suite(self.work, self.source, self.split, args, CPU, models=self.models, quantized=False)
        runs = {r["candidate"]: r["dir"] for r in read(self.work / "comparison.json")["runs"]}
        self.assertEqual(set(runs), set(args.models))
        path = self.work / "ensemble.json"
        members = [runs[k] for k in ("bge-m3-B", "mdeberta-A", "lexical-style")]
        build_ensemble(self.work, self.source, self.split, members, path, folds=3)
        freeze(self.work, ensemble=path, device=CPU)
        spec, fingerprint = frozen(self.work, device=CPU)
        self.assertEqual([m["run"] for m in fingerprint["members"]], members)
        self.assertEqual(fingerprint["members"][0]["inference"]["batch"], 1)
        self.assertIn("spm.model", fingerprint["members"][1]["local_base_sha256"])
        self.assertEqual(fingerprint["members"][1]["inference"]["tokenizer_file_order"], ["spm.model", "tokenizer.json"])
        result = blind(self.work, CPU, ensemble=path)
        self.assertEqual(result["metrics"]["n"], 6)
        self.assertIn("format_normalized", result["metrics"]["slices"])
        rows = [dict(id=i, text=text) for i, text in enumerate(["", "edited 中文", "draft " * 100, "النص"])]
        p = predict_target(self.work, spec, rows, CPU)
        order = [2, 0, 3, 1]
        shuffled = [rows[i] for i in order]
        np.testing.assert_array_equal(p[order], predict_target(self.work, spec, shuffled, CPU))
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(p[i:i+1], predict_target(self.work, spec, [row], CPU))
        input_path, output = self.work / "input.json", self.work / "output.json"
        write(input_path, shuffled)
        with patch.object(sys, "argv", ["track1", "predict", "--work", str(self.work), "--input", str(input_path),
                                        "--output", str(output)]), patch("torch.cuda.is_available", return_value=False):
            main()
        self.assertEqual(read(output), [dict(id=i, label=int(p[i].argmax())) for i in order])

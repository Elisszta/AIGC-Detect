import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.nn import functional as F
from transformers import AutoModel, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, metrics, read, write
from track1.ensemble import build_ensemble
from track1.experiment import run_config, train_suite
from track1.freeze import freeze, frozen, predict_target
from track1.network import MODELS, Detector, batch, encode, tokenizer, training_loss, windows
from track1.runs import completed
from track1.train import fit_neural, predict_rows, report, save_dev_metrics, save_probabilities, save_state, trainable

CPU = torch.device("cpu")


class Qwen3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        base = Path(tmp.name)
        words = ["</s>", "<unk>", "draft", "edited", "generated", "中文", *map(str, range(32))]
        tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
        tok.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="</s>", eos_token="</s>", unk_token="<unk>",
                                model_max_length=8192).save_pretrained(base)
        config = Qwen3Config(vocab_size=len(words), hidden_size=24, intermediate_size=40, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1536,
                             tie_word_embeddings=True, eos_token_id=0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            Qwen3ForCausalLM(config).save_pretrained(base)
        cls.models = {"qwen3": (str(base), None)}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "raw/train.json", self.work / "split.json"
        raw, groups = [], {}
        for i in range(6):
            texts = [f"draft 中文 {i}", f"generated {i}", f"• edited  中文 {i}"]
            raw.append(dict(group_id=str(i), **dict(zip(FIELDS, texts))))
            groups[str(i)] = ["train" if i < 3 else "dev", "zh", str(i)]
        write(self.source, raw)
        write(self.split, dict(source_sha256=digest(self.source), groups=groups))
        self.rows = dataset(self.source, self.split, "dev")
        self.args = SimpleNamespace(batch=2, accum=2, tokens=16, epochs=2, save_steps=3, seeds=[41])
        self.cfg = run_config("qwen3-B", 41, dict(split=digest(self.split), quantized=False), self.args, self.models)

    def test_native_sdpa_and_trainable_parameters(self):
        for options, rank in [({}, 16), (dict(lora_rank=3, grad_checkpointing=True), 3)]:
            with (
                self.subTest(rank=rank),
                patch.object(AutoModel, "from_pretrained", wraps=AutoModel.from_pretrained) as load,
                patch.object(Qwen3ForCausalLM, "__init__", side_effect=AssertionError("不应构造语言模型头")),
            ):
                model = Detector(dict(self.cfg, **options), CPU, local_files_only=True)
                self.assertEqual(load.call_args.kwargs["attn_implementation"], "sdpa")
                self.assertIsInstance(model.core, Qwen3Model)
                self.assertIsNone(model.core.get_output_embeddings())
                self.assertEqual(model.core.config._attn_implementation, "sdpa")
                self.assertFalse(model.core.config.use_cache)
                self.assertEqual(model.core.is_gradient_checkpointing, bool(options))
                targets = ["self_attn." + s + "_proj" for s in ("q", "k", "v", "o")]
                targets += ["mlp." + s + "_proj" for s in ("gate", "up", "down")]
                expected = {f"layers.{i}.{name}.lora_{ab}.default.weight"
                            for i in range(2) for name in targets for ab in "AB"}
                trained = {k: p for k, p in model.core.named_parameters() if p.requires_grad}
                self.assertEqual(set(trained), expected)
                for name, param in trained.items():
                    self.assertEqual(param.shape[0 if ".lora_A." in name else 1], rank)
                for layer in model.core.layers:
                    self.assertTrue(layer.self_attn.is_causal)
                    if options:
                        self.assertIs(layer._gradient_checkpointing_func.keywords["use_reentrant"], False)
                ids = torch.tensor([[2, 3, 4, 0]] * 4)
                with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
                    logits = model(ids, torch.ones_like(ids))[0]
                    self.assertEqual(sdpa.call_count, len(model.core.layers))
                logits.sum().backward()
                self.assertTrue(all(p.grad is not None and p.grad.count_nonzero()
                                    for k, p in trained.items() if ".lora_B." in k))

    def test_nf4_loader_arguments(self):
        cfg = dict(self.cfg, quantized=True)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            Detector(cfg, CPU)
        # 用 CPU 主干代替量化加载结果，实际执行 PEFT 准备步骤，检查 NF4 的默认梯度检查点。
        backbone = Qwen3Model.from_pretrained(cfg["model"], local_files_only=True)
        backbone.is_loaded_in_4bit = True
        with (
            patch("torch.cuda.is_bf16_supported", return_value=True),
            patch("track1.network.BitsAndBytesConfig") as bnb,
            patch.object(AutoModel, "from_pretrained", return_value=(backbone, {})) as load,
            patch("track1.network.qwen_lora", side_effect=InterruptedError),
            self.assertRaises(InterruptedError),
        ):
            Detector(cfg, torch.device("cuda:1"))
        bnb.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                    bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs = load.call_args.kwargs
        self.assertIs(kwargs["quantization_config"], bnb.return_value)
        self.assertEqual((kwargs["device_map"], kwargs["dtype"], kwargs["attn_implementation"]),
                         ({"": 1}, torch.bfloat16, "sdpa"))
        self.assertFalse(kwargs["config"].use_cache)
        for layer in backbone.layers:
            self.assertIs(layer._gradient_checkpointing_func.keywords["use_reentrant"], False)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "需要 BF16 CUDA")
    def test_cuda_nf4_default_checkpointing(self):
        from bitsandbytes.nn import Linear4bit
        device = torch.device("cuda:0")
        model = Detector(dict(self.cfg, quantized=True), device)
        self.assertTrue(model.core.is_loaded_in_4bit)
        for layer in model.core.layers:
            self.assertIs(layer._gradient_checkpointing_func.keywords["use_reentrant"], False)
            self.assertIsInstance(layer.self_attn.q_proj.base_layer, Linear4bit)
        ids = torch.tensor([[2, 3, 0]] * 4, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, torch.ones_like(ids))[0]
        logits.sum().backward()
        self.assertTrue(model.core.layers[0].self_attn.q_proj.lora_B.default.weight.grad.count_nonzero())

    def test_layout_limits_and_last_nonpadding_pooling(self):
        tok = tokenizer(dict(self.cfg, tokens=1536))
        text = " ".join(str(i % 31) for i in range(1800))
        ids = tok.encode(text, add_special_tokens=False)
        for layout, limit in [("contiguous", 1024), ("head_tail", 1536)]:
            with self.subTest(layout=layout):
                room = limit - 1
                expected = ids[:room] if layout == "contiguous" else ids[:room//2] + ids[-(room-room//2):]
                seqs, spans = windows(tok, text, limit, "qwen3", layout)
                self.assertEqual(seqs, [expected + [tok.eos_token_id]])
                self.assertEqual(tok.encode(" ".join(spans), add_special_tokens=False), expected)
                model = Detector(dict(self.cfg, layout=layout, tokens=limit), CPU).eval()
                records = [dict(tokens=seqs), dict(tokens=[[2, 3, 0]]), dict(tokens=[[0]])]
                inputs, mask = batch(records, tok.pad_token_id, CPU)
                with torch.no_grad(), patch.object(model.project, "forward", wraps=model.project.forward) as project:
                    hidden = model.core(input_ids=inputs, attention_mask=mask).last_hidden_state
                    model(inputs, mask)
                pooled = project.call_args.args[0]
                torch.testing.assert_close(pooled[:, -1], hidden[[0, 1, 2], [room, 2, 0]], rtol=0, atol=0)
                torch.testing.assert_close(pooled[0, :3], hidden[0, [room//4-1, room//2-1, room//2+(room-room//2)//2-1]])
        for layout in ("windows", "contiguous", "head_tail"):
            with self.assertRaisesRegex(ValueError, "1536"):
                tokenizer(dict(self.cfg, tokens=1537, layout=layout))
        seqs, _ = windows(tok, "0 1 2 3 4", 4, "qwen3")
        self.assertEqual(seqs, [[ids[0], 0], [ids[1], 0], [ids[2], 0], [ids[3], ids[4], 0]])
        model = Detector(self.cfg, CPU).eval()
        inputs, mask = batch([dict(tokens=seqs)], tok.pad_token_id, CPU)
        with torch.no_grad(), patch.object(model.project, "forward", wraps=model.project.forward) as project:
            hidden = model.core(input_ids=inputs, attention_mask=mask).last_hidden_state
            model(inputs, mask)
        torch.testing.assert_close(project.call_args.args[0][0], hidden[range(4), [1, 1, 1, 2]], rtol=0, atol=0)

    def test_edit_target_and_variant_loss(self):
        tok = tokenizer(self.cfg)
        row = dict(text="abcdefx", original="abcdefg", group="g", lang="en", label=2)
        outputs = (torch.zeros(1, 3), torch.zeros(1), torch.zeros(1, 6))
        for target, orders in [("ngram3", range(1, 4)), ("multiscale", range(1, 8))]:
            items = encode(tok, [row], dict(self.cfg, edit_target=target))
            weights = [n if target == "multiscale" else 1 for n in orders]
            expected = np.average([1 / (8-n) for n in orders], weights=weights)
            self.assertAlmostEqual(items[0]["extent"], expected)
            self.assertAlmostEqual(training_loss(outputs, items, "A").item(), np.log(3))
            self.assertAlmostEqual(training_loss(outputs, items, "B").item(), np.log(3) + .25 * (.5-expected)**2, places=6)

    def test_exact_resume_and_single_record_predictions(self):
        cfg = dict(self.cfg, layout="head_tail", edit_target="multiscale", lr=.001, warmup_ratio=.25,
                   lr_schedule="cosine", grad_checkpointing=True, lora_rank=4)
        tok = tokenizer(cfg)
        args = (cfg, encode(tok, dataset(self.source, self.split, "train"), cfg),
                encode(tok, self.rows, cfg, supervised=False), self.rows, tok.pad_token_id, CPU)
        full, resumed = self.work / "full", self.work / "resumed"
        for folder in (full, resumed):
            write(folder / "config.json", cfg)
        final = {}

        def capture(folder, *args, **kwargs):
            final[folder] = torch.load(folder / "resume.pt", weights_only=True)
            return report(folder, *args, **kwargs)

        with patch("track1.train.report", side_effect=capture):
            fit_neural(full, *args)
            fit_neural(resumed, *args, stop_at=4)
            saved = torch.load(resumed / "resume.pt", weights_only=True)
            self.assertEqual((saved["epoch"], saved["offset"], saved["updates"], saved["lr_steps"]), (1, 4, 4, 4))
            fit_neural(resumed, *args)
        self.assertEqual(final[full]["lr_steps"], 6)
        for key in final[full].keys() - {"seconds"}:
            torch.testing.assert_close(final[full][key], final[resumed][key], rtol=0, atol=0, msg=key)
        torch.testing.assert_close(torch.load(full / "best.pt", weights_only=True),
                                   torch.load(resumed / "best.pt", weights_only=True), rtol=0, atol=0)
        for name in ("dev_predictions.json", "dev_format_predictions.json"):
            self.assertEqual(read(full / name), read(resumed / name))
        run = completed(self.work, resumed, self.rows, digest(self.split))
        order = np.random.default_rng(7).permutation(len(self.rows))
        np.testing.assert_array_equal(predict_rows(resumed, [self.rows[i] for i in order], CPU), run.probs[order])
        np.testing.assert_array_equal(predict_rows(resumed, [self.rows[1]], CPU), run.probs[1:2])

    def test_completed_rejects_corrupt_weights(self):
        path = self.work / "best.pt"
        write(self.work / "config.json", self.cfg)
        state = trainable(Detector(self.cfg, CPU))
        save_state(path, state)
        probs = np.full((len(self.rows), 3), 1/3)
        save_probabilities(self.work / "dev_predictions.json", self.rows, probs)
        scores = metrics(self.rows, probs)
        save_dev_metrics(self.work, scores)
        args = self.work, self.work, self.rows, digest(self.split)
        completed(*args)
        with path.open("ab") as fp:
            fp.write(b"broken")
        with self.assertRaisesRegex(ValueError, "指纹"):
            completed(*args)
        a = "core.layers.1.self_attn.k_proj.lora_A.default.weight"
        b = a.replace("lora_A", "lora_B")
        for key, defect in [(a, "nan"), ("classifier.weight", "inf"), (b, "-inf"), (a, "sparse")]:
            with self.subTest(key=key, defect=defect):
                tensor = state[key].clone()
                if defect == "sparse":
                    tensor = tensor.to_sparse()
                else:
                    tensor[-1, -1] = float(defect)
                save_state(path, {**state, key: tensor})
                save_dev_metrics(self.work, scores)
                with self.assertRaisesRegex(ValueError, "权重"):
                    completed(*args)
        for damaged in [
            {k: v for k, v in state.items() if k not in (a, b)},
            dict(state, **{a: state[a][:1], b: state[b][:, :1]}),
            dict(state, **{b: state[b][:-1]}),
            dict(state, **{"core.embed_tokens.weight": torch.ones(1)}),
            {k: v for k, v in state.items() if k != "edit.bias"},
            dict(state, **{"classifier.weight": state["classifier.weight"][:1]}),
            dict(state, extra=torch.ones(1)),
        ]:
            save_state(path, damaged)
            save_dev_metrics(self.work, scores)
            with self.assertRaisesRegex(ValueError, "权重"):
                completed(*args)
        write(self.work / "config.json", dict(self.cfg, candidate="qwen3-C", variant="C"))
        with self.assertRaisesRegex(ValueError, "候选名"):
            completed(*args)

    def test_cli_training_ensemble_and_freeze(self):
        candidates = ["qwen3-A", "qwen3-B", "lexical-style"]
        flags = ["--work", str(self.work), "--models", *candidates, "--layout", "contiguous", "--tokens", "1024",
                 "--batch", "2", "--accum", "2", "--lr", ".0004", "--warmup-ratio", ".2", "--lr-schedule", "cosine",
                 "--grad-checkpointing", "--edit-target", "multiscale", "--lora-rank", "4"]
        with (
            patch.object(sys, "argv", ["track1", "run", *flags]),
            patch("torch.cuda.is_available", return_value=True),
            patch("track1.__main__.sources", return_value=(self.source, self.split)),
            patch("track1.__main__.train_suite") as suite,
        ):
            main()
        args = suite.call_args.args[3]
        official = run_config("qwen3-A", 41, dict(split=digest(self.split), quantized=True), args, MODELS)
        self.assertEqual((official["model"], official["revision"]),
                         ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"))
        self.assertTrue(official["quantized"])
        self.assertEqual([official[k] for k in ("tokens", "layout", "lora_rank", "grad_checkpointing", "edit_target",
                                                "lr", "lr_schedule", "warmup_ratio")],
                         [1024, "contiguous", 4, True, "multiscale", .0004, "cosine", .2])
        train_suite(self.work, self.source, self.split, args, CPU, models=self.models, quantized=False)
        runs = {(r["candidate"], r["seed"]): r["dir"] for r in read(self.work / "comparison.json")["runs"]}
        self.assertEqual(set(runs), {(c, s) for c in candidates[:2] for s in (41, 73)} | {("lexical-style", 41)})
        members = [runs[c, 41] for c in candidates]
        path = self.work / "ensemble.json"
        build_ensemble(self.work, self.source, self.split, members, path, folds=3)
        freeze(self.work, ensemble=path, device=CPU)
        spec, fp = frozen(self.work, device=CPU)
        self.assertEqual([m["run"] for m in fp["members"]], members)
        for member in fp["members"][:2]:
            settings = member["inference"]
            self.assertEqual((settings["attn_implementation"], settings["use_cache"], settings["batch"]), ("sdpa", False, 1))
            self.assertIn("model.safetensors", member["local_base_sha256"])
        rows = [dict(text=text) for text in ("", "generated 中文", "draft " * 1500)]
        probs = predict_target(self.work, spec, rows, CPU)
        np.testing.assert_array_equal(predict_target(self.work, spec, rows[::-1], CPU), probs[::-1])
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(predict_target(self.work, spec, [row], CPU), probs[i:i+1])

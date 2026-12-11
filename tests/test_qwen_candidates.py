import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model, Qwen3_5ForCausalLM

from track1.__main__ import CANDIDATES, main
from track1.data import digest, read, write
from track1.experiment import run_config, train_suite
from track1.freeze import member
from track1.network import Detector, MODELS, batch, qwen4_device_map, qwen4_fp8_config, tokenizer
from track1.smoke import examples, tiny_models
from track1.train import fit_neural, score


FAMILIES = ("qwen3.5-4b", "qwen3.5-9b", "qwen4-35b")
CPU = torch.device("cpu")
FP8 = "qwen4-35b-fp8"
HAS_QWEN4 = importlib.util.find_spec("transformers.models.qwen4_moe") is not None


class QwenCandidates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        words = [*examples()[0], *"word0123456789Ġ"]
        cls.fixture = tiny_models(Path(tmp.name), words)["qwen"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.args = SimpleNamespace(tokens=96, batch=1, accum=8, epochs=1, save_steps=100, seeds=[41])

    def config(self, family):
        return run_config(f"{family}-B", 41, dict(split="sha", quantized=False), self.args, {family: self.fixture})

    def test_registration_presets_and_existing_run_ids(self):
        self.assertEqual(CANDIDATES, ["linear", "xlm-A", "xlm-B", "qwen-A", "qwen-B", "qwen-C", "qwen-D"])
        names = [f"{family}-B" for family in (*FAMILIES, FP8)]
        with (patch.object(sys, "argv", ["track1", "run", "--work", str(self.work), "--models", *names]),
              patch("torch.cuda.is_available", return_value=True), patch("track1.__main__.sources", return_value=(0, 1)),
              patch("track1.__main__.train_suite") as suite):
            main()
        args = suite.call_args.args[3]
        self.assertEqual(args.models, names)
        study = dict(split="sha", quantized=True)
        models = ("Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-9B-Base", "Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B-FP8")
        for name, model in zip(names, models, strict=True):
            cfg = run_config(name, 41, study, args, MODELS)
            self.assertEqual((cfg["model"], cfg["tokens"], cfg["layout"], cfg["edit_target"], cfg["variant"],
                              cfg["epochs"], cfg["lora_rank"]), (model, 1536, "contiguous", "multiscale", "B", 1, 16))
            self.assertIs(cfg["quantized"], True)
            self.assertIs(cfg["use_kernels"], False)
            self.assertRegex(cfg["revision"], r"^[a-f0-9]{40}$")
        self.assertEqual(cfg["revision"], "96ea0a8503cae69ab63ba4710bce595e50d2998e")
        self.assertEqual(cfg["quantization"], "fp8")
        self.assertTrue(cfg["ple_cpu_offload"] and cfg["grad_checkpointing"])

        # 取自改动前相同 CLI 默认参数生成的目录名。
        legacy = [*CANDIDATES, "xlm-large-A", "xlm-large-B", "bge-m3-A", "bge-m3-B", "mdeberta-A", "mdeberta-B",
                  "qwen3-A", "qwen3-B", "lexical", "lexical-style", "lexical-context"]
        ids = ("db579a34a94d 41afb03ad8c0 acbdb05f745c 3bf856330cba 4bf3fca4c0c6 bafcda67dc4d e581a59e399b "
               "5980c1884934 871dc7c1a9a5 1a3d98ab64d0 a970faafb212 a87c39d8654f b4a3154589d1 f897b4a129eb "
               "378dd79a9f31 d718d432441e de858fb00921 a6a4c9d4e04a").split()
        for name, expected in zip(legacy, ids, strict=True):
            cfg = run_config(name, 41, study, args, MODELS)
            self.assertEqual(hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12], expected, name)

    def test_qwen35_loader_targets_and_training_dispatch(self):
        source, split = self.work / "source", self.work / "split"
        raw = examples()[1][:2]
        write(source, raw)
        groups = {r["group_id"]: [phase, "en", r["group_id"]] for r, phase in zip(raw, ("train", "dev"))}
        write(split, dict(groups=groups, source_sha256=digest(source)))
        models = {family: self.fixture for family in FAMILIES[:2]}
        self.args.models = [f"{family}-B" for family in models]
        tok = tokenizer(self.config(FAMILIES[0]), local_files_only=True)
        self.assertTrue(tok.encode("word17", add_special_tokens=False))
        train_suite(self.work / "default", source, split, self.args, CPU, models, quantized=False)
        self.args.micro_batch = 2
        with (patch.object(Qwen3_5ForCausalLM, "from_pretrained", wraps=Qwen3_5ForCausalLM.from_pretrained) as load,
              patch("track1.experiment.fit_neural", wraps=fit_neural) as fit,
              patch("track1.train.score", wraps=score) as evaluate):
            train_suite(self.work, source, split, self.args, CPU, models, quantized=False)
        self.assertEqual(load.call_count, 2)
        self.assertTrue(all(call.kwargs["use_kernels"] is False for call in load.call_args_list))
        self.assertEqual([call.kwargs["micro_batch"] for call in fit.call_args_list], [2, 2])
        self.assertGreater(evaluate.call_count, 0)
        self.assertTrue(all(call.args[4] == 1 for call in evaluate.call_args_list))
        runs = read(self.work / "comparison.json")["runs"]
        self.assertEqual([r["dir"] for r in runs],
                         [r["dir"] for r in read(self.work / "default/comparison.json")["runs"]])
        self.assertEqual({r["candidate"] for r in runs}, set(self.args.models))
        expected = {"layers.0.linear_attn." + k for k in ("in_proj_qkv", "out_proj")}
        expected.update("layers.1.self_attn." + k for k in ("q_proj", "k_proj", "v_proj", "o_proj"))
        for run in runs:
            state = torch.load(self.work / run["dir"] / "best.pt", weights_only=True)
            adapters = {k.removeprefix("core."): v for k, v in state.items() if k.startswith("core.")}
            self.assertEqual(set(adapters), {f"{key}.lora_{side}.default.weight" for key in expected for side in "AB"})
            self.assertTrue(all(p.shape[0 if ".lora_A." in k else 1] == 16 for k, p in adapters.items()))

    def test_micro_batch_cli_and_run_id(self):
        study = dict(split="sha", quantized=True)
        name = "qwen3.5-4b-B"
        argv = ["track1", "run", "--work", str(self.work), "--models", name]
        configs = []
        with (patch("torch.cuda.is_available", return_value=True),
              patch("track1.__main__.sources", return_value=(0, 1)) as sources,
              patch("track1.__main__.train_suite") as suite):
            for size in (None, 1, 2, 4, 8):
                flags = [] if size is None else ["--micro-batch", str(size)]
                with patch.object(sys, "argv", argv + flags):
                    main()
                args = suite.call_args.args[3]
                self.assertEqual(args.micro_batch, size)
                configs.append(run_config(name, 41, study, args, MODELS))
            sources.reset_mock()
            for size in (-1, 0, 3, 16):
                with (self.subTest(size=size), patch.object(sys, "argv", argv + ["--micro-batch", str(size)]),
                      contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error):
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--micro-batch", stderr.getvalue())
            sources.assert_not_called()
        ids = [hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12] for cfg in configs]
        self.assertEqual(ids, [ids[0]] * len(ids))
        self.assertEqual(configs, [configs[0]] * len(configs))

    def test_micro_batch_gradient_and_logit_equivalence(self):
        self.check_micro_batch_gradients(self.config("qwen3.5-4b"))

    def check_micro_batch_gradients(self, cfg):
        items = [
            dict(tokens=[list(range(4, 4 + i)) + [2]], label=i % 3, extent=-1. if i % 3 == 0 else .2,
                 order=[-1] * (i % 6) + [i % 2] * (6 - i % 6))
            for i in range(11)
        ]
        items[1].update(aug_kind="a1", order=[-1] * 6)
        # 禁用 LoRA dropout，在同一权重下比较重分批后的前向与反传。
        cfg = dict(cfg, variant="C", augmentation=dict(aug_loss_weight=.25))
        model = Detector(cfg, CPU, local_files_only=True)
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.

        def capture(legacy_size, micro_batch):
            config = dict(cfg, batch=legacy_size, accum=8 // legacy_size)
            folder = self.work / f"{legacy_size}-{micro_batch}"
            steps, outputs, sizes = [], [], []

            def forward(_, inputs, result):
                sizes.append(len(inputs[0]))
                outputs.append(tuple(t.detach() for t in result))

            def gradients(parameters, *args):
                steps.append([p.grad.clone() if p.grad is not None else None for p in parameters if p.requires_grad])

            with (model.register_forward_hook(forward), patch("track1.train.Detector", return_value=model),
                  patch("track1.train.torch.nn.utils.clip_grad_norm_", side_effect=gradients),
                  patch.object(torch.optim.AdamW, "step")):
                fit_neural(folder, config, items, [], [], 2, CPU, stop_at=2, micro_batch=micro_batch)
            state = torch.load(folder / "resume.pt", weights_only=True)
            self.assertEqual((state["updates"], state["offset"]), (2, 11))
            size = micro_batch or legacy_size
            self.assertEqual(sizes, [size] * (8 // size + 3 // size) + ([3 % size] if 3 % size else []))
            return tuple(torch.cat(values) for values in zip(*outputs, strict=True)), steps

        singles = capture(1, 1)
        torch.testing.assert_close(capture(1, None), singles, rtol=0, atol=0)
        for size in (2, 4, 8):
            with self.subTest(micro_batch=size):
                torch.testing.assert_close(capture(1, size), singles, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(capture(2, 1), capture(2, None), rtol=1e-4, atol=2e-6)

    def check_decoder_padding(self, cfg):
        # EOS 与 PAD 共用 ID。空正文、长短不一的文本、同一批中样本换位。
        model = Detector(cfg, CPU, local_files_only=True).eval()
        layout = cfg.get("layout", "windows")
        records = [
            dict(tokens=[[2]] * 4 if layout == "windows" else [[2]]),
            dict(tokens=[[3, 4, 2], [5, 2], [6, 2], [7, 8, 9, 2]]
                 if layout == "windows" else [[3, 4, 5, 6, 7, 8, 9, 2]]),
        ]
        with torch.inference_mode():
            expected = tuple(torch.cat(values) for values in zip(*(model(*batch([r], 2, CPU)) for r in records)))
            for ordered in (records, records[::-1]):
                ids, mask = batch(ordered, 2, CPU)
                left = (torch.arange(ids.shape[1]) + mask.sum(-1, keepdim=True)) % ids.shape[1]
                for inputs in ((ids, mask), (ids.gather(1, left), mask.gather(1, left))):
                    with self.subTest(family=cfg["family"], layout=layout, reversed=ordered is not records,
                                      left_padded=inputs[0] is not ids):
                        outputs = model(*inputs)
                        if ordered is not records:
                            outputs = tuple(t.flip(0) for t in outputs)
                        torch.testing.assert_close(outputs, expected, rtol=1e-4, atol=2e-6)

    def test_qwen3_and_qwen35_batched_decoder_padding(self):
        qwen3 = Qwen3Model(Qwen3Config(vocab_size=32, hidden_size=24, intermediate_size=40, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, eos_token_id=2))
        qwen3.save_pretrained(self.work)
        configs = [dict(self.config("qwen3"), model=str(self.work)), self.config("qwen3.5-4b")]
        for cfg in configs:
            for layout in ("windows", "contiguous", "head_tail"):
                self.check_decoder_padding(dict(cfg, layout=layout))

    @unittest.skipUnless(HAS_QWEN4, "需要 transformers >= 5.27")
    def test_qwen4_batched_decoder_padding_and_gradients(self):
        self.tiny_multimodal()
        cfg = dict(self.config("qwen4-35b"), model=str(self.work))
        self.check_decoder_padding(cfg)
        self.check_micro_batch_gradients(cfg)

    def test_loader_without_kernel_keyword(self):
        cfg = self.config("qwen3.5-4b")
        original = Qwen3_5ForCausalLM.from_pretrained

        def strict_loader(model, *, config, revision, local_files_only, output_loading_info):
            return original(model, config=config, revision=revision, local_files_only=local_files_only,
                            output_loading_info=output_loading_info, use_kernels=False)

        with patch.object(Qwen3_5ForCausalLM, "from_pretrained", staticmethod(strict_loader)):
            Detector(cfg, CPU, local_files_only=True)

    def test_nf4_loader_arguments(self):
        for family in FAMILIES:
            cfg = dict(self.config(family), quantized=True)
            with (self.subTest(family=family), patch("track1.network.qwen4_text_model") as qwen4,
                  patch.object(Qwen3_5ForCausalLM, "from_pretrained") as qwen35,
                  patch("track1.network.BitsAndBytesConfig") as bnb,
                  patch("torch.cuda.is_bf16_supported", return_value=True)):
                load = qwen4.return_value.from_pretrained if family == "qwen4-35b" else qwen35
                load.side_effect = InterruptedError
                with self.assertRaises(InterruptedError):
                    Detector(cfg, torch.device("cuda:1"), local_files_only=True)
                bnb.assert_called_once_with(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                            bnb_4bit_compute_dtype=torch.bfloat16)
                kwargs = load.call_args.kwargs
                self.assertIs(kwargs["quantization_config"], bnb.return_value)
                self.assertIs(kwargs["use_kernels"], False)
                self.assertEqual(kwargs["device_map"], {"": 1})

    def test_qwen4_checks_class_before_loading_config(self):
        module = "transformers.models.qwen4_moe.modeling_qwen4_moe"
        cfg = self.config("qwen4-35b")
        with patch.dict(sys.modules, {module: None}), patch("track1.network.AutoConfig.from_pretrained") as load:
            for call in (lambda: tokenizer(cfg), lambda: Detector(cfg, CPU)):
                with self.assertRaisesRegex(ImportError, r"transformers >= 5\.27.*Qwen4MoeTextModel"):
                    call()
            load.assert_not_called()

    def test_fp8_loader_uses_checkpoint_quantization_and_no_nf4(self):
        gpu = torch.device("cuda:1")
        text = SimpleNamespace(ple_layer_ids=[])
        quant = dict(quant_method="fp8", modules_to_convert=["ple.ple_embedding.ngram_embedding"],
                     modules_to_not_convert=["model.language_model.layers.0.self_attn.q_proj", "model.visual.merger"])
        root = SimpleNamespace(get_text_config=lambda: text, quantization_config=quant)
        with (patch("track1.network.AutoConfig.from_pretrained", return_value=root),
              patch("track1.network.qwen4_text_model") as cls, patch("torch.cuda.get_device_capability", return_value=(9, 0)),
              patch("track1.network.BitsAndBytesConfig", side_effect=AssertionError("使用了 NF4"))):
            load = cls.return_value.from_pretrained
            load.side_effect = InterruptedError
            with self.assertRaises(InterruptedError):
                Detector(self.config(FP8), gpu)
        kwargs = load.call_args.kwargs
        self.assertNotIn("quantization_config", kwargs)
        self.assertEqual(text.quantization_config, dict(quant, modules_to_not_convert=["layers.0.self_attn.q_proj"]))
        self.assertIs(kwargs["config"], text)
        self.assertFalse(text.use_cache or kwargs["use_kernels"])
        self.assertEqual((kwargs["device_map"], kwargs["dtype"]), ({"": gpu}, torch.bfloat16))
        with self.assertRaisesRegex(RuntimeError, "FP8"):
            qwen4_fp8_config(root, CPU)

    def test_qwen4_kernel_flag_and_expert_scope(self):
        cfg = self.config("qwen4-35b")
        backbone = Qwen3_5ForCausalLM.from_pretrained(cfg["model"], local_files_only=True, use_kernels=False).model
        for layer in backbone.layers:
            layer.mlp.shared_expert = torch.nn.ModuleDict({k: torch.nn.Linear(32, 32) for k in
                                                           ("gate_proj", "up_proj", "down_proj")})
            layer.mlp.experts = torch.nn.ModuleList([torch.nn.ModuleDict({"down_proj": torch.nn.Linear(32, 32)})])
        with patch("track1.network.qwen4_text_model") as model_class:
            load = model_class.return_value.from_pretrained
            load.return_value = backbone, {"missing_keys": []}
            model = Detector(cfg, CPU, local_files_only=True)
        self.assertIs(model.core, backbone)
        self.assertIs(load.call_args.kwargs["use_kernels"], False)
        self.assertFalse(load.call_args.kwargs["config"].use_cache)
        self.check_qwen4_targets(model)

    def check_qwen4_targets(self, model):
        targets = [f"layers.{i}.mlp.shared_expert.{p}_proj" for i in range(2) for p in ("gate", "up", "down")]
        targets += [f"layers.1.self_attn.{p}_proj" for p in ("q", "k", "v", "o")]
        targets += ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.out_proj"]
        self.assertEqual({k for k, p in model.core.named_parameters() if p.requires_grad},
                         {f"{t}.lora_{side}.default.weight" for t in targets for side in "AB"})
        for target in targets:
            self.assertEqual(model.core.get_submodule(target).r["default"], 16)

    def tiny_multimodal(self):
        from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

        config = Qwen4MoeConfig(
            text_config=dict(vocab_size=32, hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                             linear_num_key_heads=2, linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"],
                             hc_lowrank=8, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=128,
                             shared_expert_intermediate_size=16, indexer_head_dim=16, indexer_n_heads=2,
                             ple_layer_ids=[1], ple_embed_dim=16, heads_per_ngram=2, ngram_vocab_size_base=17,
                             split_ngram_parts=2, eos_token_id=2),
            vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=128,
                               patch_size=2, num_position_embeddings=16))
        full = Qwen4MoeForConditionalGeneration(config)
        full.save_pretrained(self.work)
        return full

    @unittest.skipUnless(HAS_QWEN4, "需要 transformers >= 5.27")
    def test_qwen4_real_multimodal_checkpoint_text_only(self):
        from transformers import modeling_utils
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel, Qwen4MoeVisionModel

        full = self.tiny_multimodal()
        cfg = dict(self.config("qwen4-35b"), model=str(self.work), ple_cpu_offload=True)
        fixture_tok = PreTrainedTokenizerFast.from_pretrained(self.fixture[0], local_files_only=True)
        fixture_tok.save_pretrained(self.work / "tokenizer-compat")
        tok = tokenizer(cfg, local_files_only=True)
        enc = tok("word1 word2", add_special_tokens=False, return_offsets_mapping=True)
        self.assertEqual(enc["offset_mapping"], [(0, 5), (6, 11)])
        self.assertNotIn(tok.eos_token_id, tok.encode(tok.eos_token, add_special_tokens=False))
        folder = self.work / "run"
        write(folder / "config.json", cfg)
        (folder / "best.pt").write_bytes(b"weights")
        metadata = member(self.work, folder, cfg["split"], single=True)
        self.assertEqual(metadata["local_base_sha256"]["tokenizer-compat/tokenizer.json"],
                         digest(self.work / "tokenizer-compat/tokenizer.json"))
        load = Qwen4MoeTextModel.from_pretrained
        convert = modeling_utils.convert_and_load_state_dict_in_model

        def text_only(state_dict, **kwargs):
            # object() 无法切片或转成张量，若加载器实际读取视觉权重，测试就会失败。
            vision = {key for key in state_dict if key.startswith("model.visual.")}
            self.assertTrue(vision)
            self.assertIn("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight", state_dict)
            return convert(state_dict=state_dict | dict.fromkeys(vision, object()), **kwargs)

        def check_weights(*args, **kwargs):
            backbone, info = load(*args, **kwargs)
            self.assertEqual(sorted(info["missing_keys"]), [])
            self.assertEqual(sorted(info["mismatched_keys"]), [])
            self.assertEqual(set(info["unexpected_keys"]), {k for k in full.state_dict()
                                                           if k.startswith("model.visual.") or k == "lm_head.weight"})
            torch.testing.assert_close(backbone.state_dict(), full.model.language_model.state_dict(), rtol=0, atol=0)
            return backbone, info

        with (patch.object(Qwen4MoeVisionModel, "__init__", side_effect=AssertionError("构造了视觉塔")),
              patch.object(modeling_utils, "convert_and_load_state_dict_in_model", side_effect=text_only),
              patch.object(Qwen4MoeTextModel, "from_pretrained", side_effect=check_weights)):
            model = Detector(cfg, CPU, local_files_only=True)
        self.assertIsInstance(model.core, Qwen4MoeTextModel)
        self.assertFalse(model.core.use_kernels)
        self.check_qwen4_targets(model)
        ids = torch.tensor([[1, 2, 3, 4]])
        logits, edit, _ = model(ids, torch.ones_like(ids))
        (logits.sum() + edit.sum()).backward()
        self.assertTrue(model.core.layers[0].mlp.shared_expert.up_proj.lora_B.default.weight.grad.count_nonzero())

    @unittest.skipUnless(HAS_QWEN4, "需要 transformers >= 5.27")
    def test_unexpected_text_weight_rejected_before_lora(self):
        self.tiny_multimodal()
        path = self.work / "model.safetensors"
        weights = load_file(path)
        weights["model.language_model.layers.0.unused.weight"] = torch.ones(1)
        save_file(weights, path)
        cfg = dict(self.config("qwen4-35b"), model=str(self.work))
        with self.assertRaisesRegex(RuntimeError, "unused.weight"), patch("track1.network.qwen_lora") as lora:
            Detector(cfg, CPU)
        lora.assert_not_called()

    def tiny_fp8(self):
        full = self.tiny_multimodal()
        base = full.model.language_model
        table = "layers.0.ple.ple_embedding.ngram_embedding"
        path = self.work / "model.safetensors"
        weights = load_file(path)
        # 与官方索引相同的专家分片、块缩放、PLE 分片和逐表缩放。
        for key, tensor in list(weights.items()):
            if ".experts." in key:
                weights[key] = tensor.to(torch.float8_e4m3fn)
                weights[key + "_scale_inv"] = torch.full((tensor.shape[0] // 128, tensor.shape[1] // 128), 2.)
            elif ".ngram_embedding.shard_" in key:
                weights[key] = tensor.to(torch.float8_e4m3fn)
        weights["model.language_model." + table + ".weight_scale"] = torch.tensor([3.])
        save_file(weights, path)
        skip = ["model.language_model." + n for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)]
        config = read(self.work / "config.json")
        config["quantization_config"] = dict(quant_method="fp8", weight_block_size=[128, 128], modules_to_not_convert=skip,
                                             modules_to_convert=["ple.ple_embedding.ngram_embedding"])
        write(self.work / "config.json", config)
        return base, table, dict(self.config(FP8), model=str(self.work))

    @unittest.skipUnless(HAS_QWEN4, "需要 transformers >= 5.27")
    def test_native_fp8_sharded_checkpoint_and_ple_lookup(self):
        from transformers.integrations.accelerate import get_device
        from transformers.integrations.finegrained_fp8 import FP8Embedding, FP8Experts
        from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

        base, table, cfg = self.tiny_fp8()
        gpu = torch.device("cuda:0")
        # CPU 机器上仅绕过硬件探测，仍由 5.27 的原生 FP8 量化器转换模块并实际装载 safetensors。
        with (patch("torch.cuda.get_device_capability", return_value=(9, 0)),
              patch("track1.network.qwen4_fp8_config", side_effect=lambda root, _: qwen4_fp8_config(root, gpu)),
              patch.object(FineGrainedFP8HfQuantizer, "validate_environment"),
              patch("track1.network.prepare_model_for_kbit_training", side_effect=AssertionError("调用了 NF4"))):
            model = Detector(cfg, CPU)
        self.check_qwen4_targets(model)
        lookup = model.core.get_submodule(table)
        self.assertIsInstance(lookup, FP8Embedding)
        self.assertEqual(lookup.weight.dtype, torch.float8_e4m3fn)
        torch.testing.assert_close(lookup.weight.float(), base.get_submodule(table).weight.to(lookup.weight.dtype).float())
        indices = torch.tensor([[2, 0, 2]])
        torch.testing.assert_close(lookup(indices).float(), lookup.weight.float()[indices] * 3)
        for i, layer in enumerate(model.core.layers):
            experts = layer.mlp.experts
            self.assertIsInstance(experts, FP8Experts)
            for key in ("gate_up_proj", "down_proj"):
                actual = getattr(experts, key)
                self.assertEqual(actual.dtype, torch.float8_e4m3fn)
                expected = getattr(base.layers[i].mlp.experts, key).to(actual.dtype)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0)
                self.assertTrue((getattr(experts, key + "_scale_inv") == 2).all())
        placement = qwen4_device_map(type(base), base.config, gpu)
        self.assertEqual(set(placement.values()), {gpu})
        for name in (*model.core.state_dict(), *dict(model.core.named_buffers())):
            self.assertEqual(torch.device(get_device(placement, name)), CPU if name.startswith(table + ".") else gpu, name)
        folder = self.work / "fp8-run"
        write(folder / "config.json", cfg)
        (folder / "best.pt").write_bytes(b"weights")
        settings = member(self.work, folder, cfg["split"], single=True)["inference"]
        self.assertEqual((settings["quantization"], settings["ple_cpu_offload"], settings["tokenizer_subfolder"]),
                         ("fp8", True, "tokenizer-compat"))

    @unittest.skipUnless(HAS_QWEN4 and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
                         "需要 transformers >= 5.27 和原生 FP8 CUDA GPU")
    def test_ple_rows_return_to_cuda_and_table_stays_on_cpu(self):
        base, table, cfg = self.tiny_fp8()
        gpu = torch.device("cuda:0")
        model = Detector(cfg, gpu)
        ple = model.core.layers[0].ple.ple_embedding
        ids = torch.tensor([[1, 2, 3, 4]])
        with torch.no_grad():
            ref_weight = base.get_submodule(table).weight
            ref_weight.copy_(ref_weight.to(torch.float8_e4m3fn).float() * 3)
            expected = base.layers[0].ple.ple_embedding(ids, None)
        ptr = ple.ngram_embedding.weight.data_ptr()
        with patch.object(ple.ngram_embedding, "forward", wraps=ple.ngram_embedding.forward) as lookup:
            result = ple(ids.to(gpu), None)
        self.assertEqual(lookup.call_args.args[0].device, CPU)
        self.assertEqual(result.device, gpu)
        torch.testing.assert_close(result.float().cpu(), expected)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, edit, _ = model(ids.to(gpu), torch.ones_like(ids, device=gpu))
        (logits.sum() + edit.sum()).backward()
        self.assertTrue(model.core.layers[0].mlp.shared_expert.up_proj.lora_B.default.weight.grad.count_nonzero())
        self.assertEqual((ple.ngram_embedding.weight.device, ple.ngram_embedding.weight.data_ptr()), (CPU, ptr))

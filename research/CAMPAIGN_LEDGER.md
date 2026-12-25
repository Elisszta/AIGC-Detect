# AIGCTrustDetect Track 1 campaign ledger

**2026-12-25, Asia/Shanghai.** Model selection is **CLOSED**, official **Phase 1 (`testp1.json`, 3,000 texts)** completed at **0.9790 Macro-F1** (`0.9764 → 0.9787 → 0.9790`), and official **Phase 2 (`testp2.json`, 1,000 texts, SHA-256 `755e97c9...`)** has been generated, verified (`5/5 cmp` bit-exact), packaged into the required 3-file archive (`prediction.json`, `technical_report.pdf`, `github_url.txt`), and **submitted to Codabench #18996 (Submission ID `1173776`, 2026-12-25 11:33 CST; pending `RESULT: 1` confirmation)**. Public repository `https://github.com/Elisszta/AIGC-Detect` is verified accessible without sign-in (`HTTP 200` on root, `technical_report.pdf`, and `README.md`). All temporary VMs, disks, and staging GCS objects are deleted (`0` project VMs, `0` project disks, `$0.00/day`). [Freeze lock](../work/freeze.json) · [Formal blind report](../work/blind.json) · [Technical report](../technical_report.pdf) · [Phase 2 diagnostic](../work/stage0_ops/aigc-stage0-20261225025217-48/diag_summary.json)

## Data and split

- Official release `task1-training-v1`, asset `train.json`, **183,953,491 bytes**, **19,200 triplets / 57,600 texts**. Local SHA-256 **`621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b`** matches the release record. All three text fields have zero empty entries. Labels are `0` HWT (human-written), `1` LGT (LLM-generated), and `2` HLT (human-written and LLM-refined). Each group supplies one text per class. [Official v1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) · [Local data](../work/raw/train.json) · [Release check](/tmp/codex-official-check.md)
- Split manifest SHA-256 **`7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934`**, seed **20261207**. Group IDs and manifest source clusters are disjoint across the three partitions. Language counts use a heuristic on the human original and apply to the whole triplet. [Split manifest](../work/split.json) · [Preparation log](../work/prepare.log)

| Partition | Groups | Texts | Manifest source clusters |
| --- | ---: | ---: | ---: |
| Train | 15,362 | 46,086 | 14,958 |
| Development | 1,919 | 5,757 | 1,887 |

| Proxy language | ar | de | en | es | fr | pt | ru | zh | unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train groups | 2,567 | 2,551 | 2,507 | 4 | 2,548 | 2,597 | 11 | 2,564 | 13 |
| Dev groups | 321 | 319 | 313 | 0 | 319 | 324 | 1 | 320 | 2 |

The manifest records 3 exact repeats and 435 approximate near matches. The subsequent train/dev audit found zero cross-partition normalized exact matches. A train/dev rerun of the approximate detector found 6 crossing components. An exact normalized Unicode character 5-gram Jaccard join at **≥0.85** found **232 cross-partition document pairs**. Expanding the quarantine through existing manifest clusters and 88 within-dev pairs removed **19 dev groups / 57 texts** (ar 2, de 1, en 3, fr 7, pt 6). The filtered diagnostic has **1,900 groups / 5,700 texts / 1,867 bootstrap clusters** and the original train fold. The audit used only train/dev text. The blind fold remains sealed. [Lexical and data audit](/tmp/codex-error-lexical.md) · [Exact join](/tmp/codex-lexical-v1/jaccard.tsv) · [Filtered scores](/tmp/codex-lexical-v1/clean_scores.json)

### Russian and Spanish coverage

| Language | Manifest and independent language review | Consequence |
| --- | --- | --- |
| Russian | The 11 train-proxy HWT texts resolved to 3 en, 3 pt, 2 de, 2 fr, and 1 tr. The sole dev triplet is Portuguese throughout, with a Cyrillic quotation in the original. The train/dev scan returned zero top-ranked ru calls and no Cyrillic-dominant dev text. The one Cyrillic-dominant train text is LGT with an Arabic lead and fluent Russian body, labeled bg by the independent identifier. | The 1.00000 ru-proxy score is three Portuguese texts. Russian development performance is unmeasured. |
| Spanish | The four es-proxy train triplets (12 texts) resolved to French. The independent scan flagged 78 train and 8 dev texts as es. Review of all eight dev calls found English, Portuguese, or French texts with Spanish quotations, citations, or catalog language and no clear Spanish-dominant sample. The manifest dev es bucket is empty. | Spanish development performance is unmeasured. |

The independent audit applied macOS NaturalLanguage to head, middle, and tail text samples and reviewed rare and mixed cases. There were 4,563 train and 550 dev mixed-script texts under the audit's script-count criterion. Record real ru/es support separately from any translated held-out stress panel. [Language review](/tmp/codex-lexical-v1/language_review.json) · [Cross-lingual experiment plan](/tmp/mac-blend-strategy.md)

## Code and hardware acceptance

| Commit, oldest first | Scope |
| --- | --- |
| `3fa497ca907580c35df883c1c458cd6358573100` | WSL2 GPU entry point and private-repository sync procedure |
| `1ea49fa561245701b74a92a19b7ead71d115999d` | Cross-run candidate selection, full slice reports, offline calibration, and long-document settings |
| `2214d98eaf5e8efb51940b0bbd680ee2f93ae9b4` | Full-document lexical and style candidates with artifact integrity checks |
| `3892e229b3e740c248414b475476dc23b547cca8` | BGE-M3, mDeBERTa, gradient checkpointing, and multiscale edit supervision |
| `6b4e1666510bd6485facfedb3339fdf517d8833a` | Campaign ledger and system-paper draft. This clean checkout also served as the Wave 2 probe and launch baseline. |
| `bfbad95` | Campaign ledger update with `xlm-B` calibration and Wave 2 CUDA micro-probes |
| `3a8d1e7` | Pure-GQA SDPA causal decoder family `qwen3-A/B` (`Qwen/Qwen3-4B-Base`, NF4+LoRA, 4-quartile pooling) and finite-tensor weight checks |
| `8488db5` | Opt-in OOF 3-class log-bias calibration (`--calibrate-bias`) in `track1/ensemble.py` and `track1/freeze.py` |
| `2810deb` | Reproducible `research/lexical_v2_probe.py` study script |
| `f58bc6a` | Production `lexical-context` (`track1/context_stack.py`: train-only 3-fold cluster OOF stack of LR C=64, calibrated LinearSVC, and 253-feature burstiness/positional-drift HGBDT with 62-dim context meta-learner) |
| `9e0a738393634328be00afc1628d3c028d456f8e` | Language-aware routing, audited fold evaluation, and keyed panel replay. |
| `e6bda73` | Evaluation-probability reuse, batched inference, and same-parent A1 slot substitution. |
| `0416a71` | Native LOLO routing harness (`research/lolo_routing.py`), H100 Q4 benchmark (`research/benchmark_h100_q4.py`), and cascade simulator (`research/cascade_sim.py`). |
| `a9112b0` | Native LOLO runner (`research/fit_native_lolo.py`), 48h queue & 10-gate final judge (`research/h100_48h_queue.py`), audited after two independent read-only Codex reviews (173 tests + CPU smoke PASS). |
| `41da9a6` | Pre-blind protocol revision registering `GA` (`0.25 A41 + 0.25 C41 + 0.25 Q35 + 0.25 B`, `ru/es` fallback `G0`) with bit-exact routing parity tests (independently audited PASS; 24/24 queue tests PASS). |
| `aa0345e` | Automated Phase 1/2 H100 Spot inference, submission validation, and programmatic poweroff harness (`research/phase_infer_h100.py`, `tests/test_phase_infer_h100.py`; 25/25 tests PASS after independent audit). |
| `1d4961b` / `bed3b7d` | Production GCP `a3-highgpu-1g` startup-script fixes: `--discard-local-ssds-at-termination-timestamp=true`, `uv --index-strategy unsafe-best-match`, zero-SIGPIPE regular-file `run.log` upload before poweroff, Local NVMe fallback, and post-tar `chown -R` for root `git` ownership (29/29 PhaseOps tests PASS). |
| `30d55f5` | Isolated Stage 0 per-member logit + suffix-crop diagnostic runner and offline combiner (`research/stage0_diag_h100.py`, `tests/test_stage0_diag_h100.py`; 14/14 Stage 0 tests, 214/214 runnable unit tests, and CPU smoke PASS after independent read-only audit). |
| `0920e61` | Added 4-page Phase 2 technical report (`technical_report.pdf`, SHA-256 `cc735d52...`) and English reproducibility guide in `README.md`; repository flipped to Public (`HTTP 200` verified). |

- **`check-gpu` PASS** on WSL2, **NVIDIA GeForce RTX 3080 Ti**, 12.0 GiB, CUDA 12.8. The real Qwen3.5-4B-Base NF4/LoRA check ran three optimization steps and resumed from a saved checkpoint. Resume peak **4.90 GiB**, total check runtime **16.4 s**, including base model load. The check used four windows of up to 96 tokens. The raw record is `gpu:~/AIGC-Detect/work/run_live.log`, lines 170–187. [GPU check scope and estimates](/tmp/mac-blend-strategy.md) · [Run instructions](../README.md)
- **Offline SHA-256 cached pretrained backbones on `gpu`** (`HF_HUB_OFFLINE=1`): `Qwen/Qwen3.5-4B-Base` (`1001bb4d`), `FacebookAI/xlm-roberta-base` (`e73636d4`), `FacebookAI/xlm-roberta-large` (`c23d21b0`), `BAAI/bge-m3` (`5617a9f6`), `microsoft/mdeberta-v3-base` (`a0484667`), and `Qwen/Qwen3-4B-Base` (`906bfd4b`).
- CPU regression evidence at `f58bc6a` comprises **57 unit tests** (56 passing + 1 CUDA-only skipped on Mac) and full CPU smoke runs with zero new wheels added to `pyproject.toml`/`uv.lock`. [Backbone acceptance](/tmp/codex-long-backbones.md) · [CPU smoke log](../work/locked-smoke.log) · [Mock output](../work/mock-submission.json) · [Reordered mock output](../work/mock-submission-shuffled.json)

### Qwen-A throughput and CUDA recovery

- `qwen-A-41-94769262b0e9` used **Qwen3.5-4B-Base NF4/LoRA** on the RTX 3080 Ti at `3fa497c`, batch 1, accumulation 8 and 96 tokens per window. Steps 1 and 5 both logged **0.14 docs/s**, at 52 and 53 effective tokens/s. The step-5 rate projects **91.44 hours per epoch** for 46,086 documents, excluding setup, checkpoint writes and dev evaluation. The run used the PyTorch implementation because `fla` and `causal_conv1d` were absent. A separate GPU compute process was active. Peak device-wide VRAM was **10,157 MiB (9.92 GiB)** of 12,288 MiB. The run exited before writing allocator peak statistics. The 18:33:19 +08:00 report `gpu:/tmp/gpu-xlmB-qwenA-report.md` indexes `work/run_live.log` and the sampled VRAM CSV.
- The original attempt exited with status 1 at **18:27:47 +08:00** before its first checkpoint after `torch.AcceleratorError: CUDA error: unknown error` during backward. The asynchronous error surfaced during LoRA gradient-checkpoint recomputation and CUDA RNG restoration, with the initiating operation undetermined. An offline retry reused the saved linear and XLM results and was stopped during Qwen setup at **18:32:02 +08:00**, status 143. A fresh PyTorch 2.8.0+cu128 process passed the **CUDA health check** at **18:32:21 +08:00**, detecting the GPU, adding tensors and synchronizing successfully. The separate compute process remained active. See `gpu:/tmp/gpu-xlmB-qwenA-report.md`.

### Wave 2 CUDA micro-probes and launch

On **`6b4e166`**, seven long-backbone tests passed in 8.505 s and the offline production trainer probed the first 80 shuffled seed-41 training documents. The settings were batch 1, accumulation 8, gradient checkpointing, multiscale edit targets, 6% warmup and cosine scheduling. BGE-M3 used contiguous layout, LoRA rank 16 and LR 1e-4. XLM-R large and mDeBERTa used head-tail layout and LR 1.5e-5 and 2e-5, respectively. The separate compute process was active on the RTX 3080 Ti during the probes. See `gpu:/tmp/gpu-wave2-launch.md`, recorded at 18:46:22 +08:00.

| Setup | 10-step result | Peak allocated GiB | Peak reserved GiB | Min. free GiB | Docs/s | Effective tokens/s | Hours/epoch | Hours/2 epochs | At token cap / 80 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge-m3-B-1024` | Passed | 1.377 | 1.445 | 7.61 | 2.982 | 2,131 | 4.29 | 8.59 | 18/80 |
| `bge-m3-B-1536` | Passed | 1.480 | 1.576 | 7.42 | 2.968 | 2,220 | 4.31 | 8.63 | 2/80 |
| `xlm-large-B-512` | Full fine-tuning CUDA OOM at first AdamW state allocation | 6.424 | 6.459 | 3.00 | — | — | — | — | 57/80 |
| `mdeberta-B-512` | Passed | 5.223 | 5.412 | 3.64 | 5.069 | 2,524 | 2.53 | 5.05 | 64/80 |

The BGE-M3 median was 685.5 effective tokens per document at either cap. Only **2/80** hit the 1,536-token cap, the probe's truncation indicator. Peak allocated and reserved memory are PyTorch high-water marks. Minimum free memory is device-wide, sampled every 250 ms. The OOM row covers the partial attempt. Epoch estimates extrapolate through the synchronized tenth update to 46,086 documents and exclude initialization, production checkpoint writes and dev evaluation. Probe artifacts are under `gpu:/tmp/gpu-probe-lztWt2T5`.

**`mdeberta-B-41-7a7abfc7299b` completed both epochs** (11,522 optimizer updates, surviving a host restart via atomic 100-step `resume.pt` with zero lost progress): Epoch 1 scored **0.95384** and Epoch 2 finalized at **0.96206** dev Macro-F1. Immediately afterward, `gpu/t2b` automatically launched **`bge-m3-B-41-398493d10bce`** (`contiguous 1,536` tokens, BF16 + LoRA r=16, `grad-checkpointing`, `multiscale`, `cosine`, 2 epochs), which scored **0.95638** in Epoch 1 and is running Epoch 2 at ~3.96 docs/s.

### Wave 2 verified milestones (`lexical-context`, `mdeberta-B`, and 4-member OOF ensemble)

All Wave 2 entries use the same **5,757-text / 1,887-cluster** development split (`7c777eb6...`), seed **41**, and strict train-only base fitting (blind split remains sealed). `lexical-context` uses internal 3-fold train-cluster OOF stacking (`LR C=64`, calibrated `LinearSVC`, and 253-dim burstiness/positional-drift `HGBDT`) with zero development fitting. The Wave 2 OOF ensemble combines `lexical-context` (weight 0.365 / 0.407), `mdeberta-B` (0.547 / 0.542), `xlm-A` (0.066 / 0.037), and `xlm-B` (0.022 / 0.015). [mDeBERTa metrics](/tmp/mdebertaB_metrics.json) · [lexical-context metrics](/tmp/lexical_context_metrics.json) · [Wave 2 bias](/tmp/ensemble_wave2.json) · [Wave 2 no-bias](/tmp/ensemble_wave2_nobias.json)

| System | Dev Macro-F1 | HWT F1 | LGT F1 | HLT F1 | HLT recall | Short / Long F1 | Light HLT recall | Format-norm F1 (flips) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical-context` (CPU stack) | **0.95543** | 0.94442 | 0.98730 | 0.93456 | 0.92652 | 0.94690 / **0.95546** | 0.84267 | 0.95197 (72) |
| `mdeberta-B` (2ep, 512 head-tail) | **0.96206** | 0.94889 | 0.99300 | 0.94430 | 0.94528 | **0.97107** / 0.94465 | **0.87931** | 0.96188 (**2**) |
| `bge-m3-B` (1536 contig, **Ep 1 only**) | 0.95638 | — | — | — | — | — | — | Ep 2 active |
| Wave 2 OOF (no bias) | **0.96554** | 0.95373 | 0.99300 | 0.94990 | 0.94841 | 0.97181 / 0.94981 | 0.89224 | 0.96554 (**4**) |
| Wave 2 OOF (`--calibrate-bias`) | **0.96735** | **0.95594** | **0.99426** | **0.95186** | 0.94789 | 0.97017 / **0.95474** | 0.87284 | **0.96616** (17) |

| Wave 2 per-language Macro-F1 | ar (963) | de (957) | en (939) | fr (957) | pt (972) | zh (960) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lexical-context` | 0.96362 | 0.94139 | 0.96792 | 0.96435 | 0.96703 | 0.92909 |
| `mdeberta-B` | 0.96352 | 0.94244 | 0.97758 | 0.96343 | 0.96392 | **0.96136** |
| Wave 2 OOF (no bias) | 0.96460 | 0.95078 | **0.97971** | 0.96968 | 0.96803 | 0.96032 |
| Wave 2 OOF (`--calibrate-bias`) | **0.97198** | **0.95193** | 0.97546 | **0.97393** | **0.97015** | 0.96047 |

- **Paired source-cluster bootstrap (Wave 2 vs references)**:
  - Wave 2 bias vs `mdeberta-B`: **+0.00529**, 95% CI **[+0.00235, +0.00825]**; vs `linear`: **+0.06949** **[+0.06185, +0.07690]**.
  - Wave 2 no-bias vs `mdeberta-B`: **+0.00348**, 95% CI **[+0.00156, +0.00574]**.
  - Wave 2 bias minus no-bias: **+0.00181**, 95% CI **[−0.00063, +0.00442]**.
- **Residual error analysis of Wave 2 bias (188 errors / 5,757 = 3.27%)**:
  - **88.3% (166/188)** are `HWT ↔ HLT` boundary errors (`72 HWT→HLT`, `94 HLT→HWT`; only 22 total errors involve `LGT`, which sits at **0.99426 F1**). Zero identical HWT/HLT pairs occur among errors.
  - **56.0% (93/166)** of `HWT ↔ HLT` errors exceed 2,200 characters (~>512 tokens, where `mdeberta-B` truncates the document middle), and **German (`de`, 46 errors, 0.95193 F1)** has a median error length of **3,241 characters** with **27/46 (59%)** in the long quartile (`≥3,108 chars`).
  - **59/100** HLT misses fall in the light-edit Q1 quartile (`≤0.02447`), including **38/100** ultra-light edits (`≤0.01`); **56/188 (30%)** of all errors are close calls (`prob margin < 0.20`). This directly motivates adding full-context **1,536-token `bge-m3-B`** and pure-SDPA causal **`Qwen3-4B-Base` (`qwen3-B`)** in Wave 3.

### Wave 3 verified milestones (`bge-m3-B` 1,536, 5-member OOF ensemble, and `Qwen3-4B-Base` launch)

**`bge-m3-B-41-398493d10bce`** completed both epochs (11,522 updates, Epoch 1 `0.95638` → Epoch 2 **`0.96975`**) at 2026-12-09 17:23:24 CST, directly closing the Wave 2 long-document gap (`long` Macro-F1 `0.94465 → 0.96579`, **+2.11 pp** over `mdeberta-B`) with **0/5,757 format-normalization flips**. [BGE-M3 metrics](/tmp/bgem3B_metrics.json) · [Remote Wave 3 report](/tmp/gpu_REMOTE_STATUS.md)

| System | Dev Macro-F1 | HWT F1 | LGT F1 | HLT F1 | HLT recall | Short / Long F1 | Light HLT recall | Format-norm F1 (flips) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge-m3-B` (2ep, 1536 contig, LoRA r=16) | **0.96975** | 0.95709 | **0.99636** | 0.95580 | **0.96352** | 0.97506 / **0.96579** | **0.90733** | 0.96975 (**0**) |
| Wave 3 OOF (`--calibrate-bias`, 5 members) | 0.97098 | 0.95913 | **0.99662** | 0.95720 | 0.95571 | 0.97219 / 0.96496 | 0.89009 | 0.97150 (3) |
| Wave 3 OOF (**no bias**, 5 members) | **0.97235** | **0.96115** | 0.99636 | **0.95952** | **0.96352** | **0.97702** / 0.96500 | 0.90086 | **0.97252** (**5**) |

| Wave 3 per-language Macro-F1 | ar (963) | de (957) | en (939) | fr (957) | pt (972) | zh (960) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge-m3-B` (single model) | **0.97507** | 0.95076 | 0.97547 | 0.97180 | 0.97942 | **0.96560** |
| Wave 3 OOF (bias) | 0.97403 | **0.95706** | 0.97761 | **0.97703** | 0.97738 | 0.96250 |
| Wave 3 OOF (**no bias**) | 0.97505 | 0.95602 | **0.98079** | 0.97702 | **0.98045** | 0.96454 |

- **Paired source-cluster bootstrap (Wave 3 no-bias vs references)**:
  - Wave 3 no-bias vs `bge-m3-B`: **+0.00259**, 95% CI **[+0.00033, +0.00487]** (strictly positive); vs `linear`: **+0.07448** **[+0.06701, +0.08204]**.
  - Wave 3 no-bias vs Wave 2 no-bias: **+0.00681**, 95% CI **[+0.00296, +0.01063]**.
  - Wave 3 bias minus no-bias: **−0.00137**, 95% CI **[−0.00364, +0.00072]** (unbiased calibration is both simpler and higher scoring).
- **`Qwen/Qwen3-4B-Base` (`qwen3-B`) CUDA micro-probe & detached launch (2026-12-09 18:51 CST)**:
  - `1,024` tokens: **1.292 docs/s**, **6.080 GiB** min free VRAM, ~9.91 h/epoch.
  - `1,536` tokens: **1.217 docs/s** (~8.7× faster than DeltaNet `Qwen3.5-4B` fallback), **5.707 GiB** min free VRAM, ~10.52 h/epoch.
  - Launched **`qwen3-B-41-e404cc9697f6`** (`contiguous 1,536`, NF4+LoRA r=16, `grad-checkpointing`, `multiscale`, `cosine`, 1 epoch, seed 41) detached (`gpu/t2t`, `work/run_qwen3.log`), verified past update 300.

### Wave 4 single-model milestone

`qwen3-B-41-e404cc9697f6` completed one epoch with `Qwen/Qwen3-4B-Base`, a contiguous 1,536-token input, and multiscale edit supervision. It reached **0.98036** Dev Macro-F1 and **0.97984** after format normalization (5 flips), exceeding Wave 3's five-member no-bias ensemble by **+0.80 percentage points (pp)**. [Qwen3-4B metrics](/tmp/qwen3B_metrics.json)

## Wave 5 and December 12 milestones

### Single models

Both runs used seed 41, one A0 epoch (46,086 official, unaugmented training texts), a 1,536-token contiguous input and multiscale edit supervision. Scores are Macro-F1 except where specified. B denotes `bge-m3-B-41-398493d10bce`.

| Run | Dev | Dev errors | Format-normalized Dev (flips) | Translated design ru/es pooled | es | ru |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 `qwen4-35b-fp8-B-41-ea955c2f495d` | **0.98454** | 89 | 0.98315 (8) | 0.81785 | 0.81565 | 0.81412 |
| Q35 `qwen3.5-4b-B-41-fd522b5da8dd` | **0.98123** | 108 | 0.98140 (7) | 0.85473 | 0.85177 | **0.85621** |

- **Q4** used Qwen4-35B-A3B-FP8 with per-layer embeddings offloaded to CPU on a GCP H100 Spot instance. The Hub artifact lists approximately 56.8B stored parameters for the full checkpoint. Runtime was **23,229.86 s (6.45 h)** and peak allocated GPU memory was **48,868,599,296 bytes (45.51 GiB)**. Q4 reached **0.99948 LGT F1** and Dev Macro-F1 **0.97178 German**, **0.99062 Chinese**, **0.99269 French** (0.9927 to four decimals), and **0.97896 long**. [Run config][q4-config] · [Runtime][q4-runtime] · [Dev metrics][q4-metrics] · [Design evaluation][q4-design] · [Hub checkpoint metadata](/tmp/qwen4fp8.ddddkz/hub.json) · [GCP Spot launch record][spot-launch]
- **Q35** used the Qwen3.5-4B hybrid Gated DeltaNet/attention text backbone. The model family reports support for **201 languages and dialects**. The one-epoch run resumed and completed on the dorm RTX 3080 Ti. Its **0.85621** Russian design score leads the six single models in the keyed replay. [Run config][q35-config] · [Runtime][q35-runtime] · [Dev metrics][q35-metrics] · [Design evaluation][q35-design] · [Hardware launch log][q35-launch] · [Epoch completion log][q35-completion] · [Official Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-4B-Base)
- **Q4 residuals.** Of 89 errors, **14** are HWT→HLT, **73** are HLT→HWT and two involve LGT. Of the 73 missed HLTs, **56/464** are in the `light_hlt` slice, including **46/118** in the ultra-light subset (edit distance ≤0.01). All 73 have a visible edit in the 1,535 text-token input. The first changed token has median index **11** and maximum index **822** in the tokenizer audit. [Dev metrics][q4-metrics] · [Dev predictions](../work/runs/qwen4-35b-fp8-B-41-ea955c2f495d/dev_predictions.json) · [Dev edit metadata](/tmp/mac-xlmb-dev-meta.json) · [Token visibility audit][astra-residual]

### Keyed replay and calibration transfer

The archive covers **17 systems**, full Dev, format-normalized Dev, a **5,700-text** near-duplicate-filtered diagnostic, and a translated design panel of **720 rows from 120 training parent source clusters**. Design probabilities align by `(engine, target language, source ID)` and Dev probabilities by document ID. The archive checks historical row order against manifests and saved confusion matrices. Training-parent overlap and the common translator make design scores directional. [Replay archive and input fingerprints](../work/wave5_replay_summary.json)

| Fixed probability blend (unit temperatures, zero class offsets) | Evaluation | Macro-F1 |
| --- | --- | ---: |
| Q35+B, 50:50 | Translated ru/es pooled | **0.88394** |
| Q35+B, 50:50 | Spanish / Russian | **0.87780 / 0.88899491** (Russian ≈0.88900) |
| Q4+Q35+B, 50:25:25 | Full Dev / format-normalized Dev | **0.98628 / 0.98541** (5 flips) |
| Q4+Q35+B, 50:25:25 | Near-duplicate-filtered Dev | 0.98614 |

The global three-model blend gains **+0.174 pp** over Q4 on full Dev (paired 95% CI **[+0.017, +0.333] pp**). Switching to Q35+B on ru/es gains **+0.304 pp** at **10%** and **+0.758 pp** at **25%** ru/es exposure, with paired 95% CIs **[+0.097, +0.512] pp** and **[+0.242, +1.275] pp**. The replay mixes unit-mass confusion matrices before computing Macro-F1, splits the ru/es share equally, and uses 20,000 paired source-cluster bootstrap draws. [Replay results and exposure method](../work/wave5_replay_summary.json)

The separate Wave 5 Dev-only OOF sweep scores **0.98662** for Q4+Q35+Qwen3-4B+B with fitted temperatures, weights and class offsets (77 errors, **+0.209 pp** over Q4, paired 95% CI **[+0.035, +0.398] pp**). The fixed three-model replay supplies the normalized and design-panel scores above. [OOF sweep log][wave5-oof]

**Astra calibration audit.** Transferring Q4's Dev-fitted temperature and class bias reduces Russian design Macro-F1 **0.81412 → 0.79378 (−2.03 pp)**. Joint Dev fitting of Q4+B weights, temperatures and class bias reduces pooled ru/es **0.86329 → 0.81932 (−4.40 pp)** versus fixed equal weights. Keep the ru/es route at unit temperatures and zero class offsets. [Calibration transfer audit][astra-calibration]

### Augmentation, native verification, and engineering

- **A1 light-HLT.** Merged QC passes **240/240**. The pinned Q4 tokenizer audit found **240/240** edits visible within the first **1,535 text tokens** after repairing `train-08743/0`. The pre/post files differ on that record alone. The matched A0/A1 performance comparison is pending. [QC artifact](../work/aug/generated/a1_light_hlt_qc.json) · [Repaired set](../work/aug/generated/a1_light_hlt_gpt62sol.json) · [Pre-repair backup](../work/aug/generated/a1_light_hlt_gpt62sol.json.bak) · [Visibility and repair audit][a1-repair]
- **Translation.** The campaign decision excludes the rejected NLLB-200 pilot from training. The December 12 audit records the reported **~40% QC failure** with wrong-script and empty outputs. An itemized primary QC tally is pending. Translationese can affect both class cues and route rankings in the translated panel. Prioritize native Portuguese (`pt`) and Arabic (`ar`) leave-one-language-out checks with the held-out language excluded from model fitting and calibration and with zero translated inputs. [NLLB pilot audit][nllb-review] · [Native-control plan](ASTRA_WINNING_PLAN.md)
- **Engineering.** Commit `9e0a738` delivered routing, audited folds and keyed replay. The pending update at that milestone landed in `e6bda73` on Dec 12 at 11:53 CST. It records **17,271 → 7,430** Dev document evaluations per one-epoch run (**−57%** before batching), including rescoring only the 1,673 documents changed by normalization. It adds `--eval-batch` and same-parent A1 replacement via `--aug-mode substitute`. The audit covers saved prediction parity on tiny models and update-boundary resume. Production GPU wall-clock speedup is pending. [Engineering verification log][speed-audit]
- **Backbone policy.** Per the Dec 12 user instruction, maximize the existing backbones only. Do not introduce new base LLM families.

## December 14–17 final selection, native LOLO, freeze, and formal blind evaluation

### Cosine-warmup Q4 (`C41`) and strict OOF weight audit (`GA`)

- **`C41` (`qwen4-35b-fp8-B-41-74d802d599d5`)** trained one A0 epoch on H100 Spot (`5,761` updates, `22,895.32 s = 6.36 h`, peak allocated `45.51 GiB`, weights SHA-256 `fe45992af7d2bc9172a8cc5df4b8471f2da916f8059e0589aea6045bda2dfaf5`) with **6% warmup + cosine LR schedule** (matching `A41` on seed 41, 1,536 contiguous tokens, LoRA rank 16, multiscale edit head).
- `C41` improved single-model Full Dev from **0.98454 → 0.98576** (`+0.122 pp`, 89 → 82 errors, `HLT→HWT` 73 → 58, `light_hlt` misses 56 → 47, `LGT F1 = 0.99948`) and Format-Normalized Dev from **0.98315 → 0.98541** (`+0.226 pp`, 8 → 4 flips, matching the prior 3-model ensemble `G0`).
- **Real-GPU FP8 parity finding**: H100 preflight (`work/48h/preflight_eval_batch.json`) showed `eval_batch=4/8` caused `0.122–0.226` max probability drift and label flips under FP8 Qwen4, whereas resident `eval_batch=1` ran at `5.92 docs/s` with `0.0` drift. All subsequent evaluations, freeze lock, and official inference enforce **`--eval-batch 1`**.
- **Dual-seed ROI & strict 5-fold / 10-fold grouped-cluster OOF weight audit** (`gpt-6.3-astra xhigh`, 1,883 full / 1,867 clean audited clusters, 20,000 paired bootstrap draws):
  - Equal-weight cross-schedule four-model blend **`GA = 0.25 A41 + 0.25 C41 + 0.25 Q35 + 0.25 B`** (zero bias, unit temperatures, `$0` extra training) reached **0.98732 Full Dev** (73 errors, **+0.104 pp** / 6 net errors fixed over `G0`), **0.98719 Clean Dev** (`96.94%` positive bootstrap draws vs `G0`), **0.98662 Format-Norm** (4 flips, `98.28%` positive draws, 95% CI `[+0.00005, +0.24418] pp`), **0.98049 Long** (`Δ = 0.00000 pp`), passing **10/10 official promotion gates**.
  - Every learned weighting method (5-fold/10-fold OOF cross-entropy, L2-regularized CE, Brier, exhaustive 0.05-step Macro-F1 grid, nested selection, and per-model temperature scaling) underperformed fixed equal `GA` out-of-fold (75–84 OOF errors vs `GA`'s 73; exhaustive 5-model grid exhibited `+0.122 pp` selection optimism, collapsing from 71 in-sample to 78 OOF errors). Second-seed `C73` was skipped (64% of single-Q4 ensemble errors mathematically uncorrectable at 25% weight; `$8` + 6.3h H100 saved).

### Native zero-shot Portuguese LOLO (`REJECT_ABORT_AR`)

All three models trained strictly from scratch on **12,737** non-Portuguese source groups (**38,211** docs, excluding all Portuguese clusters and 28 suspicious `ru/es/unknown` clusters; `0` overlap with holdout/dev/blind; final-update `resume.pt` weights; zero translated inputs).

| System (native zero-shot `pt`, never seen in training) | Excluded train (`n=7,791`, 2,581 clusters) | Native Dev (`n=972`, 324 clusters) | A1 unseen-polisher (`n=32`) HLT recall |
| --- | ---: | ---: | ---: |
| `Q4` (`Qwen4-35B-A3B-FP8`, 4,777 updates) | **0.97984** (157 errs, 117 HWT→HLT / 39 HLT→HWT) | 0.97738 (22 errs) | 2/32 (6.25%) |
| `Q35` (`Qwen3.5-4B-Base`, 4,777 updates) | 0.96813 (248 errs, 207 / 39) | **0.98047** (19 errs) | 9/32 (28.12%) |
| `B` (`BGE-M3`, 9,554 updates) | 0.93300 (519 errs, 449 / 48) | 0.94224 (56 errs) | 10/32 (31.25%) |
| Candidate bypass route `R = 0.50 Q35 + 0.50 B` | 0.95403 (357 errs) | 0.96910 (30 errs) | — |
| Reference blend `G = 0.50 Q4 + 0.25 Q35 + 0.25 B` | **0.97663** (182 errs) | **0.97944** (20 errs) | — |
| **Gate `Δ = R − G` (20,000 paired cluster draws)** | **−2.2601 pp** (`95% CI [−2.6247, −1.8953]`, `P(R>G)=0.00000`) | **−1.0341 pp** (`95% CI [−1.9683, −0.1042]`, `P(R>G)=0.01295`) | — |

- **Verdict: `REJECT_ABORT_AR`.** Native unseen-language evaluation proved the earlier translated `ru/es` proxy ranking was inverted by MT translationese (`BGE-M3` dropped `−4.68 pp` vs `Q4` on 7,791 native unseen texts due to 449 `HWT→HLT` false positives). All three Arabic LOLO runs were immediately aborted (`$0` spent), and `ru/es` routing stays on **`G0` (`0.50 A41 + 0.25 Q35 + 0.25 B`)** while global/known/missing-tag documents use **`GA`**. [Q4 pt manifest](../work/48h/lolo/pt/Q4/manifest.json) · [Q35 pt manifest](../work/48h/lolo/pt/Q35/manifest.json) · [BGE pt manifest](../work/48h/lolo/pt/B/manifest.json)

### Freeze lock, single formal blind evaluation, and offline mock replay (`2026-12-17`)

- **Frozen package (`work/freeze.json`)**: Commit `41da9a6a4991ba2c92fd7befd707b8db923e520d`, `ensemble_sha256 = f9f8a6078f3b4b517c1c05d7f14469e7dd9df8df20aeb83e2d65d249a21ff7aa`, `inference_sha256 = 01ada8abb08551c5484fa2306d73af524cd1ba2d60d93d09a55f4aefe39671ad`, `eval_batch = 1`, zero bias, unit temperatures, `refit = false`. All four member `best.pt` weights verified against recorded SHA-256 hashes and backed up to local Mac + Always-Free GCS (`gs://aigc-track1-f18945d2`, `189.91 MiB`).
- **Single formal independent blind evaluation (`work/blind.json`, 5,757 never-seen blind docs)**:
  - **Full Blind Macro-F1**: **0.98801** (95% cluster CI **[0.98506, 0.99079]**, 69 errors: `23 HWT→HLT`, `46 HLT→HWT`, `0 HLT→LGT`; **`+0.070 pp` higher than Dev**).
  - **Class F1**: `HWT = 0.98213`, **`LGT = 1.00000` (`1,919 / 1,919` zero errors)**, `HLT = 0.98191` (`97.60%` recall).
  - **Format-Normalized Blind (full re-inference)**: **0.98784** (only **3 flips** in 5,757 docs, `0.052%` flip rate).
  - **Paired Gain vs Best Single (`C41`) on Blind**: **+0.1914 pp** (95% cluster CI **[−0.0173, +0.4006] pp**).
  - **Per-language Blind Macro-F1**: `pt 0.99177` (8 errs), `fr 0.99164` (8), `ar 0.98858` (11), `zh 0.98854` (11), `en 0.98722` (12), `de 0.98015` (19), `ru` (3) & `unknown` (6) `1.00000`.
  - **Blind Slices**: Short `0.98948`, Long (`≥3,108` chars) `0.98413`, Light HLT (`n=456`) recall **`92.76%`**, Heavy HLT (`n=462`) recall **`98.05%`**.
- **Offline mock contract replay (`work/48h/mock_replay_report.json`)**: **`PASS`** — verified forward/reversed order exact match, singleton `ru` exact match, missing-tag and unknown-tag fallback, and valid integer labels `0–2`. [Freeze lock](../work/freeze.json) · [Formal blind report](../work/blind.json) · [Mock replay](../work/48h/mock_replay_report.json)

## December 20 official Phase 1 evaluation and Stage 0 zero-retrain diagnostics

- **Official Phase 1 test asset (`task1-phase1-v1`, released 2026-12-20 04:44 CST)**: `work/official/phase1/testp1.json`, **15,735,928 bytes**, **3,000 texts**, exact schema `('id', 'text')` with **no `lang` field**, SHA-256 **`be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79`**.
- **Unlabeled structural audit (`testp1.json`)**:
  - **Language composition (unseen `ru/es` carry 40% = 2× weight)**: deterministic three-thirds script/stopword check (`detect_lang_thirds`) identified **600 `ru`** (`20.0%`) and **595 unanimous `es`** (`~20.0%`), alongside `~300` each (`10%`) of the 6 seen languages (`ar 299, de 300, en 295, fr 298, pt 300, zh 300`, `13` mixed fallback). Because `testp1.json` omitted `lang`, the frozen `G0` route fired on `0/3,000` rows.
  - **10× length truncation shift**: exact frozen-tokenizer counts showed **591/3,000 (`19.7%`)** docs exceed Qwen4/Qwen3.5's 1,535-token contiguous cap (`p50=796`, `p95=2,588`, `max=5,556`, `88` docs > 3,071 tokens) and **650/3,000 (`21.7%`)** exceed BGE-M3's cap — compared with only `112/5,757` (`1.95%`) on Dev.
  - **Member collapse & disagreement (`work/stage0_ops/aigc-stage0-20261220102605-2368/diag_summary.json`)**: on `routed_ru` (`n=600`), **`BGE-M3` collapsed to `118 HWT / 192 LGT / 290 HLT`** (`16.83%–17.00%` disagreement vs `A41/C41/Q35`, nearly 3× its `6.48%` rate on seen languages), whereas `A41` (`199/194/207`), `C41` (`190/195/215`), and `Q35` (`198/192/210`) remained balanced. On truncated docs (`n=661`), `A41/C41` disagreement rose 2.45× (`1.67% → 4.08%`).
- **Stage 0 zero-retrain verification**: single H100 Spot pass (`aigc-stage0-20261220102605-2368`, `49.8 min`, auto-powered-off and deleted) saved all four members' FP32 logits/probabilities plus same-session 1,536-token suffix crops for truncated docs (`eval_batch=1`, `HF_HUB_OFFLINE=1`). Local Mac `combine-scores` matched H100 outputs byte-for-byte (`5/5 cmp PASS`) and reproduced baseline `prediction.json` with **`3,000/3,000` (`0` mismatches)** exact parity.

| Submission (Codabench #18996 Phase 1) | ID | Time (CST) | Status | Macro-F1 | Δ vs Baseline | Output `prediction.json` SHA-256 | Predicted `HWT / LGT / HLT` (flips vs V1) |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `submission_phase1.zip` (Frozen `GA` baseline) | `1134265` | 2026-12-20 17:17 | Finished | **0.9764** | Ref (#2, `+1.03 pp` > #3) | `614fdc9942d771687525f38aa2959cb32b044de4ae5949416cb7209695bb97aa` | `997 / 992 / 1011` (`0`) |
| `candidate_U.zip` (`⅓ A41 + ⅓ C41 + ⅓ Q35` on unanimous `ru/es`) | `1134985` | 2026-12-20 20:07 | Finished | **0.9787** | **+0.23 pp** | `86268fe3d3e08db9fa9796668aad4322aeffd8e1a84857f1f03db734586bd4d0` | `995 / 991 / 1014` (`17`: `ru 11, es 6`) |
| `candidate_U_headtail.zip` (attempt 1) | `1135011` | 2026-12-20 20:16 | Failed (platform retry) | — | — | `d87f4c36eae3318b01ca24cf02e8c2835e5f3df78ce846908147b7ee05737604` | Identical ZIP re-uploaded 7 min later |
| `candidate_U_headtail.zip` (`U` + 50/50 prefix/suffix on truncated docs) | `1135055` | 2026-12-20 20:23 | Finished (active) | **0.9790** | **+0.26 pp** | `d87f4c36eae3318b01ca24cf02e8c2835e5f3df78ce846908147b7ee05737604` | **`1003 / 992 / 1005`** (`18`: `ru 10, es 4, other 4`) |

- **Phase 2 lock decision**: Stop Phase 1 submissions here (no weight tuning or leaderboard hill-climbing). Promote zero-parameter **`candidate_U_headtail`** (generated via `research/stage0_diag_h100.py` using the exact locked `41da9a6` weights and `eval_batch=1`) as the Phase 2 primary submission rule, while keeping original frozen `GA` (`work/freeze.json`) untouched as verified fallback. [Phase 1 baseline receipt](../work/official/phase1/prediction.json.receipt.json) · [Stage 0 summary](../work/stage0_ops/aigc-stage0-20261220102605-2368/diag_summary.json) · [Stage 0 scores archive](../work/stage0_ops/aigc-stage0-20261220102605-2368/scores.tar.gz)

## December 25 official Phase 2 final inference and submission

- **Official Phase 2 test asset (`task1-phase2-v1`, released 2026-12-24)**: `work/official/phase2/testp2.json`, **5,972,423 bytes**, **1,000 texts**, exact schema `('id', 'text')` with no `lang` column, SHA-256 **`755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139`**.
- **Unlabeled Phase 2 structural shift (`work/stage0_ops/aigc-stage0-20261225025217-48/diag_summary.json`)**:
  - **40% unseen `ru/es`**: `200` unanimous `ru` + `199` unanimous `es` (vs `~100` each of the 6 seen languages; `2` mixed fallback). On `ru`, `BGE-M3` disagreement vs Qwen4 surged to **`36.0%–37.0%`** (`HWT 59 / LGT 48 / HLT 93`), confirming severe OOD encoder collapse.
  - **25.2%–27.5% truncation**: `252/1,000` (`25.2%`) docs exceeded Qwen4/Qwen3.5's 1,535-token cap (`p95 = 3,116`, `max = 6,182`, `53` docs > 3,071) and `275/1,000` (`27.5%`) exceeded BGE-M3's cap (`max = 7,631`).
- **Execution & verification**: Single H100 Spot run (`aigc-stage0-20261225025217-48`, `us-central1-a`, **29.6 min**, `10:53 → 11:23 CST`, auto-powered-off and deleted along with all staging GCS files; `0` project VMs / `0` project disks). Local `combine-scores` matched H100 outputs byte-for-byte (`5/5 cmp PASS`); `validate-submission --phase phase2` passed (`1,000` rows, `0` warnings).
- **Submitted Phase 2 archive (`work/official/phase2/submission_phase2.zip`, Codabench #18996 ID `1173776`, 2026-12-25 11:33 CST)**:
  - Archive SHA-256: **`cc60fa955bf50748bff730c405988e4177a2efba04188cfc0d1951fc18a8912b`** (exact 3 root files, no subdirectories):
    1. `prediction.json` (`candidate_U_headtail`, `32,000` bytes, SHA-256 `acffc16f88870225e019e46dbaa908cbcd820637ec7d4b3b2dffce87247444fd`; predicted `HWT 574 / LGT 318 / HLT 108`; `36` flips vs `replay_v1`: `ru 19, es 7, other 10`, including `7` `HWT→LGT` tail rescues and `19` `HLT→HWT` corrections).
    2. `technical_report.pdf` (`645,780` bytes, 4-page `%PDF-1.4`, SHA-256 `cc735d52bfc14401cc57ee4c6a07e37b5fc3410e28d5deb8f669a0694a7e6870`, byte-identical to repository root `technical_report.pdf`).
    3. `github_url.txt` (`40` bytes, single-line `https://github.com/Elisszta/AIGC-Detect`, SHA-256 `048e7ff8809c2116d5a9cef99182076b0c8d51983128822d1c20a2fd59cb49ab`; public `HTTP 200` verified without sign-in).
  - Status: **Submitted (`1173776`), awaiting Codabench `Finished` / `RESULT: 1` confirmation** (platform deadline `2026-12-26 16:00 CST`, leaderboard scheduled `2026-12-30`).

[q4-config]: ../work/runs/qwen4-35b-fp8-B-41-ea955c2f495d/config.json
[q4-runtime]: ../work/runs/qwen4-35b-fp8-B-41-ea955c2f495d/runtime.json
[q4-metrics]: ../work/runs/qwen4-35b-fp8-B-41-ea955c2f495d/metrics.json
[q4-design]: ../work/runs/qwen4-35b-fp8-B-41-ea955c2f495d/design_ru_es_eval.json
[q35-config]: ../work/runs/qwen3.5-4b-B-41-fd522b5da8dd/config.json
[q35-runtime]: ../work/runs/qwen3.5-4b-B-41-fd522b5da8dd/runtime.json
[q35-metrics]: ../work/runs/qwen3.5-4b-B-41-fd522b5da8dd/metrics.json
[q35-design]: ../work/runs/qwen3.5-4b-B-41-fd522b5da8dd/design_ru_es_eval.json
[q35-launch]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1629.log:1
[q35-completion]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1665.log:14
[wave5-oof]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1682.log:118
[astra-residual]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1834.log:192
[astra-calibration]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1834.log:206
[a1-repair]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1875.log:190
[nllb-review]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1765.log:184
[speed-audit]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1874.log:241
[spot-launch]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1445.log:11
[spot-stop]: /Users/gruppakrovi/.gemini/antigravity-cli/brain/97759de5-94f8-4943-a368-fa9a91a90fc6/.system_generated/tasks/task-1722.log:22

## Verified development experiments

The initial full-dev comparison uses **5,757 texts / 1,887 source clusters**, seed **41**, and the same split fingerprint for every entry. Macro-F1 averages HWT, LGT, and HLT F1. Paired 95% intervals compare each run with **lexical-style** using **1,000 paired source-cluster bootstrap draws**, seed 41. Base classifiers were fitted on train. In the Mac blend study, five dev folds are grouped by source cluster. Temperatures and nonnegative weights minimize multiclass log loss on four folds, and the fifth fold supplies the predictions. The intervals condition on the saved predictions and one training seed. The comparison was used for development selection. [Run comparison](../work/comparison.json) · [Blend study](/tmp/mac-blend-strategy.md) · [Exact stored blend metrics and intervals](/tmp/mac-blend-study-results.json)

| Candidate | Macro-F1 | HWT F1 | LGT F1 | HLT F1 | Δ vs lexical-style | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| linear | 0.89786 | 0.88253 | 0.95994 | 0.85112 | −0.05014 | [−0.05754, −0.04223] |
| xlm-A | 0.92357 | 0.90081 | 0.97705 | 0.89284 | −0.02444 | [−0.03225, −0.01645] |
| lexical | 0.94350 | 0.93402 | 0.97625 | 0.92021 | −0.00451 | [−0.00925, +0.00003] |
| lexical-style | 0.94801 | 0.93950 | 0.98014 | 0.92438 | +0.00000 | [+0.00000, +0.00000] |
| lexical-style + xlm-A, OOF | 0.95256 | 0.94288 | 0.98348 | 0.93132 | +0.00455 | [+0.00191, +0.00749] |
| lexical-style + xlm-A, equal | 0.94430 | 0.92853 | 0.98333 | 0.92103 | −0.00371 | [−0.01029, +0.00322] |
| lexical-style + xlm-A + linear, equal | 0.95005 | 0.93711 | 0.98358 | 0.92947 | +0.00205 | [−0.00377, +0.00811] |
| lexical-style + xlm-A + linear, OOF | 0.95290 | 0.94343 | 0.98323 | 0.93206 | +0.00489 | [+0.00193, +0.00816] |
| lexical-style + linear, equal | 0.94094 | 0.93042 | 0.97864 | 0.91377 | −0.00707 | [−0.01147, −0.00199] |
| lexical-style + linear, OOF | 0.94801 | 0.93947 | 0.98014 | 0.92442 | +0.00000294 | [−0.00052, +0.00053] |

| Main candidate | Overall HLT recall | HWT → HLT | HLT → HWT | HLT → LGT |
| --- | ---: | ---: | ---: | ---: |
| linear | 0.81032 | 159 | 264 | 100 |
| xlm-A | 0.90307 | 227 | 120 | 66 |
| lexical | 0.90151 | 87 | 145 | 44 |
| lexical-style | 0.90776 | 91 | 130 | 47 |
| lexical-style + xlm-A, OOF | 0.91506 | 84 | 124 | 39 |

Adding linear to the two-member calibrated blend yields **+0.00034**, with paired 95% CI **[−0.00088, +0.00173]** against the two-member blend. The two-member blend corrects 40 lexical-style errors and adds 14, improving zh from **0.90807 to 0.92376**. The equal-weight blend with linear gave the highest zh point estimate in this comparison, **0.93193**. Under the current CLI protocol, refit the selected calibrator on full dev and record its fingerprint before opening blind. [Blend study and fold fits](/tmp/mac-blend-strategy.md) · [Freeze procedure](../README.md#离线融合与冻结)

### xlm-B calibration and three-member OOF blends

**L** is lexical-style, **A** is xlm-A and **B** is xlm-B. This comparison aligned 5,757 dev IDs and merged the audited within-dev near-copy components into 1,883 groups before a new seed-41 five-fold `GroupKFold`. The archived L+A score replays its saved fold fits. The clean diagnostic drops 19 audited triplets and refits on folds of the remaining 5,700 texts in 1,867 groups. The base predictions use the original training fold. All new calibrators were fitted out of fold by minimizing multiclass negative log loss (NLL). The bias variants add class-specific log offsets with the HLT offset fixed at zero. B had weight 0.12–0.16 in the biased three-member blend. Intervals below use **20,000 paired source-cluster bootstrap draws** with seed 41 and condition on the seed-41 predictions. The blind set stayed sealed. [Calibration report](/tmp/mac-xlmb-blend.md) · [Exact results and fold fits](/tmp/mac-xlmb-blend-results.json) · [OOF arrays](/tmp/mac-xlmb-blend-oof.npz)

| System | Full dev Macro-F1 | HWT F1 | LGT F1 | HLT F1 | HLT recall | Full NLL | Clean Macro-F1 | Clean NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 0.94801 | 0.93950 | 0.98014 | 0.92438 | 0.90776 | 0.20917 | 0.94749 | 0.21073 |
| A, raw | 0.92357 | 0.90081 | 0.97705 | 0.89284 | 0.90307 | 0.23366 | 0.92280 | 0.23592 |
| B, raw | **0.90750** | 0.85673 | **0.98909** | 0.87669 | **0.96144** | 0.28056 | 0.90656 | 0.28324 |
| A + bias, OOF | 0.93456 | 0.91265 | 0.98600 | 0.90505 | 0.90151 | 0.18464 | 0.93426 | 0.18653 |
| B + bias, OOF | **0.93760** | 0.91461 | 0.99038 | 0.90782 | 0.91089 | 0.17781 | 0.93717 | 0.17924 |
| L+A, archived OOF | 0.95256 | 0.94288 | 0.98348 | 0.93132 | 0.91506 | 0.13452 | — | — |
| L+A, OOF | 0.95291 | 0.94337 | 0.98348 | 0.93188 | 0.91610 | 0.13714 | 0.95207 | 0.13585 |
| L+A + bias, OOF | 0.95310 | 0.94251 | 0.98590 | 0.93088 | 0.92288 | 0.12819 | 0.95315 | 0.12985 |
| L+A+B, OOF | **0.95380** | 0.94352 | 0.98476 | 0.93312 | 0.91975 | 0.13056 | 0.95282 | 0.13227 |
| L+A+B + bias, OOF | **0.95462** | 0.94399 | 0.98722 | 0.93266 | 0.92027 | 0.12523 | **0.95470** | 0.12707 |

| Macro-F1 comparison | Full dev Δ [paired 95% CI] | Clean dev Δ [paired 95% CI] |
| --- | ---: | ---: |
| Calibrated B vs calibrated A | +0.00304 [−0.00234, +0.00839] | +0.00291 [−0.00245, +0.00832] |
| L+A+B vs L | +0.00579 [+0.00264, +0.00911] | +0.00533 [+0.00233, +0.00861] |
| L+A+B vs same-fold L+A | +0.00089 [−0.00069, +0.00261] | +0.00074 [−0.00085, +0.00235] |
| L+A+B + bias vs L | +0.00662 [+0.00278, +0.01065] | **+0.00722** [+0.00352, +0.01121] |
| L+A+B + bias vs same-fold L+A | +0.00171 [−0.00109, +0.00451] | +0.00263 [−0.00006, +0.00542] |
| L+A+B + bias vs L+A+B | +0.00082 [−0.00192, +0.00347] | +0.00189 [−0.00091, +0.00459] |

Raw B reached **96.14% HLT recall**, 5.84 percentage points above raw A. Calibrating B reduced HWT→HLT errors **430 → 169** (zh **105 → 42**), increased HLT→HWT **56 → 153**, and left HLT→LGT at **18**. B led calibrated A overall, while A led in zh (**0.93423 vs 0.93027**). Adding bias to L+A+B lowered HLT→LGT **36 → 19** and HWT→HLT **88 → 78**, increased HLT→HWT **118 → 134**, and lowered light-HLT recall **0.81897 → 0.80819** (clean **0.81779 → 0.80694**). The biased blend reached zh Macro-F1 **0.92831** on full dev and **0.92728** on clean dev. The bias gain interval spans zero on both populations. Keep the existing calibration as the default and carry the bias variant into the second-seed comparison. [Per-language, length, edit-slice and confusion results](/tmp/mac-xlmb-blend.md)

### Run artifacts

| Candidate | Configuration and replay evidence |
| --- | --- |
| linear | Seed 41, character 3–5-gram TF-IDF and linear classifier. [Run directory](../work/runs/linear-41-a6a5d950f9ee/) |
| lexical | Seed 41, full-document character 2–6-grams and Unicode word 1–2-grams, TF-IDF and multinomial logistic regression. [Run directory](../work/runs/lexical-41-c3e5b2da7f50/) |
| lexical-style | Seed 41, lexical and 110-feature style gradient boosting, mixed at 0.65 / 0.35 in probability space. [Run directory](../work/runs/lexical-style-41-e7700b22b24d/) · [Local single-model winner](../work/winner.json) |
| xlm-A | `gpu:~/AIGC-Detect/work/runs/xlm-A-41-8322a75febef/` holds `best.pt` and dev artifacts. Seed 41, XLM-R-base revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, one epoch, four × 96-token windows, batch 1, accumulation 8, LR 2e-5. Runtime 3,336.09 s, peak 5,568,978,432 bytes. The dev predictions SHA-256 matches the GPU copy. [Config](/tmp/xlmA_config.json) · [Metrics](/tmp/xlmA_metrics.json) · [Runtime](/tmp/xlmA_runtime.json) · [Probabilities](/tmp/xlmA_dev_probs.json) |
| xlm-B | `gpu:~/AIGC-Detect/work/runs/xlm-B-41-84b76c4e3fd7/` completed on `3fa497c` with 5,761 optimizer updates and 5,757 dev predictions. Seed 41, same XLM-R-base revision, variant B edit supervision, one epoch, 96 tokens per window, batch 1, accumulation 8, LR 2e-5. End-to-end wall time 1:22:58.9, pipeline runtime 4,806.72 s through first dev evaluation, peak allocated 5.187 GiB (5,568,988,672 bytes). Mac and GPU SHA-256 values matched for the A/B probabilities and B metrics. GPU report: `gpu:/tmp/gpu-xlmB-qwenA-report.md`. [Config](/tmp/xlmB_config.json) · [Metrics](/tmp/xlmB_metrics.json) · [Probabilities](/tmp/xlmB_dev_probs.json) |
| OOF blend | Aligned 5,757 unique dev IDs across all members. The xlm-A weight varies from 0.249 to 0.289 in the two-member calibrator. [Replay script](/tmp/mac_blend_study.py) · [Results and fold weights](/tmp/mac-blend-study-results.json) |

### Development language slices

Values are **Macro-F1 / HLT recall**. Language is the original's heuristic bucket. Spanish metrics are undefined for zero support. [Local run metrics](../work/runs/) · [Blend slices](/tmp/mac-blend-study-results.json)

| Proxy | Dev texts | linear | xlm-A | lexical | lexical-style | Two-member OOF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 963 | 0.92126 / 0.84735 | 0.93414 / 0.89408 | 0.95198 / 0.90654 | 0.95824 / 0.91900 | 0.96033 / 0.92212 |
| de | 957 | 0.89839 / 0.80251 | 0.91240 / 0.84013 | 0.93403 / 0.89028 | 0.93916 / 0.89342 | 0.94129 / 0.89655 |
| en | 939 | 0.91598 / 0.83706 | 0.95075 / 0.94569 | 0.96147 / 0.92971 | 0.96472 / 0.94249 | 0.96580 / 0.94569 |
| es | 0 | — | — | — | — | — |
| fr | 957 | 0.91868 / 0.84953 | 0.91364 / 0.90596 | 0.95392 / 0.91223 | 0.96429 / 0.91850 | 0.96326 / 0.91850 |
| pt | 972 | 0.91774 / 0.82716 | 0.91066 / 0.93519 | 0.96181 / 0.91667 | 0.95459 / 0.90741 | 0.96182 / 0.91975 |
| ru | 3 | 1.00000 / 1.00000 | 1.00000 / 1.00000 | 1.00000 / 1.00000 | 1.00000 / 1.00000 | 1.00000 / 1.00000 |
| zh | 960 | 0.81562 / 0.69688 | 0.92030 / 0.89687 | 0.89750 / 0.85313 | 0.90807 / 0.86562 | 0.92376 / 0.88750 |
| unknown | 6 | 0.82222 / 1.00000 | 0.82222 / 1.00000 | 1.00000 / 1.00000 | 0.82222 / 1.00000 | 0.82222 / 1.00000 |

The updated full-dev slice table uses Macro-F1, with HLT recall also shown for raw B. See the first table for group sizes. [Mac calibration and blend slices](/tmp/mac-xlmb-blend.md) and `gpu:/tmp/gpu-xlmB-qwenA-report.md`.

| Proxy | B, raw Macro-F1 / HLT recall | A + bias | B + bias | L+A | L+A + bias | L+A+B | L+A+B + bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ar | 0.91687 / 0.94704 | 0.94281 | 0.93661 | 0.96033 | 0.96053 | 0.95929 | 0.95949 |
| de | 0.91171 / 0.93417 | 0.92212 | 0.91930 | 0.94129 | 0.94139 | 0.94024 | 0.94032 |
| en | 0.94651 / 0.97125 | 0.95738 | 0.96367 | 0.96687 | 0.96908 | 0.96794 | 0.97119 |
| es | — | — | — | — | — | — | — |
| fr | 0.91355 / 0.97492 | 0.93508 | 0.94152 | 0.96113 | 0.96233 | 0.96643 | 0.96332 |
| pt | 0.88331 / 0.97840 | 0.91533 | 0.93419 | 0.96287 | 0.96401 | 0.96287 | 0.96503 |
| ru | 1.00000 / 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| zh | 0.87271 / 0.96250 | 0.93423 | 0.93027 | 0.92585 | 0.92216 | 0.92599 | 0.92831 |
| unknown | 0.82222 / 1.00000 | 1.00000 | 1.00000 | 0.82222 | 0.82222 | 1.00000 | 1.00000 |

### Development length, edit, and format slices

Short and long use training character quartiles **≤1,682** and **≥3,108**. Light and heavy use HLT-to-original cosine-distance quartiles **≤0.024470** and **≥0.087150** on normalized character 1–3-gram counts. The edit slices contain HLT only. Format-normalized results use the full dev set and fixed weights after NFKC, removal of recognized list prefixes, and whitespace collapse. The transform changed 1,673 inputs in the audit and does not depend on class labels. [Local run metrics](../work/runs/) · [Lexical audit](/tmp/codex-error-lexical.md) · [Initial blend slices](/tmp/mac-blend-study-results.json) · [Updated blend slices](/tmp/mac-xlmb-blend.md)

| Candidate | Short (1,464) Macro-F1 / HLT recall | Long (1,520) Macro-F1 / HLT recall | Light (464) HLT F1 / recall | Heavy (468) HLT F1 / recall | Normalized Macro-F1 / HLT recall / flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear | 0.85896 / 0.79371 | 0.91052 / 0.81432 | 0.82976 / 0.70905 | 0.91415 / 0.84188 | 0.89136 / 0.80042 / 108 |
| xlm-A | 0.94235 / 0.93881 | 0.89638 / 0.84881 | 0.89128 / 0.80388 | 0.97368 / 0.94872 | Pending |
| lexical | 0.92464 / 0.90734 | 0.94570 / 0.86737 | 0.89655 / 0.81250 | 0.96460 / 0.93162 | 0.94216 / 0.89786 / 53 |
| lexical-style | 0.93698 / 0.92483 | 0.94723 / 0.86737 | 0.89392 / 0.80819 | 0.96689 / 0.93590 | 0.93961 / 0.87702 / 133 |
| lexical-style + xlm-A, OOF | 0.94611 / 0.93357 | 0.95008 / 0.87268 | 0.89786 / 0.81466 | 0.97481 / 0.95085 | Pending |
| B, raw | 0.90917 / 0.98252 | 0.88241 / 0.94960 | 0.95378 / 0.91164 | 0.99138 / 0.98291 | Pending |
| A + bias, OOF | 0.94759 / 0.93531 | 0.90940 / 0.85146 | 0.88462 / 0.79310 | 0.97705 / 0.95513 | Pending |
| B + bias, OOF | 0.94741 / 0.94580 | 0.91949 / 0.87003 | 0.89917 / 0.81681 | 0.98150 / 0.96368 | Pending |
| L+A, same-fold OOF | 0.94673 / 0.93531 | 0.94783 / 0.87003 | 0.89655 / 0.81250 | 0.97481 / 0.95085 | Pending |
| L+A + bias, OOF | 0.94828 / 0.94930 | 0.95138 / 0.87798 | 0.89786 / 0.81466 | 0.97817 / 0.95726 | Pending |
| L+A+B, OOF | 0.94793 / 0.94056 | 0.95018 / 0.87798 | 0.90047 / 0.81897 | 0.97705 / 0.95513 | Pending |
| L+A+B + bias, OOF | 0.95329 / 0.94930 | 0.95040 / 0.87268 | 0.89392 / 0.80819 | 0.97705 / 0.95513 | Pending |

### Near-duplicate-filtered vocabulary and style audit

Both the archived linear model and the lexical prototypes were scored on the 5,700-text filtered diagnostic. The audit names for production lexical and lexical-style are `logistic` and `logistic_style`. The paired intervals below use **20,000** source-cluster draws against linear, seed 41. The simultaneous intervals account for the seven candidates in that audit. The filtered baseline's absolute 95% interval is **[0.88970, 0.90488]**. The style mixture's paired gain over lexical alone is **+0.00456 [−0.00017, +0.00920]**. [Audit report](/tmp/codex-error-lexical.md) · [Exact stored scores and intervals](/tmp/codex-lexical-v1/clean_scores.json) · [Replay commands](/tmp/codex-lexical-v1/REPRODUCE.md)

| Candidate | Full dev F1 | Filtered dev F1 | Δ vs linear | Paired 95% CI | Simultaneous 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear | 0.89786 | 0.89738 | — | — | — |
| Style only | 0.84893 | 0.84797 | −0.04941 | [−0.05992, −0.03898] | [−0.06039, −0.03842] |
| Lexical SGD | 0.92817 | 0.92781 | +0.03043 | [+0.02283, +0.03775] | [+0.01945, +0.04141] |
| lexical | 0.94350 | 0.94293 | +0.04555 | [+0.03824, +0.05273] | [+0.03457, +0.05654] |
| SGD + style | 0.92517 | 0.92460 | +0.02722 | [+0.01890, +0.03531] | [+0.01624, +0.03821] |
| lexical-style (logistic + style) | 0.94801 | 0.94749 | +0.05011 | [+0.04262, +0.05764] | [+0.03913, +0.06109] |
| SGD + logistic + style | 0.94725 | 0.94672 | +0.04935 | [+0.04204, +0.05658] | [+0.03837, +0.06033] |
| SGD + logistic + style + linear | 0.94374 | 0.94317 | +0.04580 | [+0.03870, +0.05284] | [+0.03481, +0.05678] |

Filtered-development language scores are Macro-F1 / HLT recall. The normalization column uses full dev and the archived linear weights.

| Proxy | Filtered dev texts | linear | lexical | lexical-style | Full dev normalized linear Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ar | 957 | 0.92076 / 0.84639 | 0.95168 / 0.90596 | 0.95798 / 0.91850 | 0.92126 |
| de | 954 | 0.89806 / 0.80189 | 0.93382 / 0.88994 | 0.93896 / 0.89308 | 0.90055 |
| en | 930 | 0.91627 / 0.83871 | 0.96110 / 0.92903 | 0.96438 / 0.94194 | 0.91598 |
| es | 0 | — | — | — | — |
| fr | 936 | 0.91793 / 0.84936 | 0.95288 / 0.91026 | 0.96348 / 0.91667 | 0.91975 |
| pt | 954 | 0.91725 / 0.82704 | 0.96109 / 0.91509 | 0.95373 / 0.90566 | 0.91668 |
| ru | 3 | 1.00000 / 1.00000 | 1.00000 / 1.00000 | 1.00000 / 1.00000 | 1.00000 |
| zh | 960 | 0.81562 / 0.69688 | 0.89750 / 0.85313 | 0.90807 / 0.86562 | 0.77643 |
| unknown | 6 | 0.82222 / 1.00000 | 1.00000 / 1.00000 | 0.82222 / 1.00000 | 0.82222 |

On this population, linear → lexical-style raises HLT recall **0.81000 → 0.90684** overall, **0.71150 → 0.80694** for light HLT, and **0.84017 → 0.93521** for heavy HLT. Short and long Macro-F1 improve **0.85845 → 0.93642** and **0.91074 → 0.94688**. Filtered format normalization yields **0.89081** for linear and **0.93900** for lexical-style. The linked audit records clean per-language scores, normalized scores and error transitions. The matched-population xlm-A/B and blend scores are recorded above. [Winner diagnostics](/tmp/codex-lexical-v1/winner.json) · [Format and baseline breakdown](/tmp/codex-lexical-v1/baseline.json)

### Remaining experimental evidence

| Comparison | Status and evidence to record |
| --- | --- |
| Neural backbones | Wave 3 through Wave 5 Dev results are recorded above. Matched second-seed comparisons are pending. |
| Edit extent and fragment order | **Pending.** Match backbone, token budget and training steps for class-only, edit extent, edit plus order, and shuffled-order runs. Compare n-gram 1–3 versus multiscale 1–7. Test the order gain against both controls on two seeds. |
| ru/es coverage and augmentation | Translated design replay complete. Native pt/ar leave-one-language-out controls, panel-excluding confirmation, and matched A0/A1 scores are pending. |
| Final system vs best single | **Pending freeze.** Seed-41 filtered blend diagnostics are recorded above. Archive the second-seed comparison, any format-normalized neural predictions, and the final member/calibrator choice. |

## Official schedule and platform

Status from the **2026-12-22 17:50 CST official check**: GitHub repo `NLP2CT/COLING-2027-Workshop-AIGCTrustDetect` (`main` at `f24b7b3f`) has tags `['task1-training-v1', 'task1-phase1-v1']`; **`testp2.json` is not yet released**. The official platform is **Codabench #18996** (`https://www.codabench.org/competitions/18996/`), currently showing only Phase 1 (`AIGCTrustDetect 2027 Development Phase`, `2026-12-19T16:00:00Z` → `2026-12-24T12:00:00Z` = **2026-12-24 20:00 CST**, max 5 submissions/day, max 100 total; single ZIP containing only root-level `prediction.json`). Team account `elis404` is verified and active on #18996. Under the official two-phase protocol, Phase 1 provides diagnostic Macro-F1 only, Phase 2 scores stay hidden until close, and only Phase 2 counts for final ranking. [Codabench #18996](https://www.codabench.org/competitions/18996/) · [Phase 1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase1-v1) · [Official evaluation](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#evaluation)

| Event | Official window or deadline | Beijing time and status |
| --- | --- | --- |
| Phase 1, `testp1.json` | 2026-12-19 16:00 UTC to 2026-12-24 12:00 UTC | **LIVE (COMPLETE for our team: `0.9790` active, closes 2026-12-24 20:00 CST)** |
| Phase 2, `testp2.json` | 2026-12-24 16:00 UTC to 2026-12-26 08:00 UTC (2 submissions total) | **SUBMITTED (ID `1173776`, 2026-12-25 11:33 CST; closes 2026-12-26 16:00 CST)** |
| Final prediction submission | 2026-12-25 23:59 AoE (UTC−12) | **2026-12-26 19:59 CST (UTC+8)** |
| Leaderboard and system-paper call | Tentative 2026-12-30 | Time pending |
| Reproducibility review | Entry, cutoff rank, and deadline pending | Track separately from leaderboard and paper |
| System paper | 2027-01-10 23:59 AoE (UTC−12) | **2027-01-11 19:59 CST (UTC+8)** |

OpenReview paper submission is open under **Shared Task Track → Task 1: Multilingual LLM-Generated Text Detection** with archival and non-archival options. Use double-anonymous ACL review format, four content pages per the system-paper announcement, a Limitations section, and the Responsible NLP checklist. Check the system-paper call for any changes. [Track 1 timeline](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#timeline) · [System-paper page limit](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/blob/main/acl-portal-cfp.md) · [Workshop CFP](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/call-for-papers) · [OpenReview venue](https://openreview.net/group?id=coling-iccl.org/COLING/2027/Workshop/AIGCTrustDetect)

## Budget ledger

| Item | USD | Accounting basis |
| --- | ---: | --- |
| Cumulative eligible spend (reconciled estimate) | **~$198–$205** (pending exact GCP billing export) | Audited from `gcloud compute operations list`: `aigc-h100-spot` `27.63h` (Dec 10–17) + Phase 1 VMs `0.81h` (Dec 20) + Stage 0 VM `0.83h` (Dec 20) + Phase 2 VM `0.49h` (Dec 25, 29.6m) = **`29.76h`** `a3-highgpu-1g` Spot in `us-central1` (`~$6.59/h` bundled Spot rate) + 6 days deleted `250 GB pd-ssd` (`~$8.50`). All cloud compute complete; `0` project VMs / `0` project disks / `$0.00/day`. |
| Pre-credit campaign cap | **$200.00** | GPU rental, cloud host/storage/transfer and paid API usage combined |
| Applied credits / out of pocket | **Pending reconciliation** | Requires the itemized GCP billing export at campaign end (excludes user's unrelated `taiwan-relay` `e2-micro`). |
| Ongoing daily cloud cost | **$0.00 / day** | `0` project VMs, `0` project disks, `0` snapshots, `0` static IPs; `189.91 MiB` in Always-Free 5 GB `us-central1` GCS bucket `gs://aigc-track1-f18945d2`. |

On **2026-12-20**, after completing Phase 1 (`0.9764`) and Stage 0 (`0.9790`) and downloading/verifying all local artifacts, all temporary H100 VMs, disks, and `phase_ops/` / `stage0_ops/` GCS staging objects were deleted (`0` project instances, `0` project disks; `gs://aigc-track1-f18945d2` remains at `189.91 MiB` Always-Free). Final billing reconciliation will use the exact itemized GCP billing export at campaign close. [Project budget cap](../TRACK1_GOAL.md)

## Final acceptance and delivery slots

| Deliverable | Current status and trigger | Evidence to fill |
| --- | --- | --- |
| Frozen blind evaluation | **COMPLETE (2026-12-17).** Selection permanently closed; `GA` frozen (`work/freeze.json`, `41da9a6`) and evaluated once on 5,757 blind docs (`work/blind.json`: **0.98801 Macro-F1**, **1.00000 LGT F1**, **0.98784** format-norm, **+0.1914 pp** vs best single `C41`). | Complete in `work/freeze.json`, `work/blind.json`, `work/48h/final_spec.json`, `work/48h/mock_replay_report.json` (`PASS`), and GCS `gs://aigc-track1-f18945d2`. |
| Phase 1 prediction and receipt | **COMPLETE (2026-12-20, Codabench #18996, `elis404`).** `testp1.json` (`3,000` rows, `be880a3f...`): `GA` baseline **`0.9764`** (`1134265`) → `candidate_U` **`0.9787`** (`1134985`) → `candidate_U_headtail` **`0.9790`** (`1135055`, active; `d87f4c36...`). `3,000/3,000` bit-exact replay verified. | Complete in `work/official/phase1/`, `work/stage0_ops/aigc-stage0-20261220102605-2368/`, and Codabench #18996 submission logs. |
| Phase 2 final prediction and receipt | **SUBMITTED (2026-12-25 11:33 CST, Codabench #18996 ID `1173776`).** `testp2.json` (`1,000` rows, `755e97c9...`); `submission_phase2.zip` (`cc60fa95...`) containing `prediction.json` (`acffc16f...`), `technical_report.pdf` (`cc735d52...`), and `github_url.txt` (`048e7ff8...`). Awaiting `RESULT: 1` check confirmation and Dec 30 leaderboard. | Confirm green `Finished` + `RESULT: 1` log on `1173776`; record final score and rank on Dec 30. |
| Official leaderboard and awards | **Awaiting publication.** Campaign goal is first place on Phase 2 Macro-F1. | Official URL or snapshot, publication time, Phase 2 score, rank, ranked team count, leader score, gap to leader, and award evidence if applicable. |
| Reproducibility bundle and technical report | **Pending freeze, official packaging instructions, and clean-environment replay.** Local checkpoints, lockfile, smoke outputs and audit commands are indexed above. | Bundle location and SHA-256, environment and pinned revisions, data/split manifests, training and inference commands, seeds and observed variation, weight checksums, augmentation/feature provenance, archived copies of the cited `/tmp` evidence, technical report, clean-environment replay log with per-ID and digest agreement, and organizer delivery receipt if requested. |
| OpenReview system paper | **Draft available.** Update at freeze and after official results. | Anonymous four-page ACL review PDF, checklist, archival option and author metadata verified in OpenReview, PDF SHA-256, forum/submission ID, timestamp, receipt and decision. [Draft](SYSTEM_PAPER_DRAFT.md) |
| Final cost reconciliation | **Pending billing export.** The GCP H100 Spot instance is terminated. | Itemized usage export or invoices, pre-credit subtotal against $200.00 cap, applied credits and net charges. |

For each official phase, track **generated → received → scored valid** separately. Prediction validation covers unique and complete IDs in input order, row count, integer labels 0–2, and allowed fields. Each prediction uses only the current document and any permitted supplied language. Archive any organizer policy updates with their retrieval date. [Final acceptance protocol](../TRACK1_GOAL.md#最终验收) · [Official rules and reproducibility](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules)

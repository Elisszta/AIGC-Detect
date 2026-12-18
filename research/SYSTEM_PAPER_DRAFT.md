# Detecting Light LLM Edits with Multilingual Model Ensembles

*Anonymous system paper · AIGCTrustDetect Track 1*

<!-- Four-page ACL review plan. Page 1 covers the abstract and Sections 1–2, page 2 Section 3 and the main results table, page 3 the diagnostic analyses, and page 4 Sections 5–6. Submission deadline is 11 January 2027 at 19:59 UTC+8 (10 January, 23:59 AoE). References follow the content pages. -->

## Abstract

A text lightly edited by a language model can retain almost all of its human source. We combine two schedule-diverse multilingual MoE decoders (Qwen4-35B-A3B-FP8 trained with constant and cosine-warmup schedules), a hybrid linear/full-attention decoder (Qwen3.5-4B-Base), and a bidirectional encoder (BGE-M3) for three-way text classification with multiscale character n-gram edit supervision. On 5,757 leakage-audited development texts, an equal-weight, zero-bias probability blend reaches **0.98732 Macro-F1** (0.98662 after formatting normalization), outperforming all out-of-fold learned weighting methods under 5-fold and 10-fold grouped-cluster cross-validation. Crucially, native leave-one-language-out evaluation on 7,791 unseen Portuguese texts reverses an earlier machine-translated proxy ranking: bypassing the large MoE decoder drops Macro-F1 by **2.26 percentage points** (95% CI [−2.62, −1.90] pp), exposing severe translationese bias in MT proxies. On a locked, once-evaluated 5,757-document independent blind split, the frozen system reaches **0.98801 Macro-F1** (95% CI [0.98506, 0.99079]; **1.00000** LLM-generated F1; **0.98784** after formatting normalization with 3 label flips), exceeding our strongest single 35B model by **+0.1914 pp**.

## 1. Introduction

AIGCTrustDetect Track 1 distinguishes human-written text (HWT), fully LLM-generated text (LGT), and human-written text refined by an LLM (HLT). HLT can preserve the source's voice and structure while changing a few tokens. We use paired human and refined texts during training to supervise edit extent. The detector receives a single document at inference. We evaluate whether architectural diversity reduces errors at the HWT–HLT boundary and whether language-specific blends help when development data have little coverage of the target languages. [Shared-task definition and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

## 2. System Overview

**Backbones and training diversity.** `A41` and `C41` adapt the text backbone of `Qwen4-35B-A3B-FP8` (mixture-of-experts decoder with CPU-offloaded per-layer embeddings) using rank-16 LoRA for one epoch (5,761 updates), differing in learning-rate schedule: constant LR (`A41`, conservative on HWT) versus 6% linear warmup plus cosine decay (`C41`, higher HLT recall and stronger formatting resilience). `Q35` adapts `Qwen3.5-4B-Base` (interleaved Gated DeltaNet linear attention and full attention, supporting 201 languages) for one epoch. `B` adapts `BGE-M3` (bidirectional encoder) with BF16 and rank-16 LoRA for two epochs. All four classifiers consume contiguous inputs up to 1,536 tokens. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-4B-Base) · [BGE-M3](https://arxiv.org/abs/2402.03216)

**Auxiliary heads.** A regression head supplements three-class cross-entropy with edit targets of 0 for HWT and 1 for LGT. For HLT, the target is one minus a weighted cosine similarity of normalized character n-gram count vectors between the refined and source texts, across orders 1–7. The auxiliary loss masks identical normalized pairs. All four frozen models use multiscale edit supervision.

**Frozen ensemble and routing.** Our frozen primary system `GA` averages probabilities equally across `A41`, `C41`, `Q35`, and `B` (`0.25` each) with unit temperatures, zero class offsets, and `--eval-batch 1` (enforced after H100 preflight showed batched FP8 inference introduced up to 0.226 probability drift). Because native zero-shot Portuguese LOLO rejected bypassing Qwen4, explicitly tagged Russian (`ru`) and Spanish (`es`) inputs route to the native-LOLO-validated `G0` recipe (`0.50 A41 + 0.25 Q35 + 0.25 B`, skipping `C41` forward passes); missing or unrecognized tags fall back to `GA`.

## 3. Experimental Setup & Leakage-Audited Evaluation Protocol

The official v1 data contain 19,200 triplets with one example per class. The fixed training and development partitions contain 46,086 and 5,757 texts respectively. A source-cluster split keeps triplet members and known related texts together. Training uses seed 41. Language slices use the language inferred from the triplet's human original. The development audit found no clear Russian- or Spanish-dominant text. [Official data release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1)

Normalized exact hashes give zero train–dev matches. An exact character 5-gram Jaccard join at 0.85 or higher finds 232 train–dev document pairs. Closing the quarantine under source-cluster membership and within-development near-duplicate links removes 19 triplets, leaving a 5,700-text diagnostic with the training fit fixed. For audited five-fold out-of-fold (OOF) calibration, we merge source clusters connected by within-development near-duplicate links. Each calibration fit minimizes log loss on four folds and predicts the fifth. We report the mean of the three class F1 scores. Wave 5 intervals use 20,000 paired source-cluster bootstrap draws on saved predictions.

The separate translation design panel contains 720 texts from 120 training parent clusters. Probability replay matches document IDs on development and matches translator, target language, and source ID on the design panel. Shared training parents and one translation engine make the panel suitable for directional comparisons. A0 uses official, unaugmented training text. The A1 light-edit pool passed quality control for all 240 candidates and all edits are visible within Q4's input. A matched A0/A1 performance comparison is pending.

## 4. Development Results & Ablations

| Wave | System or comparison | Dev Macro-F1 | Format-normalized Dev |
| --- | --- | ---: | ---: |
| 1 | Character TF-IDF linear | 0.89786 | 0.89136 |
| 1 | Lexical-style + XLM-R A/B, OOF with bias | 0.95462 | — |
| 2 | mDeBERTa-v3-base | 0.96206 | 0.96188 |
| 2 | Four-member OOF, zero bias / fitted bias | 0.96554 / 0.96735 | 0.96554 / 0.96616 |
| 3 | BGE-M3 | 0.96975 | 0.96975 |
| 3 | Five-member OOF, fitted bias / zero bias | 0.97098 / 0.97235 | 0.97150 / 0.97252 |
| 4 | Qwen3-4B-Base | 0.98036 | 0.97984 |
| 5 | Q35 | 0.98123 | 0.98140 |
| 5 | Q4 (`A41`, constant LR) | 0.98454 | 0.98315 |
| 5 | `G0` (`0.50 A41 + 0.25 Q35 + 0.25 B`) | 0.98628 | 0.98541 |
| 6 | Q4 (`C41`, 6% warmup + cosine LR) | 0.98576 | 0.98541 |
| 6 | **Frozen `GA` (`0.25 A41 + 0.25 C41 + 0.25 Q35 + 0.25 B`)** | **0.98732** | **0.98662** |
| — | **Frozen `GA` on Independent Blind (`n=5,757`, one-shot)** | **0.98801** | **0.98784** |

Across 1,883 full / 1,867 clean audited Dev clusters (20,000 paired bootstrap draws), `GA` beats `G0` by **+0.104 pp** (79 → 73 errors; 96.94% positive Clean draws; 98.28% positive Format draws; zero long-text degradation at 0.98049), passing all 10 pre-blind promotion gates. Under strict 5-fold and 10-fold grouped-cluster OOF evaluation, equal-weight `GA` outperformed convex log-loss, L2, Brier, per-model temperature scaling, and exhaustive Macro-F1 grid search (which overfit from 71 in-sample errors to 78–84 OOF errors).

**Fine edits dominate residual errors.** Single-model `A41` made 89 Dev errors (14 HWT→HLT, 73 HLT→HWT; 56/464 light-HLT misses, 46/118 ultra-light misses ≤0.01 edit distance), despite every missed HLT having a visible edit within the 1,535-token input (median first changed token index 11, max 822). `C41` reduced HLT misses to 58 (47 light-HLT) while raising HWT→HLT to 22; averaging `A41` and `C41` inside `GA` restored HWT→HLT back to 16 while preserving HLT recall gains.

**Formatting resilience.** With frozen weights, NFKC normalization, list-prefix removal, and whitespace collapse flip 8 `A41`, 4 `C41`, 7 `Q35`, 0 `B`, and 4 `GA` labels on Dev (5,757 docs), and only **3 `GA` labels on Blind** (`0.052%` flip rate; Macro-F1 **0.98784**).

**Translationese versus native zero-shot transfer.** On the translated `ru/es` design panel, `Q35+B` led at 0.88394 while Dev-fitted calibration degraded `ru/es` by 2.03–4.40 pp. However, **native Portuguese leave-one-language-out evaluation** (retraining `Q4`, `Q35`, and `B` from scratch on 38,211 non-Portuguese texts with zero translated inputs and evaluating on 7,791 native excluded-train + 972 native Dev Portuguese texts) reversed that ranking completely: `Q4` achieved **0.97984** (157 errors) versus `Q35` **0.96813** (248 errors) and `B` **0.93300** (519 errors, 449 HWT→HLT false positives). Consequently, bypassing Qwen4 (`R = 0.50 Q35 + 0.50 B`) lost **−2.2601 pp** vs `G = 0.50 Q4 + 0.25 Q35 + 0.25 B` (`0.95403` vs `0.97663`; 95% cluster CI **[−2.6247, −1.8953] pp**, `P(R>G) = 0.00000`) on 7,791 unseen native texts and **−1.0341 pp** on 972 native Dev texts (`0.96910` vs `0.97944`). We therefore rejected the Q4-bypass route and retained Qwen4 (`G0`) on `ru/es`.

**Independent blind generalization.** Evaluated strictly once after locking `freeze.json` (commit `41da9a6`), `GA` achieved **0.98801 Macro-F1** (95% cluster CI **[0.98506, 0.99079]**, 69 errors: 23 HWT→HLT, 46 HLT→HWT, 0 HLT→LGT; **1.00000 LGT F1** on 1,919 texts; **+0.1914 pp** paired gain over best single `C41`). Every primary language exceeded 0.980 (`pt` 0.99177, `fr` 0.99164, `ar` 0.98858, `zh` 0.98854, `en` 0.98722, `de` 0.98015), with Long Macro-F1 **0.98413** and Light-HLT recall **92.76%**.

**Inference hygiene.** Offline mock replay verified exact forward/reversed-order agreement, singleton `ru` agreement, and missing/unknown-tag fallback at `--eval-batch 1`. Although an earlier saved-probability cascade saved 42.2% of Q4 forwards on Dev, error audits showed 17 early-exit errors on OOD probes; official inference therefore runs the full frozen ensemble without early exit.

## 5. Phase 1/2 Official Results

| Phase | Official Macro-F1 | Status |
| --- | --- | --- |
| Phase 1 diagnostic | **PENDING** | Official feedback pending |
| Phase 2 final | **PENDING** | Official score, rank and evaluated team count pending |

## 6. Limitations & Reproducibility

Development estimates condition on one training seed and a population used for model selection. The lexical near-duplicate audit can miss semantic overlap. The translated design panel has shared training parents and cannot establish performance on original Russian or Spanish. Residual false positives among human-written documents limit use for individual authorship judgments.

The frozen artifact record (`work/freeze.json`, `ensemble_sha256 = f9f8a607...`, `inference_sha256 = 01ada8ab...`) pins exact Hugging Face model/tokenizer revisions, `uv.lock`, split manifest, four member weight SHA-256 digests, routing rules, and `--eval-batch 1`, and passed offline order/singleton/missing-tag contract replay. The final anonymous artifact archive will be finalized alongside Phase 1/2 official results. [Responsible NLP Research Checklist](https://aclrollingreview.org/responsibleNLPresearch/)

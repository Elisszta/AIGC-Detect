# Full-Document Evidence for Multilingual Human, Generated, and LLM-Refined Text Detection

*Anonymous submission · AIGCTrustDetect Track 1*

<!-- ACL review layout, four content pages. Page 1 abstract, introduction and data. Page 2 architecture. Page 3 experiments. Page 4 error analysis, limitations and ethics. References follow the content pages. -->

## Abstract

Distinguishing LLM-refined writing from fully human or generated text requires evidence about edits that may leave the original document largely intact. We study full-document lexical and burstiness/positional-drift stylometric stacking together with long-context multilingual neural models supervised by multiscale edit extent on the official AIGCTrustDetect Track 1 data. A train-only 3-fold source-cluster context stack (`lexical-context`) reaches **0.95543** development Macro-F1 on CPU; a 2-epoch `mDeBERTa-v3-base` (`head_tail 512`) reaches **0.96206**; and a 2-epoch `BGE-M3` model covering **1,536 contiguous tokens** with BF16+LoRA reaches **0.96975** with **0/5,757** format-normalization flips. Source-cluster out-of-fold calibration combining `BGE-M3`, `mDeBERTa-v3-base`, `lexical-context`, and `XLM-R` raises development Macro-F1 to **0.97235** without class bias (**+0.00259**, 95% CI **[+0.00033, +0.00487]** over `BGE-M3`; **+0.07448** over the character TF-IDF baseline) and reaches **0.97252** after format normalization (5/5,757 flips). A pure-SDPA causal `Qwen3-4B-Base` (`contiguous 1,536`) model is training to add a fourth distinct architecture family. Russian and Spanish are effectively unrepresented in the audited development data. [TBD] Final 4-family ensemble, second-seed checks, `ru/es` stress panel, and independent blind/official results.

## 1. Introduction

The shared task distinguishes three writing processes. HWT is human-written, LGT is fully LLM-generated, and HLT is human-written and then LLM-refined. HLT can retain the source's terminology, layout, and voice. We compare features from the entire document with contextual representations, and use training triplets to test whether paired edits can supervise a detector that sees a single document at inference. [Shared-task definition and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

## 2. Task and Data Audit

Official v1 contains **19,200 groups / 57,600 texts**, one per class per group, with no empty text fields. The release asset is **183,953,491 bytes**, SHA-256 `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b`. The source-cluster split has **15,362 / 1,919 / 1,919** train, development, and locked blind groups (**46,086 / 5,757 / 5,757** texts), respectively. The task targets Arabic, Chinese, English, French, German, Portuguese, Russian, and Spanish. We infer language buckets from the human original because the release supplies group IDs and texts without language labels. [Official v1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1)

The train and development partitions have disjoint manifest clusters and no shared normalized exact-text hashes. An exact join at Unicode character 5-gram Jaccard ≥0.85 finds **232** train–dev pairs. Following within-dev links and manifest clusters, we exclude **19 groups / 57 texts** for the filtered development diagnostic. The original training population remains fixed.

The Russian proxy has one dev group, a Portuguese triplet with Cyrillic quoted material. There is no Cyrillic-dominant dev document. Spanish has zero manifest dev groups. All 12 texts in its train proxy were independently identified as French. Manual review of the eight dev texts flagged by a second identifier yielded no clear Spanish-dominant example. [TBD] Target-language support and train-derived translation stress tests.

## 3. System Architecture

**Full-document branch.** Multinomial logistic regression uses case-preserving character 2–6-grams and lowercase Unicode word 1–2-grams with train-only TF-IDF filtering. Our `lexical-style` baseline mixes logistic regression with a 110-feature histogram gradient-boosting (HGBDT) model at **0.65 / 0.35**. Our upgraded `lexical-context` branch performs strict train-only 3-fold source-cluster OOF stacking across logistic regression ($C=64$), calibrated `LinearSVC`, and a 253-feature burstiness and positional-drift HGBDT model, fused by a 62-dimensional context meta-learner without touching development data.

**Contextual branch.** Our initial neural baseline (`xlm-A/B`) fine-tunes `XLM-R-base` on four windows of up to 96 tokens. To eliminate heavy mid-document truncation, we evaluate `mDeBERTa-v3-base` (`head_tail` 512 tokens, full FP32 weights with native SentencePiece normalization parity), `BGE-M3` (`contiguous` 1,536 tokens with BF16 + LoRA $r=16$ and non-reentrant gradient checkpointing), and pure-GQA SDPA causal `Qwen3-4B-Base` (NF4 + LoRA with 4-quartile positional pooling, replacing `Qwen3.5-4B-Base` after measuring pure-PyTorch DeltaNet fallback at 0.14 docs/s without custom kernels). [XLM-R](https://aclanthology.org/2020.acl-main.747/) · [BGE-M3](https://arxiv.org/abs/2402.03216) · [mDeBERTa-v3](https://huggingface.co/microsoft/mdeberta-v3-base) · [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) · [QLoRA](https://arxiv.org/abs/2305.14314)

**Training-only edit supervision.** An auxiliary regression head supplements three-way cross-entropy. Targets are 0 for HWT, 1 for LGT, and one minus weighted cosine similarity between the HLT and its paired human original for HLT. The multiscale variant weights normalized character n-gram count cosines by order for \(n=1,\ldots,7\), renormalizing over orders available in both texts. Identical normalized HWT/HLT pairs are masked for the auxiliary loss. A second ablation adds fragment-pair order targets derived from source anchors and compares real and shuffled targets under matched budgets. Prediction consumes only the input document.

**Source-cluster calibration.** Five folds partition the development source clusters. For each held-out fold we fit component temperatures and nonnegative weights summing to one on the other four folds, minimizing multiclass log loss. We mix the calibrated probabilities and score each document once. [TBD] Final calibration population, member weights, and freeze specification.

## 4. Experimental Setup and Current Development Ablations

The development set has 1,887 source clusters. Training seed is 41. XLM-R uses one epoch and an effective batch of eight documents. Macro-F1 averages the three class F1 scores. Full-dev comparisons use 1,000 paired source-cluster bootstrap draws. The filtered lexical diagnostic uses 20,000.

| System | Dev Macro-F1 | HLT F1 | Long F1 | Format-norm F1 |
| --- | ---: | ---: | ---: | ---: |
| Character TF-IDF linear | 0.89786 | 0.85112 | 0.91052 | 0.89136 |
| XLM-R-base, class-only (`xlm-A`, 4×96) | 0.92357 | 0.89284 | 0.89638 | — |
| XLM-R-base, edit-supervised (`xlm-B`, raw / OOF bias) | 0.90750 / 0.93760 | 0.87669 / 0.90782 | 0.88241 / 0.91949 | — |
| Full-document lexical | 0.94350 | 0.92021 | 0.94570 | 0.94216 |
| Lexical-style (110-feature HGBDT) | 0.94801 | 0.92438 | 0.94723 | 0.93961 |
| `lexical-context` (train-only 3-fold OOF stack) | 0.95543 | 0.93456 | **0.95546** | 0.95197 |
| `mdeberta-B` (2ep, 512 head-tail, multiscale) | 0.96206 | 0.94430 | 0.94465 | 0.96188 |
| `bge-m3-B` (2ep, 1,536 contig, LoRA r=16) | 0.96975 | 0.95580 | **0.96579** | 0.96975 |
| Wave 2 OOF (4 members, bias) | 0.96735 | 0.95186 | 0.95474 | 0.96616 |
| Wave 3 OOF (5 members, bias) | 0.97098 | 0.95720 | 0.96496 | 0.97150 |
| Wave 3 OOF (5 members, **no bias**) | **0.97235** | **0.95952** | 0.96500 | **0.97252** |

On full development, Wave 3 OOF without bias improves over `bge-m3-B` by **+0.00259** (95% CI **[+0.00033, +0.00487]**), over Wave 2 no-bias by **+0.00681** (95% CI **[+0.00296, +0.01063]**), and over `linear` by **+0.07448** (95% CI **[+0.06701, +0.08204]**). On the 5,700-text near-duplicate-filtered development slice, earlier linear, lexical, and lexical-style scores are **0.89738**, **0.94293**, and **0.94749** (+0.05011 over linear, 95% CI **[+0.04262, +0.05764]**), and `lexical-context` reaches **0.95498**.

| Remaining comparison | Result field |
| --- | --- |
| Neural ablations | [TBD] XLM-R class-only versus edit, BGE-M3 and mDeBERTa length sweeps, Qwen class-only/edit/multiscale/order/shuffled order, second seed, truncation, throughput, and paired intervals. |
| Frozen blind | [TBD] One-time Macro-F1 and 95% CI, best-single comparison, per-language and robustness slices. |
| Official Phase 1 | [TBD] Evaluated file size in texts and diagnostic Macro-F1. |
| Official Phase 2 | [TBD] Final Macro-F1, rank, number of ranked teams, and gap to the leader. |

## 5. Error Analysis

On 960 Chinese development texts, Macro-F1 rises from **0.81562** (`linear`) and **0.92909** (`lexical-context`) to **0.96136** (`mdeberta-B`) and **0.96047** (Wave 2 OOF bias). Across all 5,757 development documents, Wave 2 reduces total errors to **188 (3.27%)**, with LGT F1 reaching **0.99426** (only 22 errors involve LGT). The remaining **166 errors (88.3%)** lie strictly on the `HWT ↔ HLT` boundary (`72 HWT→HLT`, `94 HLT→HWT`, zero identical pairs). Of those 166 boundary errors, **93 (56.0%)** exceed 2,200 characters (~512 tokens, exceeding `mdeberta-B`'s window); German (`de`, 0.95193 Macro-F1 vs 0.970–0.975 for `ar/en/fr/pt`) shows the sharpest truncation effect, with a median error length of **3,241 characters** and **27/46** errors in the long quartile. Furthermore, **59/100** HLT misses occur in the bottom edit-distance quartile (`≤0.02447`, including **38** ultra-light edits `≤0.01`), where light-HLT recall reaches **0.87284** (bias) / **0.89224** (no bias) vs **0.70905** for `linear`.

With fixed weights, applying NFKC, list-prefix removal, and whitespace collapse leaves `mdeberta-B` virtually invariant (**0.96206 → 0.96188**, only **2** label flips = 0.035%), Wave 2 no-bias at **0.96554 → 0.96554** (**4** flips = 0.069%), and Wave 2 bias at **0.96735 → 0.96616** (**17** flips = 0.295%), compared with 133 flips for `lexical-style` (**0.94801 → 0.93961**) and 108 flips for `linear` (**0.89786 → 0.89136**). [TBD] Wave 3 (`bge-m3-B` 1,536 + `qwen3-B`) and final frozen blind analysis.

## Limitations

Development differences reflect one training seed and selection on the same development population. The near-duplicate filter covers one lexical similarity criterion and can miss semantic reuse. Language proxies and unknown domains and generators limit attribution. Russian and Spanish performance remains unmeasured, and edit-distance quartiles vary in meaning across scripts. Formatting sensitivity and residual confusions limit use for individual authorship judgments.

## Responsible NLP Research Checklist Notes

- **Data and intended use.** Use the official v1 data and permitted train-derived augmentation. Document dataset terms, transformation provenance, quality checks, and conditions for release. Avoid reproducing identifying source passages. No participant study was used for the current experiments.
- **Evaluation and risks.** Record grouped splits, language supports, uncertainty, format perturbations and classwise errors. Treat model predictions as benchmark classifications. False positives can harm authors whose language, genre, or editing practices are underrepresented.
- **Reproducibility and reporting.** [TBD] Anonymous artifact link, pinned revisions and hashes, training and inference commands, compute and run times, audit procedures, and any AI-assistance disclosure required by the venue. Use double-anonymous ACL review format for the paper and linked materials. [Workshop CFP](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/call-for-papers) · [Responsible NLP Research Checklist](https://aclrollingreview.org/responsibleNLPresearch/)

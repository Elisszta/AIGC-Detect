# Full-Document Evidence for Multilingual Human, Generated, and LLM-Refined Text Detection

*Anonymous submission · AIGCTrustDetect Track 1*

<!-- ACL review layout, four content pages. Page 1 abstract, introduction and data. Page 2 architecture. Page 3 experiments. Page 4 error analysis, limitations and ethics. References follow the content pages. -->

## Abstract

Distinguishing LLM-refined writing from fully human or generated text requires evidence about edits that may leave the original document largely intact. We study full-document lexical and stylometric features and a multilingual encoder on the official AIGCTrustDetect Track 1 data. A lexical–stylometric mixture reaches **0.94801** development Macro-F1. Source-cluster out-of-fold calibration with XLM-R raises this to **0.95256** (paired gain **+0.00455**, 95% CI **[+0.00191, +0.00749]**). A stricter near-duplicate audit leaves 5,700 development texts, on which the mixture scores **0.94749**. Russian and Spanish are effectively unrepresented in the audited development data. [TBD] Final system and independent results.

## 1. Introduction

The shared task distinguishes three writing processes. HWT is human-written, LGT is fully LLM-generated, and HLT is human-written and then LLM-refined. HLT can retain the source's terminology, layout, and voice. We compare features from the entire document with contextual representations, and use training triplets to test whether paired edits can supervise a detector that sees a single document at inference. [Shared-task definition and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

## 2. Task and Data Audit

Official v1 contains **19,200 groups / 57,600 texts**, one per class per group, with no empty text fields. The release asset is **183,953,491 bytes**, SHA-256 `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b`. The source-cluster split has **15,362 / 1,919 / 1,919** train, development, and locked blind groups (**46,086 / 5,757 / 5,757** texts), respectively. The task targets Arabic, Chinese, English, French, German, Portuguese, Russian, and Spanish. We infer language buckets from the human original because the release supplies group IDs and texts without language labels. [Official v1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1)

The train and development partitions have disjoint manifest clusters and no shared normalized exact-text hashes. An exact join at Unicode character 5-gram Jaccard ≥0.85 finds **232** train–dev pairs. Following within-dev links and manifest clusters, we exclude **19 groups / 57 texts** for the filtered development diagnostic. The original training population remains fixed.

The Russian proxy has one dev group, a Portuguese triplet with Cyrillic quoted material. There is no Cyrillic-dominant dev document. Spanish has zero manifest dev groups. All 12 texts in its train proxy were independently identified as French. Manual review of the eight dev texts flagged by a second identifier yielded no clear Spanish-dominant example. [TBD] Target-language support and train-derived translation stress tests.

## 3. System Architecture

**Full-document branch.** Multinomial logistic regression uses case-preserving character 2–6-grams and lowercase Unicode word 1–2-grams. We fit document-frequency filtering and TF-IDF on train. A histogram gradient-boosting model uses 110 stylometric features, including length, script and punctuation counts, entropy, and document structure. Lexical-style mixes their class probabilities at **0.65 / 0.35**.

**Contextual branch.** The current neural baseline, xlm-A, fine-tunes XLM-R-base on four windows of up to 96 tokens. Long-input candidates are BGE-M3 with LoRA at 512–2,048 tokens, mDeBERTa-v3-base as a 384–512-token comparison, and the Qwen3.5-4B-Base text backbone with NF4 and LoRA at 384–1,536 tokens. We plan matched visible-token comparisons of contiguous and head–tail inputs, with gradient checkpointing for longer runs. [XLM-R](https://aclanthology.org/2020.acl-main.747/) · [BGE-M3](https://arxiv.org/abs/2402.03216) · [mDeBERTa-v3](https://huggingface.co/microsoft/mdeberta-v3-base) · [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base) · [QLoRA](https://arxiv.org/abs/2305.14314)

**Training-only edit supervision.** An auxiliary regression head supplements three-way cross-entropy. Targets are 0 for HWT, 1 for LGT, and one minus weighted cosine similarity between the HLT and its paired human original for HLT. The multiscale variant weights normalized character n-gram count cosines by order for \(n=1,\ldots,7\), renormalizing over orders available in both texts. Identical normalized HWT/HLT pairs are masked for the auxiliary loss. A second ablation adds fragment-pair order targets derived from source anchors and compares real and shuffled targets under matched budgets. Prediction consumes only the input document.

**Source-cluster calibration.** Five folds partition the development source clusters. For each held-out fold we fit component temperatures and nonnegative weights summing to one on the other four folds, minimizing multiclass log loss. We mix the calibrated probabilities and score each document once. [TBD] Final calibration population, member weights, and freeze specification.

## 4. Experimental Setup and Current Development Ablations

The development set has 1,887 source clusters. Training seed is 41. XLM-R uses one epoch and an effective batch of eight documents. Macro-F1 averages the three class F1 scores. Full-dev comparisons use 1,000 paired source-cluster bootstrap draws. The filtered lexical diagnostic uses 20,000.

| System | Dev Macro-F1 | HLT F1 |
| --- | ---: | ---: |
| Character TF-IDF linear | 0.89786 | 0.85112 |
| XLM-R-base, classification only | 0.92357 | 0.89284 |
| Full-document lexical | 0.94350 | 0.92021 |
| Lexical-style | 0.94801 | 0.92438 |
| Lexical-style + xlm-A, equal weights | 0.94430 | 0.92103 |
| Lexical-style + xlm-A, calibrated OOF | **0.95256** | **0.93132** |

On filtered development, the linear, lexical, and lexical-style scores are **0.89738**, **0.94293**, and **0.94749**. The last improves on linear by **+0.05011** (95% CI **[+0.04262, +0.05764]**). Its gain over lexical alone is **+0.00456** (95% CI **[−0.00017, +0.00920]**). Adding linear to the OOF blend yields 0.95290, a gain of +0.00034 over two members (95% CI [−0.00088, +0.00173]).

| Remaining comparison | Result field |
| --- | --- |
| Neural ablations | [TBD] XLM-R class-only versus edit, BGE-M3 and mDeBERTa length sweeps, Qwen class-only/edit/multiscale/order/shuffled order, second seed, truncation, throughput, and paired intervals. |
| Frozen blind | [TBD] One-time Macro-F1 and 95% CI, best-single comparison, per-language and robustness slices. |
| Official Phase 1 | [TBD] Evaluated file size in texts and diagnostic Macro-F1. |
| Official Phase 2 | [TBD] Final Macro-F1, rank, number of ranked teams, and gap to the leader. |

## 5. Error Analysis

On 960 Chinese development texts, Macro-F1 is **0.81562** for linear, **0.90807** for lexical-style, and **0.92376** for the calibrated blend. Many HLT errors preserve distinctive document structure. Overall HLT→HWT errors fall from **264** (linear) to **130** (lexical-style) to **124** (blend). HLT→LGT falls from **100** to **47** to **39**. For the 464 light-HLT examples defined by the bottom training edit-distance quartile, recall rises **0.70905 → 0.80819 → 0.81466**. Only eight Chinese HLT texts fall in this global light quartile, so Chinese and aggregate light-edit scores probe different populations.

With fixed weights, applying NFKC, list-prefix removal, and whitespace collapse reduces full-dev Macro-F1 from **0.89786 to 0.89136** for linear, **0.94350 to 0.94216** for lexical, and **0.94801 to 0.93961** for lexical-style. The style mixture changes 133 decisions. Chinese linear Macro-F1 falls from **0.81562 to 0.77643**. [TBD] Normalized neural and ensemble results.

## Limitations

Development differences reflect one training seed and selection on the same development population. The near-duplicate filter covers one lexical similarity criterion and can miss semantic reuse. Language proxies and unknown domains and generators limit attribution. Russian and Spanish performance remains unmeasured, and edit-distance quartiles vary in meaning across scripts. Formatting sensitivity and residual confusions limit use for individual authorship judgments.

## Responsible NLP Research Checklist Notes

- **Data and intended use.** Use the official v1 data and permitted train-derived augmentation. Document dataset terms, transformation provenance, quality checks, and conditions for release. Avoid reproducing identifying source passages. No participant study was used for the current experiments.
- **Evaluation and risks.** Record grouped splits, language supports, uncertainty, format perturbations and classwise errors. Treat model predictions as benchmark classifications. False positives can harm authors whose language, genre, or editing practices are underrepresented.
- **Reproducibility and reporting.** [TBD] Anonymous artifact link, pinned revisions and hashes, training and inference commands, compute and run times, audit procedures, and any AI-assistance disclosure required by the venue. Use double-anonymous ACL review format for the paper and linked materials. [Workshop CFP](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/call-for-papers) · [Responsible NLP Research Checklist](https://aclrollingreview.org/responsibleNLPresearch/)

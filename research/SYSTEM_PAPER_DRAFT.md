# Detecting Light LLM Edits with Multilingual Model Ensembles

*Anonymous system paper · AIGCTrustDetect Track 1*

<!-- Four-page ACL review plan. Page 1 covers the abstract and Sections 1–2, page 2 Section 3 and the main results table, page 3 the diagnostic analyses, and page 4 Sections 5–6. Submission deadline is 11 January 2027 at 19:59 UTC+8 (10 January, 23:59 AoE). References follow the content pages. -->

## Abstract

A text lightly edited by a language model can retain almost all of its human source. We combine two multilingual causal decoders and a bidirectional encoder for three-way text classification. On 5,757 development texts, the best single model reaches 0.98454 Macro-F1. A fixed three-model blend reaches 0.98628 and scores 0.98541 after formatting normalization. Of 118 ultra-light refinements, the best single model labels 46 as human-written, even though each missed refinement has an edit within the model input. On a translated Russian–Spanish design panel, an equal-weight blend of the smaller decoder and encoder reaches 0.88394. Calibration fitted on original-language development data transfers poorly to that panel, motivating a route with no class offsets.

## 1. Introduction

AIGCTrustDetect Track 1 distinguishes human-written text (HWT), fully LLM-generated text (LGT), and human-written text refined by an LLM (HLT). HLT can preserve the source's voice and structure while changing a few tokens. We use paired human and refined texts during training to supervise edit extent. The detector receives a single document at inference. We evaluate whether architectural diversity reduces errors at the HWT–HLT boundary and whether language-specific blends help when development data have little coverage of the target languages. [Shared-task definition and rules](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

## 2. System Overview

**Backbones.** Q4 is the text backbone of Qwen4-35B-A3B-FP8, a mixture-of-experts decoder with per-layer embeddings offloaded to CPU. Q35 is Qwen3.5-4B-Base, which interleaves Gated DeltaNet linear attention and gated full attention. The Qwen3.5 model family reports coverage of 201 languages and dialects. B is BGE-M3, a bidirectional encoder adapted with BF16 and rank-16 LoRA. All three classifiers use contiguous inputs capped at 1,536 tokens. The two decoders use rank-16 adapters and train for one epoch. B trains for two epochs. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Qwen3.5 model card](https://huggingface.co/Qwen/Qwen3.5-4B-Base) · [BGE-M3](https://arxiv.org/abs/2402.03216)

**Auxiliary heads.** A regression head supplements three-class cross-entropy with edit targets of 0 for HWT and 1 for LGT. For HLT, the target is one minus a weighted cosine similarity of normalized character n-gram count vectors between the refined and source texts, across orders 1–7. The auxiliary loss masks identical normalized pairs. A fragment-order pilot uses a separate head to predict order from source anchors. Its matched comparison with shuffled targets is pending. The reported Q4, Q35 and B runs use multiscale edit supervision.

**Language-aware routing.** The global recipe averages Q4, Q35 and B probabilities at 50:25:25. For recognized Russian or Spanish tags, the candidate route uses Q35 and B at 50:50. Both recipes use unit temperatures and zero class offsets. Missing or unrecognized tags fall back to the global recipe.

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
| 5 | Q4 | 0.98454 | 0.98315 |
| 5 | Q4 + Q35 + B, fixed 50:25:25 | **0.98628** | **0.98541** |
| 5 | Q4 + Q35 + Qwen3-4B + B, OOF with bias | 0.98662 | — |

The fixed three-member blend improves on Q4 by 0.174 percentage points (95% CI [0.017, 0.333]) and scores 0.98614 on the filtered set. These waves change backbone, input layout and fusion, so matched class-only, edit and fragment-order runs are needed to isolate the contribution of each objective.

**Fine edits dominate residual errors.** Q4 makes 89 errors, including 14 HWT→HLT and 73 HLT→HWT. Its LGT F1 is 0.99948. The light-edit slice accounts for 56 misses among 464 examples, including 46 misses among 118 ultra-light examples (edit distance ≤0.01). Comparing each missed HLT with its source places its first changed token at index 822 or earlier, with median index 11. This points to edit recognition within the observed text as a priority for follow-up.

**Formatting resilience.** With model weights fixed, NFKC normalization, list-prefix removal, and whitespace collapse flip 8 Q4 labels, 7 Q35 labels and 5 labels from the three-model blend among 5,757 predictions. BGE-M3 has zero flips. The character TF-IDF baseline has 108.

**Translationese and native transfer.** The Q35+B route reaches 0.88394 pooled Macro-F1 on the translated panel (Spanish 0.87780, Russian approximately 0.88900). Applying Dev-fitted Q4 calibration lowers Russian Macro-F1 by 2.03 pp. Joint Dev fitting of Q4+B weights, temperatures and class offsets lowers pooled panel Macro-F1 by 4.40 pp relative to fixed equal weights. At 10% and 25% ru/es exposure, mixing unit-mass confusion matrices before scoring gives routing gains of 0.304 and 0.758 pp (95% CIs [0.097, 0.512] and [0.242, 1.275] pp). Translation can change the surface cues used to distinguish light editing. A planned leave-one-language-out check uses untranslated Portuguese and Arabic, removing each held-out language in turn from fitting and calibration. These controls test the routing method on unseen original-language text. Native Russian and Spanish remain unmeasured.

**Inference efficiency.** The language route skips Q4 for eligible tags. In a separate saved-probability cascade, accepting Q35 predictions with confidence ≥0.999 and evaluating Q4 on the other 3,327 of 5,757 documents saves 42.2% of Q4 forwards, with zero label changes relative to equal-weight Q4+Q35 on both original and normalized Dev. End-to-end latency and held-out cascade validation are pending.

## 5. Phase 1/2 Official Results

| Phase | Official Macro-F1 | Status |
| --- | --- | --- |
| Phase 1 diagnostic | **PENDING** | Official feedback pending |
| Phase 2 final | **PENDING** | Official score, rank and evaluated team count pending |

## 6. Limitations & Reproducibility

Development estimates condition on one training seed and a population used for model selection. The lexical near-duplicate audit can miss semantic overlap. The translated design panel has shared training parents and cannot establish performance on original Russian or Spanish. Residual false positives among human-written documents limit use for individual authorship judgments.

The anonymous artifact package is **PENDING**. It will pin model and tokenizer revisions, split and tokenizer settings, fit and calibration seeds, and the audit and replay inputs. The freeze record will include weights, routing rules and prediction hashes. We will report latency on a fixed hardware setup and verify that the replay reproduces predictions by document ID. [Responsible NLP Research Checklist](https://aclrollingreview.org/responsibleNLPresearch/)

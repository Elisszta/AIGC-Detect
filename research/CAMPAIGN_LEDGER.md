# AIGCTrustDetect Track 1 campaign ledger

Snapshot: **2026-12-08, Asia/Shanghai**. Internal acceptance index for [TRACK1_GOAL.md](../TRACK1_GOAL.md#最终验收). The best verified single system is **lexical-style, 0.94801 dev Macro-F1**. The two-member calibrated blend scores **0.95256** and is the candidate for a second-seed check. Official results and the one-time frozen blind evaluation are pending.

## Data and split

- Official release `task1-training-v1`, asset `train.json`, **183,953,491 bytes**, **19,200 triplets / 57,600 texts**. Local SHA-256 **`621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b`** matches the release record. All three text fields have zero empty entries. Labels are `0` HWT (human-written), `1` LGT (LLM-generated), and `2` HLT (human-written and LLM-refined). Each group supplies one text per class. [Official v1 release](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) · [Local data](../work/raw/train.json) · [Release check](/tmp/codex-official-check.md)
- Split manifest SHA-256 **`7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934`**, seed **20261207**. Group IDs and manifest source clusters are disjoint across the three partitions. Language counts use a heuristic on the human original and apply to the whole triplet. [Split manifest](../work/split.json) · [Preparation log](../work/prepare.log)

| Partition | Groups | Texts | Manifest source clusters |
| --- | ---: | ---: | ---: |
| Train | 15,362 | 46,086 | 14,958 |
| Development | 1,919 | 5,757 | 1,887 |
| Locked blind | 1,919 | 5,757 | 1,919 |

| Proxy language | ar | de | en | es | fr | pt | ru | zh | unknown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train groups | 2,567 | 2,551 | 2,507 | 4 | 2,548 | 2,597 | 11 | 2,564 | 13 |
| Dev groups | 321 | 319 | 313 | 0 | 319 | 324 | 1 | 320 | 2 |
| Blind groups, manifest counts | 321 | 319 | 313 | 0 | 319 | 324 | 1 | 320 | 2 |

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

- **`check-gpu` PASS** on WSL2, **NVIDIA GeForce RTX 3080 Ti**, 12.0 GiB, CUDA 12.8. The real Qwen3.5-4B-Base NF4/LoRA check ran three optimization steps and resumed from a saved checkpoint. Resume peak **4.90 GiB**, total check runtime **16.4 s**, including base model load. The check used four windows of up to 96 tokens. The raw record is `gpu:~/AIGC-Detect/work/run_live.log`, lines 170–187. Long-context GPU capacity and throughput are pending. [GPU check scope and estimates](/tmp/mac-blend-strategy.md) · [Run instructions](../README.md)
- CPU regression evidence at the latest backbone change comprises 42 passing unit tests and 11 smoke runs, including synthetic checkpoint recovery. Archived local mock prediction files and smoke logs provide an earlier replay reference. [Backbone acceptance](/tmp/codex-long-backbones.md) · [CPU smoke log](../work/locked-smoke.log) · [Mock output](../work/mock-submission.json) · [Reordered mock output](../work/mock-submission-shuffled.json)

## Verified development experiments

The full-dev comparison uses **5,757 texts / 1,887 source clusters**, seed **41**, and the same split fingerprint for every entry. Macro-F1 averages HWT, LGT, and HLT F1. Paired 95% intervals compare each run with **lexical-style** using **1,000 paired source-cluster bootstrap draws**, seed 41. Base classifiers were fitted on train. In the Mac blend study, five dev folds are grouped by source cluster. Temperatures and nonnegative weights minimize multiclass log loss on four folds, and the fifth fold supplies the predictions. The intervals condition on the saved predictions and one training seed. The comparison was used for development selection. [Run comparison](../work/comparison.json) · [Blend study](/tmp/mac-blend-strategy.md) · [Exact stored blend metrics and intervals](/tmp/mac-blend-study-results.json)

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

Adding linear to the two-member calibrated blend yields **+0.00034**, with paired 95% CI **[−0.00088, +0.00173]** against the two-member blend. The two-member blend corrects 40 lexical-style errors and adds 14, improving zh from **0.90807 to 0.92376**. The three-member equal-weight blend gives the highest zh point estimate, **0.93193**. Recheck the two-member blend on another seed before final selection. If selected under the current CLI protocol, refit one calibrator on full dev and record its fingerprint before opening blind. [Blend study and fold fits](/tmp/mac-blend-strategy.md) · [Freeze procedure](../README.md#离线融合与冻结)

### Run artifacts

| Candidate | Configuration and replay evidence |
| --- | --- |
| linear | Seed 41, character 3–5-gram TF-IDF and linear classifier. [Run directory](../work/runs/linear-41-a6a5d950f9ee/) |
| lexical | Seed 41, full-document character 2–6-grams and Unicode word 1–2-grams, TF-IDF and multinomial logistic regression. [Run directory](../work/runs/lexical-41-c3e5b2da7f50/) |
| lexical-style | Seed 41, lexical and 110-feature style gradient boosting, mixed at 0.65 / 0.35 in probability space. [Run directory](../work/runs/lexical-style-41-e7700b22b24d/) · [Local single-model winner](../work/winner.json) |
| xlm-A | `gpu:~/AIGC-Detect/work/runs/xlm-A-41-8322a75febef/` holds `best.pt` and dev artifacts. Seed 41, XLM-R-base revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089`, one epoch, four × 96-token windows, batch 1, accumulation 8, LR 2e-5. Runtime 3,336.09 s, peak 5,568,978,432 bytes. The dev predictions SHA-256 matches the GPU copy. [Config](/tmp/xlmA_config.json) · [Metrics](/tmp/xlmA_metrics.json) · [Runtime](/tmp/xlmA_runtime.json) · [Probabilities](/tmp/xlmA_dev_probs.json) |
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

### Development length, edit, and format slices

Short and long use training character quartiles **≤1,682** and **≥3,108**. Light and heavy use HLT-to-original cosine-distance quartiles **≤0.024470** and **≥0.087150** on normalized character 1–3-gram counts. The edit slices contain HLT only. Format-normalized results use the full dev set and fixed weights after NFKC, removal of recognized list prefixes, and whitespace collapse. The transform changed 1,673 inputs in the audit and does not depend on class labels. [Local run metrics](../work/runs/) · [Lexical audit](/tmp/codex-error-lexical.md) · [Blend slices](/tmp/mac-blend-study-results.json)

| Candidate | Short (1,464) Macro-F1 / HLT recall | Long (1,520) Macro-F1 / HLT recall | Light (464) HLT F1 / recall | Heavy (468) HLT F1 / recall | Normalized Macro-F1 / HLT recall / flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| linear | 0.85896 / 0.79371 | 0.91052 / 0.81432 | 0.82976 / 0.70905 | 0.91415 / 0.84188 | 0.89136 / 0.80042 / 108 |
| xlm-A | 0.94235 / 0.93881 | 0.89638 / 0.84881 | 0.89128 / 0.80388 | 0.97368 / 0.94872 | Pending |
| lexical | 0.92464 / 0.90734 | 0.94570 / 0.86737 | 0.89655 / 0.81250 | 0.96460 / 0.93162 | 0.94216 / 0.89786 / 53 |
| lexical-style | 0.93698 / 0.92483 | 0.94723 / 0.86737 | 0.89392 / 0.80819 | 0.96689 / 0.93590 | 0.93961 / 0.87702 / 133 |
| lexical-style + xlm-A, OOF | 0.94611 / 0.93357 | 0.95008 / 0.87268 | 0.89786 / 0.81466 | 0.97481 / 0.95085 | Pending |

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

On this population, linear → lexical-style raises HLT recall **0.81000 → 0.90684** overall, **0.71150 → 0.80694** for light HLT, and **0.84017 → 0.93521** for heavy HLT. Short and long Macro-F1 improve **0.85845 → 0.93642** and **0.91074 → 0.94688**. Filtered format normalization yields **0.89081** for linear and **0.93900** for lexical-style. The linked audit records clean per-language scores, normalized scores and error transitions. A matched-population xlm-A or blend rerun remains open. [Winner diagnostics](/tmp/codex-lexical-v1/winner.json) · [Format and baseline breakdown](/tmp/codex-lexical-v1/baseline.json)

### Remaining experimental evidence

| Comparison | Status and evidence to record |
| --- | --- |
| XLM-R A/B and BGE-M3 / mDeBERTa / Qwen3.5-4B | **Pending dev ablations.** Record fixed revisions, seed, layout, token budget, edit targets, memory, throughput, checkpoints, dev metrics and paired intervals. Include contiguous versus head/tail and per-language truncation. |
| Edit extent and fragment order | **Pending.** Match backbone, token budget and training steps for class-only, edit extent, edit plus order, and shuffled-order runs. Compare n-gram 1–3 versus multiscale 1–7. Test the order gain against both controls on two seeds. |
| ru/es coverage and augmentation | **Pending.** Review real-language support, use train-derived, parent-cluster-isolated translation stress panels, and record provenance and performance separately. |
| Final system vs best single | **Pending freeze.** Archive the second-seed comparison, filtered blend diagnostics, any format-normalized neural predictions, and the final member/calibrator choice. |

## Official schedule and platform

Status from the **2026-12-08 official check**. The team registration form was submitted per the local record. Organizer-side eligibility and any platform account binding are pending. Both test files remain unpublished. The platform and results entry URL, daily and total attempts, effective-submission selection, packaging rules and official scoring script are unpublished. Codabench is under consideration. Under the proposed scoring protocol, Phase 1 returns diagnostic Macro-F1, Phase 2 scores stay hidden until close, and only Phase 2 counts for the final rank. The proposed `prediction.json` is a UTF-8 array of unchanged IDs and integer labels. [Official check](/tmp/codex-official-check.md) · [Official evaluation](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#evaluation)

| Event | Official window or deadline | Beijing time and status |
| --- | --- | --- |
| Phase 1, `testp1.json` | Tentative 2026-12-18 to 2026-12-23 | Release and phase-switch times and time zones pending |
| Phase 2, `testp2.json` | Tentative 2026-12-23 to 2026-12-25 | Opening time pending. Internal send target 2026-12-24 |
| Final prediction submission | 2026-12-25 23:59 AoE (UTC−12) | **2026-12-26 19:59 CST (UTC+8)** |
| Leaderboard and system-paper call | Tentative 2026-12-30 | Time pending |
| Reproducibility review | Entry, cutoff rank, and deadline pending | Track separately from leaderboard and paper |
| System paper | 2027-01-10 23:59 AoE (UTC−12) | **2027-01-11 19:59 CST (UTC+8)** |

OpenReview paper submission is open under **Shared Task Track → Task 1: Multilingual LLM-Generated Text Detection** with archival and non-archival options. Use double-anonymous ACL review format, four content pages per the system-paper announcement, a Limitations section, and the Responsible NLP checklist. Check the system-paper call for any changes. [Track 1 timeline](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#timeline) · [System-paper page limit](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/blob/main/acl-portal-cfp.md) · [Workshop CFP](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/call-for-papers) · [OpenReview venue](https://openreview.net/group?id=coling-iccl.org/COLING/2027/Workshop/AIGCTrustDetect)

## Budget ledger

| Item | USD | Accounting basis |
| --- | ---: | --- |
| Cumulative eligible spend | **$0.00** | Current campaign total before credits. Local Mac and 3080 Ti time incurred no rental or API charges. |
| Pre-credit campaign cap | **$200.00** | GPU rental, cloud host/storage/transfer and paid API usage combined |
| Applied credits | **$0.00** | No applied credits recorded. The potential Google Cloud $300 credit is unconfirmed. |
| Out of pocket | **$0.00** | Spend less applied credits |
| Remaining headroom | **$200.00** | Cap less pre-credit spend |

Paid usage entries: none recorded. For each billable run, record date, provider, run/artifact ID, GPU/API and associated cloud usage, gross amount, credits applied, net charge, currency/conversion and invoice or usage reference. Sum gross usage and outstanding commitments against the cap before starting another paid run. [Project budget and credit rules](../TRACK1_GOAL.md)

## Final acceptance and delivery slots

| Deliverable | Current status and trigger | Evidence to fill |
| --- | --- | --- |
| Frozen blind evaluation | **Pending final dev selection.** Manifest is locked and the near-duplicate audit covered train/dev only. Freeze preprocessor, layout, calibration and members, and confirm source-cluster integrity before the one-time evaluation. | `work/freeze.json`, `work/blind.json`, timestamp, commit and lock hashes, constituent weight/config and calibration hashes, trained data scope, prediction hash, Macro-F1 and cluster CI, comparison to best single, and per-language/length/light-heavy/format diagnostics. Record any later full-train refit's planned hyperparameters, data scope, and weight hashes separately. |
| Phase 1 prediction and receipt | **Awaiting test release and platform.** Existing mock output is the format replay reference. | Test URL, filename, size/rows and SHA-256, frozen model ID/hash, command, output path and SHA-256, ID/row/order/label validation, timestamp and time zone, platform submission ID and receipt, scoreboard-valid status and feedback score. |
| Phase 2 final prediction and receipt | **Awaiting test release and platform.** Confirm scoring and effective-submission rules at opening. | Same file and model provenance, exact final submitted archive hash, submission time/ID, platform receipt, valid/effective flag and organizer confirmation. |
| Official leaderboard and awards | **Awaiting publication.** Campaign goal is first place on Phase 2 Macro-F1. | Official URL or snapshot, publication time, Phase 2 score, rank, ranked team count, leader score, gap to leader, and award evidence if applicable. |
| Reproducibility bundle and technical report | **Pending freeze, official packaging instructions, and clean-environment replay.** Local checkpoints, lockfile, smoke outputs and audit commands are indexed above. | Bundle location and SHA-256, environment and pinned revisions, data/split manifests, training and inference commands, seeds and observed variation, weight checksums, augmentation/feature provenance, archived copies of the cited `/tmp` evidence, technical report, clean-environment replay log with per-ID and digest agreement, and organizer delivery receipt if requested. |
| OpenReview system paper | **Draft available.** Update at freeze and after official results. | Anonymous four-page ACL review PDF, checklist, archival option and author metadata verified in OpenReview, PDF SHA-256, forum/submission ID, timestamp, receipt and decision. [Draft](SYSTEM_PAPER_DRAFT.md) |
| Final cost reconciliation | **$0.00 recorded so far.** Reconcile when paid usage occurs or at campaign close. | Itemized usage export or invoices, pre-credit subtotal against $200.00 cap, applied credits and net charges. |

For each official phase, track **generated → received → scored valid** separately. Prediction validation covers unique and complete IDs in input order, row count, integer labels 0–2, and allowed fields. Each prediction uses only the current document and any permitted supplied language. Archive any organizer policy updates with their retrieval date. [Final acceptance protocol](../TRACK1_GOAL.md#最终验收) · [Official rules and reproducibility](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1#rules)

# AIGCTrustDetect @ COLING 2027 · Shared Task 1 (Team `elis404`)

Three-way multilingual detection of **Human-Written Text (`0`, HWT)**, **LLM-Generated Text (`1`, LGT)**, and **Human-Written, LLM-Refined Text (`2`, HLT)** across 8 languages (`ar, de, en, es, fr, pt, ru, zh`).

- **Official Task Page & Rules**: [AIGCTrustDetect @ COLING 2027 Track 1](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)
- **Technical Report**: [technical_report.pdf](technical_report.pdf) (same report included in the Phase 2 submission ZIP)
- **Campaign Ledger & Ablations**: [research/CAMPAIGN_LEDGER.md](research/CAMPAIGN_LEDGER.md)

## Official Datasets (Not Redistributed Here)

Download the official datasets directly from the organizers' GitHub Releases (do **not** commit copies into this repository):
- **Training set (`train.json`, 19,200 triplets / 57,600 texts)**: [task1-training-v1](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) (`SHA-256: 621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b`)
- **Phase 1 test set (`testp1.json`, 3,000 texts)**: [task1-phase1-v1](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase1-v1) (`SHA-256: be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79`)
- **Phase 2 test set (`testp2.json`, 1,000 texts)**: [task1-phase2-v1](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) (`SHA-256: 755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139`)

## System Summary & Results

Our submission combines four frozen models trained strictly on the official training split (`46,086` texts from seed-`20261207` source-cluster split) with multiscale character n-gram (orders 1–7) edit-extent auxiliary supervision, contiguous 1,536-token inputs, LoRA rank 16, and seed `41`:

| Member | Pretrained Backbone (Pinned HF Revision) | Schedule / Epochs | Full Dev Macro-F1 (5,757) |
| --- | --- | --- | ---: |
| `A41` | `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`, CPU PLE offload) | Constant LR `1e-4`, 1 epoch | `0.98454` |
| `C41` | `Qwen/Qwen4-35B-A3B-FP8` (`96ea0a85`, CPU PLE offload) | 6% warmup + cosine `1e-4`, 1 epoch | `0.98576` |
| `Q35` | `Qwen/Qwen3.5-4B-Base` (`1001bb4d`, NF4 + LoRA) | Constant LR `1e-4`, 1 epoch | `0.98123` |
| `B` | `BAAI/bge-m3` (`5617a9f6`, BF16 + LoRA) | 6% warmup + cosine `1e-4`, 2 epochs | `0.96975` |
| **Frozen `GA`** | Equal blend `0.25 (A41 + C41 + Q35 + B)`, zero bias, `--eval-batch 1` | Dev / Blind / Phase 1 | **`0.98732` / `0.98801` / `0.9764`** |
| **Phase 2 Primary (`candidate_U_headtail`)** | `GA` + drop `B` on unanimous-thirds `ru/es` (`U`) + 50/50 prefix/suffix on truncated docs | Phase 1 Codabench #18996 | **`0.9790`** (`+0.26 pp` vs `GA`) |

## Quick Setup & Reproduction

### 1. Local Environment & Unit/Smoke Verification (Python 3.11 + `uv`)

```bash
uv sync --locked --python 3.11
uv run --no-sync python -m unittest discover -s tests -v
bash run.sh smoke
```

### 2. Official Data Preparation & Training

```bash
# Downloads official task1-training-v1/train.json, verifies SHA-256, and writes work/split.json
bash run.sh prepare

# Qwen4-35B-A3B-FP8 runs require 1x H100 80GB (Python 3.11, torch==2.15.0+cu132, transformers==5.27.1,
# peft==0.22.0, bitsandbytes==0.51.0, flash-linear-attention==0.6.2, kernels==0.19.3, triton==3.9.0)
python -m track1 run --work work --models qwen4-35b-fp8-B --seeds 41 --tokens 1536 --layout contiguous \
    --epochs 1 --batch 1 --accum 8 --micro-batch 4 --eval-batch 1 --lr 0.0001 \
    --grad-checkpointing --edit-target multiscale                                   # A41
python -m track1 run --work work --models qwen4-35b-fp8-B --seeds 41 --tokens 1536 --layout contiguous \
    --epochs 1 --batch 1 --accum 8 --micro-batch 4 --eval-batch 1 --lr 0.0001 \
    --warmup-ratio 0.06 --lr-schedule cosine --grad-checkpointing --edit-target multiscale  # C41
python -m track1 run --work work --models qwen3.5-4b-B --seeds 41 --tokens 1536 --layout contiguous \
    --epochs 1 --batch 1 --accum 8 --eval-batch 1 --lr 0.0001 --grad-checkpointing --edit-target multiscale  # Q35
python -m track1 run --work work --models bge-m3-B --seeds 41 --tokens 1536 --layout contiguous \
    --epochs 2 --batch 1 --accum 8 --eval-batch 1 --lr 0.0001 \
    --warmup-ratio 0.06 --lr-schedule cosine --grad-checkpointing --edit-target multiscale  # B
```

### 3. Reproducing Phase 2 Predictions (`candidate_U_headtail`)

Inference is strictly single-document independent (`--eval-batch 1`, BF16 autocast, `HF_HUB_OFFLINE=1`, zero test-set adaptation). With `testp2.json` downloaded to `work/official/phase2/testp2.json` and the four frozen member directories under `work/runs/` matching `work/freeze.json`:

```bash
# Step A: Score all 4 frozen members (prefix + conditional 1,536-token suffix crop on truncated docs)
python -m research.stage0_diag_h100 score-members \
    --work work --input work/official/phase2/testp2.json \
    --out-dir work/official/phase2/scores --eval-batch 1

# Step B: Combine deterministically into candidate_U_headtail.json and validate output schema
python -m research.stage0_diag_h100 combine-scores \
    --input work/official/phase2/testp2.json \
    --scores-dir work/official/phase2/scores \
    --freeze work/freeze.json \
    --out-dir work/official/phase2/out

# Step C: Validate final prediction.json against testp2.json IDs, order, and integer labels 0/1/2
uv run --no-sync python -m research.phase_infer_h100 validate-submission \
    --phase phase2 --input work/official/phase2/testp2.json \
    --output work/official/phase2/out/candidate_U_headtail.json --freeze work/freeze.json
```

---

## 中文详细操作说明

用一篇成文判断作者角色。输出 `0` 为人工原创，`1` 为模型生成，`2` 为人工写作后经模型润色。项目面向 COLING 2027 的八语三分类任务。[官方任务书](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1)

## 在 RTX 3080 Ti 上启动

先在 Mac 按[目标书中的 GPU 连接与 GitHub 同步](TRACK1_GOAL.md#gpu-连接与-github-同步)将私有仓库的 `main` 同步到训练机。该流程会创建或更新 `/home/default/AIGC-Detect`。进入 GPU：

```bash
ssh -t default@10.77.11.2
```

SSH 登录后已在 **WSL2 / Ubuntu**。在远端执行：

```bash
export PATH="/usr/lib/wsl/lib:$HOME/.local/bin:$PATH"
cd ~/AIGC-Detect
bash run.sh
```

锁文件使用 Python 3.11 和 Linux x86-64 的 CUDA 12.8 PyTorch 构建。首次启动需要访问官方数据 Release、PyPI 与 Hugging Face。脚本处理 Python、uv 和依赖，模型从固定版本下载到 Hugging Face 缓存。依赖、底座、检查点和优化器状态建议预留约 40 GiB 磁盘。

默认先下载并校验官方训练集，按来源簇划分并产出字符基线。随后用正式 Qwen 底座做三个优化步，实测 NF4、LoRA、保存与恢复，打印 GPU、显存峰值及用时。通过后继续训练 XLM-R 和 Qwen。每完成一个候选便更新开发成绩和当前可用模型。首次默认每个配置训练一轮，每篇取四窗，每窗至多 96 token，单批一篇、有效批量八篇；Qwen 运行两个种子。真实速度以该卡日志为准。

中断后执行 `bash run.sh run`。它复用完整实验，未完成的神经训练从每 100 个优化步或每轮末的完整检查点恢复。改变训练预算会建立不同配置。若要先取得字符基线，可先运行 `bash run.sh run --models linear`。只测 GPU 用 `bash run.sh check-gpu`。正式训练不会申请云资源或调用付费 API。

## 候选与模型选择

| 命令中的模型名 | 训练方法 |
|---|---|
| `linear` | 固定哈希空间的字符 3–5 元 TF-IDF 和线性分类器 |
| `lexical` | 整篇字符 2–6 元和词 1–2 元 TF-IDF，多项逻辑回归 |
| `lexical-style` | 将上述词法概率与 110 项文体特征的梯度提升树概率按 0.65 和 0.35 加权 |
| `lexical-context` | 在上述词法通道合入字符 1 元和词 3 元。用训练集内按来源簇生成的折外预测，校准 LinearSVC，再按篇长和文字系统比例融合 LR（C=64）、SVC 和 253 项文体特征的梯度提升树 |
| `xlm-A`、`xlm-B` | XLM-R-base 全参数微调，比较三分类与增加编辑幅度监督 |
| `xlm-large-A`、`xlm-large-B` | 可选的 XLM-R-large 全参数微调，分别使用 A、B 的监督目标 |
| `qwen-A` | Qwen3.5-4B-Base 文本主干，NF4 + LoRA，直接三分类 |
| `qwen-B` | 同一模型，辅助预测成文相对人工原稿的编辑幅度 |
| `qwen-C` | 在 B 上增加片段对顺序监督。由成文中可定位的锚点，在人工原稿中确定两个窗口的先后 |
| `qwen-D` | C 的负对照。在类别、推定语种、锚点覆盖率和片段位置相同的训练记录中打乱有效顺序标签 |

运行 `bash run.sh run --models lexical lexical-style` 可在 CPU 上训练这两个可选候选。它们使用 `--seeds` 的首个种子（默认 41），从训练折估计文档频率和 IDF。

训练折内使用原稿构造辅助标签。正式预测只读当前记录的 `text`；`id` 原样传递。零锚点与顺序不确定的片段对跳过辅助损失。默认布局在成文的四等分区间取窗。开发集按三类 Macro-F1 选单模型。每个入选的 C 目录都须以自己的开发预测胜过同配置、同种子的 B 和 D。若同一对照有多个目录，使用开发分数最高者。完整配对至少覆盖两个不同种子，每个完整配对的种子都须有胜出的 C。D 只做负对照，融合和冻结入口均会拒绝它。配对区间按来源簇重采样。语言字段来自训练原稿的启发式分桶，用来诊断，无法判定时列入 unknown。

`work/split.json` 记录数据哈希、分组、语种和来源簇。`work/runs/` 保存各候选的配置、最佳权重、逐条开发概率、混淆矩阵与逐语种分数。`work/comparison.json` 的 `runs` 保存当前预算的对照，`global_runs` 列出同一切分下所有已验证的实验。`work/winner.json` 指向跨 study 的最优入选单模型。修改 `--save-steps` 会建立独立的神经训练配置。具体研究依据见[方法调研和先导实验](research/TRACK1_METHODS.md)。

### 训练参数与评估口径

`--tokens` 包含特殊 token。`--layout windows`（默认）按每窗上限取四窗。`contiguous` 在单条序列中取开头，`head_tail` 在单条序列中拼接首尾，短文本完整保留。例如以下命令用 384 token 的首尾输入比较 XLM-R-large 的编辑监督配置。

```bash
bash run.sh run --models xlm-large-B --layout head_tail --tokens 384 --lr 0.00002 --warmup-ratio 0.1 --lr-schedule cosine
```

默认使用恒定学习率和零预热。Qwen 的 `--lora-rank` 默认 16，alpha 为秩的两倍。`--lora-targets extended` 在原有目标上增加 `in_proj_a`、`in_proj_b`、`in_proj_z`。

开发与盲评报告列出八语及 unknown 的篇数、三类 Macro-F1、HLT 篇数与召回，以及 HWT→HLT、HLT→HWT、HLT→LGT 的误判数。`n=0` 或 `hlt_n=0` 表示相应指标缺少样本，沿用零分母记零的口径。短文和长文采用训练折全体文本字符数的第 25、75 百分位；轻、重润色采用训练折 HLT 对原稿的字符 1–3 元组余弦距离（与编辑辅助头共用，按有效阶数取均值）的相应分位数。切片含边界值。开发报告列出相对可用线性基线及最优入选单模型的 Macro-F1 差值。区间使用相同的 1,000 次来源簇有放回抽样，种子为 41。盲评另报总体 Macro-F1 的 95% 区间。

格式诊断对整份评测集应用 Unicode NFKC，去掉行首 Markdown 列表标记，再将连续空白合并成单个空格。报告的 `slices.format_normalized` 保存变换后的 Macro-F1 和相对原文的标签翻转率。开发集的逐条结果保存在 `dev_format_predictions.json`；折外融合沿用原文各折的温度和权重。旧 run 缺少这份预测时，离线融合使用本机已缓存的权重补算。

### 离线融合与冻结

以下示例中的两个目录请替换为已完成的 run。融合读取现有开发概率，按 ID 对齐。等权平均与校准方案在同一开发集比较。校准默认按来源簇分五折（簇数较少时使用实际簇数），每折只用其余簇拟合每个模型的温度和非负混合权重，目标为多类对数损失。输出包含折分配、逐 ID 折外概率、两种方法的分数，以及相对最强成员和全局入选单模型的配对区间。折外 Macro-F1 较高的校准方案用全开发集重拟合后冻结；平局选择等权平均。

```bash
bash run.sh ensemble --run-dirs work/runs/RUN_A work/runs/RUN_B --output work/ensemble.json
bash run.sh freeze --ensemble work/ensemble.json
bash run.sh blind
bash run.sh predict --input /path/to/test.json --output work/submission.json
```

冻结特定单模型可执行 `bash run.sh freeze --run-dir work/runs/RUN_A`。`blind` 也接受相同的选择参数。冻结记录保存代码、依赖锁、切分、模型和分词器版本、权重哈希及推理设置。冻结时一并锁定用于计算差值的各个对照 run、开发预测与权重指纹。重复盲评会核验原始训练文件、切分、来源簇归属、模型及对照指纹。旧格式盲评缓存保留其首次评测的指标和指纹。

## 已验证的本地成绩

2026 年 12 月 7 日，官方 v1 全量校验通过。来源簇切分得到训练 15,362 组、开发 1,919 组、盲评 1,919 组。字符基线在 5,757 篇开发文本上取得 Macro-F1 **0.89786**。人工原创、模型生成、人工后经模型润色的 F1 分别为 **0.88253、0.95994、0.85112**。1,919 篇润色稿中，264 篇被判成人工原创，100 篇被判成模型生成。默认切分和种子可复现这行基线。正式盲评留到模型选定以后。

开发集俄语代理仅命中 1 组，西语代理为 0 组。官方训练记录没有真实语种标签。八语泛化、3080 Ti 的 NF4 吞吐和比赛排名需各自验证。

## 盲评和正式预测

模型与配置定稿后运行一次盲评。它先将权重和配置指纹写入 `work/freeze.json`，再生成 `work/blind.json`。同一目录再次执行会复用结果。正式预测优先使用这份冻结记录；冻结前可用当前开发优胜模型演练格式。

```bash
bash run.sh blind
bash run.sh predict --input /path/to/test.json --output work/submission.json
```

输入为含 `id`、`text` 及可选 `lang` 的 JSON 数组。输出仅含 `id` 和整数 `label`，保留输入次序并检查 ID 唯一性。提交文件、数据、权重和日志保存在本地 `work/`。正式提交入口开放后由 Goal 核对最新字段与评测要求。

## 在没有 GPU 的机器上验证

```bash
bash run.sh smoke
uv run --no-sync python -m unittest discover -s tests -v
```

smoke 在临时目录构造小型多模态 Qwen3.5 检查点和 XLM-R 检查点，走正式代码的文本权重加载、LoRA、训练、保存、选型及推理路径。它比较逐条/乱序预测，核对中断恢复和连续训练结果。CPU 使用浮点权重，WSL 的 `check-gpu` 专门验收正式 4-bit 权重。核对或预下载官方数据可运行 `bash run.sh prepare`。

## 用 Goal 接管比赛

可在 Mac 项目目录启动 Goal，也可同步后在 GPU 工作树启动。Agent 从仓库和现有产物恢复，先执行硬件验收，再按赛程推进。GPU 租用、配套云资源和 API 的合计上限为 **200 USD**，按赠金抵扣前的用量累计。

```text
/goal 以当前仓库 TRACK1_GOAL.md 为完整执行目标，按目标书核对 GitHub main 与 GPU 工作树的提交，在指定 WSL2 主机的 RTX 3080 Ti 上运行 README.md 中的训练入口。先核对已有产物并运行缺失的验收和实验，再以开发结果驱动选型。自主跟进 Track 1 两阶段提交、成绩、复现包和系统论文，记录回执与实际名次；GPU 租用、云配套和 API 合计用量上限 200 USD。
```

完整目标、赛程和最终交付条件见[比赛执行目标](TRACK1_GOAL.md)。

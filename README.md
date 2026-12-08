# AIGCTrustDetect · Track 1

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
| `xlm-A`、`xlm-B` | XLM-R-base 全参数微调，比较三分类与增加编辑幅度监督 |
| `qwen-A` | Qwen3.5-4B-Base 文本主干，NF4 + LoRA，直接三分类 |
| `qwen-B` | 同一模型，辅助预测成文相对人工原稿的编辑幅度 |
| `qwen-C` | 在 B 上增加片段对顺序监督。由成文中可定位的锚点，在人工原稿中确定两个窗口的先后 |
| `qwen-D` | C 的负对照。在类别、推定语种、锚点覆盖率和片段位置相同的训练记录中打乱有效顺序标签 |

训练折内使用原稿构造辅助标签。正式预测只读当前记录的 `text`；`id` 原样传递。零锚点与顺序不确定的片段对跳过辅助损失。所有神经模型按同一规则在成文的四等分区间取窗。开发集按三类 Macro-F1 选单模型。C 需要至少两个种子均胜过同预算的 B 和 D 才参与候选；D 始终只做对照。配对区间按来源簇重采样。语言字段来自训练原稿的启发式分桶，用来诊断，无法判定时列入 unknown。

`work/split.json` 记录数据哈希、分组、语种和来源簇。`work/runs/` 保存各候选的配置、最佳权重、逐条开发概率、混淆矩阵与逐语种分数。`work/comparison.json` 保存同预算的对照结果，`work/winner.json` 指向当前入选模型。具体研究依据见[方法调研和先导实验](research/TRACK1_METHODS.md)。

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

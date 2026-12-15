# Research Plan：AR 草稿 + 双向潜空间并行精炼

> 状态：2026-11-14，pilot v1 和 v2 已完成，结果见 [PILOT_RESULTS.md](PILOT_RESULTS.md)。refiner 目前低于草稿 2 BLEU，待 v3 诊断
> 2026-12-05：v3 把 refiner 的输入从 drafter hidden states 改为草稿 token，rewriter 同步修改，见 [docs/v3_token_input_zh.md](docs/v3_token_input_zh.md)。下面 §3.3 描述的是 v1/v2 的 hidden 版本，现在作为消融保留
> 相关文件：原始 proposal 见 [docs/proposal.md](docs/proposal.md)；文献与可行性报告见 [docs/literature_review_zh.md](docs/literature_review_zh.md)；代码在 [src/](src/)

---

## 1. 研究问题

**核心问题：** 训练预算和推理预算都固定时，下面两种用法哪个更划算？

- 用一个小 AR 模型快速写出完整草稿，再用一个双向 refiner 在连续潜空间里迭代修改；
- 把同样的算力直接花在一个更强的 AR 模型上。

**子问题：**

| 编号 | 问题 | 由哪组对照回答 |
|---|---|---|
| RQ1 | 在匹配的推理 FLOPs 和延迟下，draft+refine 能否超过更强的 AR？ | refiner vs strong AR / DESD AR |
| RQ2 | 如果有增益，有多少来自"能看到草稿右侧的内容"？ | bidirectional vs causal-attention refiner |
| RQ3 | 草稿作为初始化有多重要？ | refiner vs no-draft refiner |
| RQ4 | 多轮迭代本身有没有价值，还是只是"更深"？ | 2 层共享 × K 轮 vs 2K 层不共享 × 1 轮（FLOPs 相同） |
| RQ5 | refiner 修好了什么、改坏了什么？和草稿质量有什么关系？ | repair/damage 率、编辑类型、按草稿质量分层 |

**贡献定位（来自文献调研）：** 每个零件都有前例，包括 Lee et al. 2020、Deliberation Networks、Align-Refine（ASR）、Speculative Correction 2026、Geiping et al. 2025。本项目的贡献是**受控的算力分配研究**，不是新架构。

---

## 2. 假设与先验预期

下表的预期都来自文献调研。实验完成后逐条标记"支持 / 不支持"。

| 编号 | 假设 | 文献给出的预期 | 证伪条件 |
|---|---|---|---|
| H1 | refiner 明显优于它所读取的弱 drafter | **大概率成立**：APE 在弱 MT 上收益大；LevT 的半数据 APE 实验提升 +2.1 BLEU | 所有 K 的 BLEU 提升都 < 0.5，或 bootstrap CI 跨 0 |
| H2 | 在匹配推理 FLOPs 下，draft+refine ≥ strong AR | **大概率不成立**：一轮精炼约等于一次完整的 AR 解码；查到的 NAT 都没超过 teacher | 存在某个 K，FLOPs ≤ strong 且 BLEU ≥ strong |
| H3 | 在 batch=1 的延迟下，draft+refine 有 Pareto 优势 | **不确定，这是唯一现实的胜机** | 质量–延迟曲线全部落在 strong / DESD 曲线下方 |
| H4 | 在 batch=64 的吞吐下，draft+refine 不占优 | **大概率成立**（Kasai et al. 2021） | — |
| H5 | 双向比 causal 高约 0.5–1.5 BLEU | Xia et al. 2017：超出深度贡献的部分约 +1.27 | 差距 < 0.3 或 CI 跨 0 |
| H6 | no-draft 远差于有草稿 | Speculative Correction 的全 mask 消融 | — |
| H7 | 质量随 K 单调上升后饱和，K=16（超出训练范围）不崩 | 有 input injection 时，looped 模型通常饱和而不发散 | K=8 明显差于 K=4，或 K=16 崩溃 |
| H8 | 在相同 FLOPs 下，不共享的深层模型 ≥ 共享多轮 | MoR 和 Saunshi et al. 2025 都显示纯循环在 perplexity 类任务上偏弱 | 共享版本显著更好（这本身就是一个有趣的结果） |
| H9 | 被修改的句子中约 20–35% 会变差 | WMT APE 2020/2022 | — |

---

## 3. 系统设计

### 3.1 数据

- **数据集：** IWSLT14 De→En。切分方式与 fairseq 的 `prepare-iwslt14.sh` 相同：train 中每第 23 行作为 valid；test 由 dev2010、TEDX.dev2012、tst2010、tst2011、tst2012 合并而成。
- **与 fairseq 的差异（P0 修改）：** **不做 lowercase，也不做 Moses tokenize**，全部在 cased、detokenized 的自然文本上评测，这样 COMET 和 SacreBLEU 才有意义。代价是数字不能和大多数已发表的 IWSLT14 结果直接比较，报告中要注明这一点。
- **清洗：** 1–175 个空格分词，长度比 ≤ 1.5；训练时再过滤掉 BPE 长度超过 256 的句子。
- **规模：** train 159,199 / valid 7,236 / test 6,750。
- **分词：** joint SentencePiece BPE，10k 词表，只在 train 上训练。
- **Cross-fitting：** train 用固定种子随机分成 fold A 和 fold B 两半。

实现见 [src/prep_data.py](src/prep_data.py)。

### 3.2 模型

| 组件 | 配置（pilot） | 训练数据 | 步数 |
|---|---|---|---|
| Fold drafter A / B（弱） | enc-dec，d=256，3-3 层，FFN 1024，4 头，dropout 0.3 | fold A / fold B（各一半） | 20k |
| Strong AR | d=512，6-6 层，FFN 1024，4 头（约等于 `transformer_iwslt_de_en`） | 全部 train | 40k |
| Refiner（主模型） | d=512，2 层共享块 × K 轮，加 2 层源端适配层 | cross-fit 草稿 | 30k |

AR 模型的通用训练设置：pre-LN、sinusoidal 位置编码、embedding 绑定、Adam(0.9, 0.98)、inverse-sqrt 学习率（warmup 4000）、label smoothing 0.1、每 batch 8192 tokens、bf16。

### 3.3 Refiner 细节

见 [src/model.py](src/model.py) 中的 `Refiner`。

1. **草稿状态。** 把草稿 teacher-force 喂进冻结的 drafter，取**发出第 j 个草稿 token 的那个末层 decoder state** h_j。它既含有该位置 drafter 的预测，也含有它的不确定性。
2. **初始化。** z₀ = W_fold · h_j + pos_j。每个 drafter 有自己的投影矩阵 W_fold，因为两个 fold drafter 的 hidden space 不同。草稿 EOS 之后的 slack 位置用一个可学习的 blank 向量。
3. **画布。** 长度 C = 草稿长度 + max(3, ⌈0.15·草稿长度⌉)，左对齐。超出 C 的参考译文会被截断，截断率要记录。
4. **源端。** drafter 的 encoder 输出（冻结）经投影后，过 2 层可训练的双向层，作为 cross-attention 的 memory。
5. **每一轮：** z ← Blocks(Linear([z ; z₀]))。每轮都**重新注入 z₀（input injection）**，这是 P0 修改。Blocks 在各轮之间共享权重，self-attention 是双向的，另有 cross-attention 读取源端。
6. **轮间没有离散反馈。** 只有最后一轮经过 LN 和输出头，逐位置 argmax，在第一个 EOS 处截断。
7. **训练。** 每个 batch 随机采样 K ∈ {1, 2, 4, 8}，只在最后一轮的读出上计算 CE（label smoothing 0.1），并穿过所有轮反向传播。每个 batch 只含一个 fold 的草稿。
8. **推理。** 测试时一律使用 drafter A 的草稿。drafter A 的训练集里没有 fold B，所以它写 fold B 时的误差分布和写 test 时一致。另外评测 K=16 来检验外推能力。

### 3.4 对照组

| 名称 | 与主模型的唯一差异 | 回答的问题 |
|---|---|---|
| `ref_bi` | —（主模型） | — |
| `ref_causal` | 画布上的 self-attention 加 causal mask | RQ2：右侧上下文 |
| `ref_nodraft` | z₀ 全部用 blank 向量，不读草稿（画布长度仍取自草稿） | RQ3：初始化 |
| `ref_unshared8` | 8 层不共享，只跑 1 轮；FLOPs 等于 `ref_bi` 跑 K=4 | RQ4：迭代 vs 深度 |
| `drafter_greedy/beam5` | 弱 drafter 本身 | 下界 |
| `strong_greedy/beam5` | 6-6 的强 AR | RQ1 |
| *DESD 12-1 AR*（下一轮加入） | 12 层 encoder、1 层 decoder | RQ1：最强的延迟基线 |
| `rw_tok`（v3） | AR rewriter：联合 encoder 读取 [源句; 草稿 token]，AR decoder 生成 | 草稿信息的 AR 用法；和 token refiner 读同样的输入 |

---

## 4. 评测协议

### 4.1 质量

- **指标：** SacreBLEU（默认 13a 分词，cased）和 chrF，都在 detokenized 的文本上计算。COMET 使用 `Unbabel/wmt22-comet-da`，在下一轮加入，需要另外装环境并缓存模型。
- **显著性：** 用 BLEU 的逐句充分统计量做 1000 次 paired bootstrap，给出 95% CI。主要比较有：
  - refiner(K) vs drafter；
  - refiner(K) vs strong greedy；
  - bi vs causal（每个 K）。
- **种子：** pilot 只用 1 个种子。正式实验中，主 refiner、causal 对照和 strong AR 各跑 3 个种子。

### 4.2 行为分析

- **copy rate：** 输出与草稿完全相同的比例。用来检测 refiner 是否塌缩成照抄。
- **repair / damage 率：** 句级 chrF 相对草稿上升或下降超过 5 分的比例。
- **编辑构成：** 用词级 Levenshtein 回溯统计替换、插入、删除各占多少，分两种：
  - 草稿 → 参考译文：草稿的错误里插入/删除占多少，**用来决定画布方案**；
  - 草稿 → refiner 输出：refiner 实际做了哪些编辑。
- **随 K 的变化：** 验证集 NLL 和 BLEU 随 K（1/2/4/8/16）的曲线，作为 go/no-go 的依据。
- **分层分析（正式实验加入）：** 按草稿的句级 chrF 分成五档，看各档的增益。
- **Probe（正式实验加入，可裁剪）：** 冻结各轮的中间状态，训练线性读出层，跟踪质量随轮数的变化。

### 4.3 算力与延迟

- **推理 FLOPs：** 用 `torch.utils.flop_counter.FlopCounterMode` 在 64 句上统计矩阵乘法，换算成每句的平均值，并与 Kaplan 的 2N 估算交叉核对。注意 FlopCounter 不区分 causal mask，也不计 softmax 和 LN。
- **延迟：** 同一张 H200、bf16，batch=1 测前 128 句，batch=64 测前 512 句，先预热 3 个 batch，用 `cuda.synchronize` 计时。refine 流水线的计时包括：
  - drafter 贪心解码；
  - 重新跑一遍 drafter 以取得 hidden states（cache rebuilding）；
  - 源端适配层；
  - K 轮精炼；
  - 输出头。
- **训练 FLOPs（正式实验）：** 统计所有模型，包括两个 fold drafter、为训练集生成草稿的开销，以及展开后的 refiner 训练（平均 K = 3.75）。
- **约束：** 不用任何评测模型去挑选或重排输出。

---

## 5. 先导实验（正在运行）

**目的：** 第 2 周的 go/no-go 判断：验证管线正确，测量各组的大致数量级，测量草稿错误中插入/删除的占比。

| 作业 | Slurm ID | 依赖 | 状态（11-11） |
|---|---|---|---|
| drafterA | 22784757 | — | RUNNING |
| drafterB | 22784759 | — | RUNNING |
| strong | 22784761 | — | PENDING |
| drafts | 22784763 | dA, dB | 等待依赖 |
| ref_bi / ref_causal / ref_nodraft / ref_unshared8 | 22784764–67 | drafts | 等待依赖 |
| eval | 22784768 | 4 个 refiner + strong | 等待依赖 |

- **提交脚本：** [slurm/submit_pilot.sh](slurm/submit_pilot.sh)，作业 ID 记在 [logs/pilot_jobs.txt](logs/pilot_jobs.txt)。
- **运行环境：** 单卡 H200 分区；torch 2.8（cu128）。分区、账户、Python 路径写在 `slurm/local.env`（不纳入版本控制，模板见 `slurm/local.env.example`）。
- **冒烟测试：** 全流程已在 GPU 上跑通（作业 22783701，输出 `SMOKE_OK`）。
- **输出：** `results/test_results.json` 和每个系统的译文文本。

### Go/no-go 判据（pilot 结束时）

| 结果 | 决定 |
|---|---|
| ① strong greedy 的 SacreBLEU 处于合理区间（cased、detok，预计约 30–34），drafter 比 strong 低 ≥ 3 BLEU | 管线可信，继续 |
| ② `ref_bi` 在某个 K 上显著优于 drafter（H1） | 继续正式实验 |
| ③ 验证集 NLL 随 K 下降（K=8 < K=1） | 迭代有效；否则先排查 injection 和学习率，再加中间轮 loss |
| ④ copy rate > 80% 且 repair ≈ 0 | 塌缩成照抄，需要加噪草稿或给错误位置加权 |
| ⑤ 草稿 → 参考的插入+删除占比 > 40% | 改用带 blank 槽位的 2 倍画布 + CTC（P0） |
| H1 不成立 | 不扩展规模，转为分析失败原因，写成 negative result |

---

## 6. 正式实验矩阵（pilot 通过后）

按优先级排列。P0 是写报告前必须完成的。

| 优先级 | 实验 | 新增训练次数 |
|---|---|---|
| P0 | DESD 12-1 AR 基线（全量数据，greedy 和 beam） | 1 |
| P0 | COMET-22 评测（所有系统） | 0 |
| P0 | 主 refiner、causal、strong 各跑 3 个种子 | +6 |
| P0 | 训练 FLOPs 账本，画质量–FLOPs 和质量–延迟（batch 1/64）的 Pareto 图 | 0 |
| P1 | Deliberation rewriter（v3：读取草稿 token，`train_ar.py --rewriter`） | 1 |
| P1 | 中间轮的辅助 loss（progressive loss）；加噪草稿已在 v3 实现（`--noise`） | 1–2 |
| P1 | token vs hidden 输入（v3 `tok_bi` vs v2 `ctc_bi`）；可选：草稿缓存中加入每个 token 的 drafter log-prob | 0–1 |
| P1 | 按草稿质量分层的 repair/damage，以及编辑类型分析 | 0 |
| P1 | 用参数量匹配的 unshared 对照，拆开参数量与迭代次数 | 1 |
| P2 | Probe：各轮中间状态的线性读出 | 0（只训练小 probe） |
| P2 | Soft-feedback 变体：每轮回传 softmax 加权的期望 embedding | 1 |
| P2 | Discrete-feedback 消融 | 1 |
| P2 | 对 strong AR 做 sequence-level KD 的对照 | 1–2 |
| 可裁剪 | 人工盲评、第二个任务、多个训练预算点 | — |

**算力估计：** pilot 约 8–12 H200 小时；正式实验约 30–50 H200 小时。两者都是估计值，要以 pilot 实测的步速修正。

---

## 7. 时间线

| 时间 | 任务 | 交付物 |
|---|---|---|
| 第 1 周（已完成大半） | 数据（cased）、代码、冒烟测试、pilot 提交 | 管线、pilot 结果 |
| 第 2 周 | pilot 分析和 go/no-go；DESD 基线；COMET | go/no-go 结论、画布方案定稿 |
| 第 3–4 周 | 正式 refiner 训练、多种子、rewriter、FLOPs 和延迟曲线 | 核心结果：匹配预算比较 + causal 对照 |
| 第 5 周 | P1 消融、repair/damage 分层、编辑类型、probe | 误差分析 |
| 第 6 周 | 统计检验、写作 | 报告 |

---

## 8. 风险与对策

| 风险 | 早期信号 | 对策 |
|---|---|---|
| 多轮迭代无效 / hidden state 塌缩 | 验证 NLL 不随 K 变化 | 已有 input injection；再加中间轮 loss、降低学习率、换 sandwich norm |
| refiner 学成照抄草稿 | copy rate 很高，repair ≈ 0 | 训练时混入加噪草稿，给草稿出错的位置加权 |
| 左对齐画布难以插入和删除 | 编辑构成里插入/删除占比高；截断率高 | 2 倍画布 + blank 槽位 + CTC |
| 两个 fold drafter 的表示不一致 | 用 drafter B 的草稿时验证 NLL 明显更差 | v3 改读 token，不再依赖 drafter 的表示；hidden 版本用 per-fold 投影 |
| 弱 drafter 太弱，或强 AR 太强 | 两者差距 > 8 BLEU 或 < 2 BLEU | 调整 drafter 尺寸，并在报告里如实说明 |
| 延迟测量受共享节点干扰 | 重复测量方差大 | 同一节点上测 3 次取中位数；需要时独占节点 |
| H200 公共分区排队或被抢占 | 作业 PENDING 很久 | 改投 l40s_public；按 best checkpoint 续跑 |

---

## 9. 已知局限（pilot 版本）

- 只有 1 个种子，还没有 COMET 和 DESD 基线；deliberation rewriter 在 v3 中加入。
- strong AR 没有做 KD，refiner 的训练目标是参考译文，不是 teacher 输出。
- 测试草稿只用 drafter A 的 greedy 输出；beam 草稿只在 K=1 和 K=4 上评测。
- FLOPs 由 FlopCounter 统计，causal 和双向的注意力会显示为相同的 FLOPs，需要用解析公式补正。
- 结论只限于 IWSLT14 De→En 和这一组小模型的规模。

---

## 10. 复现

```bash
cd parallel-refine
python src/prep_data.py                                    # 数据和 SentencePiece
sbatch slurm/smoke.sbatch                                  # 冒烟测试（约 5 分钟）
bash slurm/submit_pilot.sh                                 # 完整 pilot 流水线
cat results/test_results.json                              # 结果
```

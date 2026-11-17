# Pilot 结果：AR 草稿 + 双向潜空间精炼（IWSLT14 De→En）

> 更新于 2026-11-14 · 相关文档：[RESEARCH_PLAN.md](RESEARCH_PLAN.md) · 原始结果：[results/](results/)

## TL;DR

- **当前实现下，refiner 没有超过它所读取的草稿。** 调好解码后，最好的双向 refiner（K=2）是 **23.7 BLEU**，草稿是 **25.8**，差 **−2.0**，95% CI [−2.3, −1.8]。比 strong AR 低 3.9。
- **最关键的负面结论：refiner 基本没有利用草稿。** 只看源句的 no-draft 对照（24.0）不比读草稿的版本差，差值 +0.26，CI [−0.05, +0.53]。copy rate 只有 8%。
- refiner 对差的草稿有帮助，对好的草稿有损害：
  - 最差 20% 的草稿：chrF 平均 **+0.8**；
  - 最好 20% 的草稿：chrF 平均 **−4.3**。

  按草稿得分分档本身带有回归均值偏差，见 §5 caveat。
- **符合预期、但幅度很小的结论：**
  - 双向比 causal 高 +0.2 到 +0.35 BLEU（K≥2 时显著），比文献预期的 0.5–1.5 小；
  - FLOPs 相同时，共享权重跑 4 轮比 8 层不共享高 **+0.57**，CI [+0.36, +0.78]，与 H8 的预期相反。
- **Pilot 中遇到并修复了两个设计问题：**
  1. 左对齐画布 + 逐位置 CE 会让训练信号整体错位（v1 只有 6.7 BLEU）→ 换成 2 倍画布 + CTC；
  2. CTC 系统性漏词，长度比只有 0.74 → 解码时给 blank logit 减 1.5，长度比恢复到 0.94。

---

## 1. 实验设置

| 组件 | 配置 | 训练 |
|---|---|---|
| 数据 | IWSLT14 De→En，按 fairseq 方式切分，**保留大小写、不做 Moses tokenize**；joint SentencePiece BPE 10k | train 159k / valid 7.2k / test 6,750 |
| Drafter A / B | enc-dec，d=256，3-3 层，FFN 1024，约 8.1M 参数 | 各用一半 train（cross-fit），4 万步 |
| Strong AR | d=512，6-6 层，FFN 1024 | 全部 train，8 万步 |
| Refiner | d=512，2 层共享块 × K 轮，2 层源端适配层；每轮重新注入 z₀；**2 倍画布 + CTC** | cross-fit 草稿，3 万步，K∈{1,2,4,8} 随机采样 |
| 对照 | causal mask / no-draft / 8 层不共享 × 1 轮（FLOPs 与 K=4 相同） | 同上 |

- **测试时的草稿：** 统一用 drafter A 的 greedy 输出。
- **草稿分布核对：** cross-fit 训练草稿的 BLEU（25.4 / 25.3）与 test 草稿（25.8）接近，说明训练和测试时 refiner 看到的草稿误差分布一致。
- **硬件：** 一张 H200，bf16。
- **评测：**
  - SacreBLEU 和 chrF，都在 cased、detokenized 文本上计算；
  - 用逐句 BLEU 统计量做 1000 次 paired bootstrap；
  - COMET 还没跑。

## 2. 迭代过程

| 版本 | 改动 | refiner 最佳 BLEU | 草稿 BLEU | 结论 |
|---|---|---|---|---|
| v1 | 左对齐画布 + 逐位置 CE | 6.7 | 22.8 | 失败：86% 的草稿与参考至少有一处插入或删除，第一处错位的中位数在句长的 13% 处，之后整句目标错位，输出变成 "all all all…" 这样的重复 |
| v2 | 2 倍画布 + CTC；AR 改成 attn/act dropout=0 并训练更久 | 19.7 | 25.8 | 错位问题解决了；但长度比只有 0.74，BP=0.70 |
| v2 + blank 惩罚 | 解码时 blank logit −1.5（在 valid 上从 0–6 中选出，所有模型的最优值都是 1.5） | **23.7** | 25.8 | 长度比 0.94，和草稿一致；**仍然低于草稿** |

## 3. 主要结果（test 集，v2 + blank 惩罚）

### 3.1 质量

| 系统 | BLEU | chrF | 长度比 |
|---|---|---|---|
| drafter greedy | 25.78 | 50.69 | 0.939 |
| drafter beam5 | 27.02 | 51.84 | — |
| strong greedy | 27.63 | 52.50 | 0.964 |
| strong beam5 | **28.98** | **53.71** | — |
| refiner 双向 K=1 / 2 / 4 / 8 / 16 | 23.59 / **23.74** / 23.67 / 23.64 / 23.64 | 48.7–48.8 | 0.94 |
| refiner causal K=1 / 2 / 4 / 8 / 16 | 23.57 / 23.54 / 23.35 / 23.29 / 23.26 | 48.4–48.7 | 0.94 |
| refiner no-draft K=1 / 2 / 4 / 8 / 16 | 22.69 / 23.64 / **24.00** / 24.00 / 23.95 | 49.3–**50.4** | 0.94–0.97 |
| 8 层不共享 × 1 轮 | 23.10 | 48.06 | 0.926 |

### 3.2 Paired bootstrap（BLEU 差值，95% CI）

| 比较 | Δ BLEU | 95% CI | 回答的问题 |
|---|---|---|---|
| refiner 双向 K2 − drafter | **−2.04** | [−2.28, −1.80] | H1 不成立 |
| refiner 双向 K2 − strong greedy | −3.89 | [−4.20, −3.57] | H2 不成立 |
| no-draft K4 − 双向 K2 | +0.26 | [−0.05, +0.53] | H6 不成立：读草稿没有带来好处 |
| 双向 − causal（K=1 / 2 / 4 / 8） | +0.01 / **+0.20 / +0.32 / +0.35** | K≥2 时 CI 都在 0 以上 | H5 弱支持（幅度小于预期） |
| 共享 K4 − 8 层不共享 | **+0.57** | [+0.36, +0.78] | H8 反转：迭代优于加深 |

### 3.3 行为分析（双向 K2，对照为 drafter greedy）

| 指标 | 双向 K2 | causal K2 | no-draft K4 |
|---|---|---|---|
| copy rate（输出与草稿完全相同） | 8.0% | 7.8% | 4.9% |
| repair（句级 chrF 提升 > 5） | 13.9% | 12.5% | 22.1% |
| damage（句级 chrF 下降 > 5） | 26.8% | 27.0% | 25.8% |
| 按草稿质量分 5 档的 Δ chrF（最差 → 最好） | +0.8 / −0.7 / −1.8 / −2.4 / −4.3 | +0.5 / −0.9 / −1.8 / −2.4 / −4.9 | +3.6 / +1.6 / −0.1 / −1.9 / −6.7 |

**草稿相对参考的编辑构成：** 替换 68%、插入 23%、删除 9%，每句平均 10.5 处编辑。v2 未加惩罚时，refiner 相对草稿的编辑里 59% 是删除，这就是漏词问题。

### 3.4 算力与延迟（H200，bf16，未做 CUDA graph 或 compile）

| 流水线 | GFLOPs/句 | 延迟 batch 1（ms/句） | 延迟 batch 64（ms/句） | BLEU |
|---|---|---|---|---|
| drafter greedy | 2.95 | 63.1 | 2.84 | 25.78 |
| strong greedy | 11.53 | 114.8 | 5.60 | 27.63 |
| strong beam5 | 44.73 | 147.6 | 9.92 | 28.98 |
| draft + refine K=1 | 17.14 | 69.5 | 3.00 | 23.59 |
| draft + refine K=2 | 23.32 | 68.6 | 2.96 | 23.74 |
| draft + refine K=4 | 35.68 | 69.6 | 2.98 | 23.67 |
| draft + refine K=8 | 60.41 | 74.6 | 3.11 | 23.64 |
| draft + 8 层不共享 | 34.35 | 70.0 | 2.97 | 23.10 |

- **FLOPs：** refine 流水线在 K=1 时就超过 strong greedy，原因有三：要把 drafter 重跑一遍取 hidden states，画布是 2 倍长，以及源端适配层。
- **延迟：** 主要是 Python 逐步解码的开销，batch=1 时 6 层 greedy 每句要 115 ms。因此 refine 流水线虽然更快，但完全来自 drafter 层数少，而且它的质量还不如单独的 drafter。**目前没有任何一个点处在质量–延迟 Pareto 前沿上。**

## 4. 假设检验汇总

| 编号 | 假设 | 结果 |
|---|---|---|
| H1 | refiner 优于弱 drafter | ❌ −2.0 BLEU（显著） |
| H2 | 匹配 FLOPs 下 ≥ strong AR | ❌ FLOPs 更多，BLEU 低 3.9 |
| H3 | batch=1 延迟下有 Pareto 优势 | ❌ 更快，但质量低于单独的 drafter |
| H4 | batch=64 吞吐下不占优 | ⚠️ 实际更快（同样是因为 drafter 层数少），但质量更差，意义不大 |
| H5 | 双向比 causal 高 0.5–1.5 | 🟡 只有 +0.2 到 +0.35（K≥2 显著），K=1 时为 0 |
| H6 | no-draft 远差于有草稿 | ❌ no-draft ≥ 有草稿 |
| H7 | 质量随 K 上升后饱和，K=16 不崩 | 🟡 双向版本对 K 基本不敏感；no-draft 随 K 上升到 K=4 后饱和；都没有崩 |
| H8 | 不共享深层 ≥ 共享多轮 | ❌ 反转：共享 K4 高 +0.57 |
| H9 | 被改句子中 20–35% 变差 | ✅ damage 26.8% |

## 5. 解读与 caveat

**核心诊断：refiner 学成了一个以源句为条件的 NAT，草稿只是可有可无的提示。** 有三条证据：

1. no-draft 不比有草稿差；
2. 只有 no-draft 版本随 K 变好；
3. copy rate 只有 8%，而直接输出草稿就能拿到 25.8 BLEU。

可能的原因如下，这些都还是待验证的假设：

- **训练目标。** refiner 只用参考译文做目标。草稿本身只有 25 BLEU，和参考差得较多，CTC 目标没有直接奖励"保留草稿里正确的部分"，模型从源句重新生成反而更容易拟合。
- **草稿的表示。** 用的是 drafter 末层 hidden state，没有直接给出草稿 token 本身的 embedding。线性投影理论上能恢复 token 身份，但模型没有被引导去这么做。
- **没有 KD。** NAT 在原始参考上训练会受 multimodality 影响，文献里 KD 带来的提升有好几个 BLEU。strong AR 也没有做 KD。
- **没有 copy 先验。** 架构里没有指针或 copy gate，"什么都不改"并不是模型的默认解。

**Caveat：**

- 每个配置只有 1 个种子，还没有 COMET。
- strong AR 偏弱：beam5 为 29.0，而 cased SacreBLEU 下常见水平在 32 以上，原因尚未排查。
- 按草稿质量分档会有回归均值偏差：最差一档的草稿，换任何系统去生成都更容易得分更高。因此 +0.8 / −4.3 只能看趋势，严格比较要用 no-draft 或 strong 作为参照。
- blank 惩罚是在 valid 上选出来的，test 只评测一次；但它是解码时的一个超参数，对比较对象并不完全公平。
- 延迟没有做 CUDA graph 或 torch.compile，batch=1 的数字主要反映 Python 开销。

## 6. 下一步（v3 候选，按信息量排序）

| # | 实验 | 目的 | 代价 |
|---|---|---|---|
| 1 | **sanity：把训练目标换成草稿本身** | 确认 refiner 能学会照抄，排除读取草稿状态的实现 bug | 1 次训练，约 20 分钟 |
| 2 | z₀ 中加入草稿 token 的 embedding | 显式提供 token 身份 | 1 次训练 |
| 3 | copy gate / 指针：logits += α·onehot(草稿) | 让"不修改"成为容易达到的默认解，直接针对 damage | 1 次训练 |
| 4 | 用 strong AR 的 beam 输出做 KD 目标，refiner 和 strong 都做 | 降低 multimodality，对齐文献做法 | 生成 KD 数据，再训练 2 次 |
| 5 | 修 strong AR（排查为什么比常见水平低约 3 BLEU）+ DESD 12-1 基线 | 让 RQ1 的比较有说服力 | 2 次训练 |
| 6 | COMET-22 + 3 个种子 | 报告所需 | 约 6 次训练 |

- **建议：** 先做 1，它最快能判断问题出在实现还是设计；再并行做 2 和 3。如果 2 和 3 能让 refiner 超过草稿，再做 4–6。
- **如果都不行：** 这本身就是一个有信息量的负面结果：在这个规模下，连续潜空间里的双向精炼学不会"有选择地编辑"，会退化成 NAT。可以按 RQ5 去分析原因。

## 7. 文件

| 内容 | 路径 |
|---|---|
| 代码 | [src/](src/)（`model.py`、`train_ar.py`、`make_drafts.py`、`train_refiner.py`、`evaluate.py`、`tune_blank.py`） |
| 提交脚本 | [slurm/submit_pilot.sh](slurm/submit_pilot.sh)（v1）、[slurm/submit_v2.sh](slurm/submit_v2.sh)（v2） |
| v1 结果 | [results/test_results.json](results/test_results.json) |
| v2 结果 | [results/test_results_v2.json](results/test_results_v2.json)（未加惩罚，含延迟和 FLOPs） |
| blank 惩罚调优 | [results/blank_tuning_v2.json](results/blank_tuning_v2.json) 和对应的 `blank_tuning_v2.*.txt` 译文 |
| 日志 | `logs/`（不纳入仓库），作业 ID 记在 `pilot_jobs.txt` 和 `v2_jobs.txt` |

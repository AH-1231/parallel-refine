# 收窄范围后可行：AR 草稿双向潜空间精炼的新颖性与风险

**结论先行：这个提案可以作为 6 周的 DS-GA 1011 课程项目，前提是把范围收窄到“单一训练预算 + 核心对照”。作为一个整体组合它是新颖的，但新颖之处在受控的算力分配研究，不在架构本身。** 研究团队约做了 10 次定向检索，没有找到任何工作完整做过下面这套组合：冻结的因果 AR drafter 的末层 hidden states 经线性投影，作为权重共享、双向、多轮、轮间无离散反馈的潜空间 refiner 的初始状态，用于机器翻译，并在匹配的 FLOPs 和延迟下与更强的 AR 模型及 deliberation rewriter 比较。但每个零件都有很近的前例：Lee, Shu & Cho 2020 的连续空间 NAT 精炼，Deliberation Networks，ASR 中参数共享的 Align-Refine deliberation，2026 年的 Speculative Correction 和 SpecRef，以及 Geiping et al. 2025 的随机迭代次数 recurrent depth。文献给“在匹配预算下击败强 AR”的先验偏低。在所有查到的表格里，iterative NAT 都没有超过它的 AR teacher。同等质量下，deep-encoder/shallow-decoder AR（12-1）在 batch 1 上比 CMLM 快 2.5 倍，在大 batch 上所有 NAR 都比 AR 慢。APE 的收益会随底层 MT 质量提高而迅速缩小。因此最可能的结果是：refiner 明显优于弱 drafter，在 batch-1 延迟上可能与强 AR 打平或小胜，在 FLOPs 和 batch-64 吞吐上落败。计划里的 causal-attention 对照预计能测出约 0.5–1.5 BLEU 的右侧上下文效应。真正决定成败的，是 4 个在写代码前就该修正的设计问题：没有 input injection、没有 DESD AR 基线、fairseq 默认流程会 lowercase、左对齐画布难以插入和删除。计划引用的两篇 2026 年文献都已核实存在，书目信息与 plan.md 一致。

## 没有论文做过完整组合，但每个零件都有前例

可以从“初始化来源 × 精炼空间 × 轮间反馈 × 评估方式”四个维度来定位这个提案。经典 iterative NAT 家族从 mask、拷贝的源端嵌入、潜变量先验或模型自己的并行初稿开始精炼，从不以 AR 模型的草稿作为起点。AR 模型在这些工作里只充当蒸馏 teacher、参数初始化来源或训练期的 hint。Mask-Predict 第一轮会 mask 全部目标、再反复 re-mask 低置信度 token（[Ghazvininejad et al. 2019](https://arxiv.org/abs/1904.09324)）；SMART 用模型自己的预测构造训练样本（[Ghazvininejad et al. 2020](https://arxiv.org/abs/2001.08785)）；Hint-based NAT 只在训练期用 AR 的 hidden states 做指导，并指出直接回归 hidden states 会损害学习（[Li et al. 2019](https://arxiv.org/abs/1909.06708)）。**Lee, Shu & Cho 2020 是这个家族中唯一完全在连续空间精炼、轮间不回传离散 token 的工作，但它的潜变量来自 latent-variable NAT 的先验，不来自 AR drafter**（[arXiv 2009.07177](https://arxiv.org/abs/2009.07177)）。

“AR 先写草稿、第二个模型看完整草稿再改写”这条线早已成熟。Deliberation Networks 的第二遍解码器通过 attention 读取第一遍的状态和词，但它本身是 AR、单轮（[Xia et al. 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/c6036a69be21cb660499b75718a3ef24-Paper.pdf)）。结构上最接近本提案的其实是 ASR 领域的 **Wang, Hu & Sainath 2022：以 streaming RNN-T 的第一遍假设为起点，用一个全上下文、各步参数共享的 Align-Refine 解码器迭代 R 步**。差别在于它每步回传离散 alignment，并用 CTC 训练（[arXiv 2112.11442](https://arxiv.org/abs/2112.11442)）。LLM 时代的 2026 年混合解码器把这一思路推到了扩散模型上。Speculative Correction 先生成完整回答，再用 LLaDA2.1-Flash 双向精炼：GSM8K-384 从 0.848 升到 0.899，速度约为 block-AR 基线的 1.20 倍。它的消融还显示，**从全 mask 片段开始精炼效果很差，完整草稿作为初始化是关键**，这直接支持计划中的 no-draft 对照（[arXiv 2608.02625](https://arxiv.org/abs/2608.02625)）。SpecRef 用 Phi-2 写草稿、LLaDA-8B 做熵引导的选择性 re-mask，并报告了“refinement tension”现象，即修正会破坏原本正确的 token（[arXiv 2606.27474](https://arxiv.org/abs/2606.27474)）。这些方法全都在离散 token 空间里修改，大多不需要训练，评测集中在代码和数学，没有一个在 MT 上与“把同样的算力花在更强的 AR 上”做比较。

refiner 自身的机制同样有现成范式。权重共享循环、训练时随机采样迭代次数、对展开后的循环做 CE 反传、只在最后读出，这些是 recurrent-depth 模型的标准做法（[Geiping et al. 2025](https://arxiv.org/abs/2502.05171)），所以不能当作新颖点。Zhang 2026 的 Draft-Conditioned Latent Refinement 把连续文本生成表述为“从草稿出发的局部精炼”，但它的草稿是对参考答案加 3/5/10% dropout，不是 AR 输出，任务是 ROCStories。该报告最值得注意的发现是：**潜空间几何良好（余弦相似度、尺度匹配）并不保证能解码出正确 token**。clean draft 的目标 token 概率是 0.938，10% dropout 时降到 0.272（[arXiv 2605.15557](https://arxiv.org/abs/2605.15557)）。

| 最接近的工作 | 与提案的重合 | 关键差异 |
|---|---|---|
| [Lee, Shu & Cho 2020](https://arxiv.org/abs/2009.07177) | 连续潜空间迭代精炼，轮间无离散反馈，MT | 从潜变量先验初始化，不用 AR 草稿；目标函数不同 |
| [Deliberation Networks 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/c6036a69be21cb660499b75718a3ef24-Paper.pdf) | AR 初稿，第二遍读取完整草稿及其状态，MT | 第二遍为 AR、单轮 |
| [Wang, Hu & Sainath 2022](https://arxiv.org/abs/2112.11442) | AR/streaming 初稿 + 参数共享、全上下文、迭代的并行 refiner | 离散 alignment 反馈，CTC，ASR |
| [Speculative Correction 2026](https://arxiv.org/abs/2608.02625) / [SpecRef 2026](https://arxiv.org/abs/2606.27474) | 完整草稿 + 双向精炼，质量–延迟 Pareto 比较 | 离散 diffusion，免训练，代码和数学任务 |
| [Zhang 2026](https://arxiv.org/abs/2605.15557) | 从草稿出发的连续潜空间精炼 + 并行解码 | 草稿是加噪的参考答案，任务是故事续写 |
| [DRLM 2026](https://arxiv.org/abs/2610.26542) | 完整草稿的并行修订，不走 reverse diffusion | 离散 token，用于谜题和推理 |
| [Geiping et al. 2025](https://arxiv.org/abs/2502.05171) | 权重共享循环 + 随机迭代次数训练 | 因果 LM 预训练，不做草稿精炼 |

由此得到的新颖性判断有两层。机制层面，这个系统在功能上等于“冻结的 AR 解码器 → 深层权重共享双向 Transformer → 并行输出头”，也就是 deliberation 的 NAR、权重共享版本。审稿人很可能认为它是增量式的。**站得住的贡献是评估设计**：训练和推理 FLOPs 都匹配、延迟也匹配的比较，causal、no-draft、unshared-depth 三组对照，以及 cross-fitted 草稿。这正好填补了 2026 年那批混合解码论文普遍缺失的部分。plan.md 现在把项目定位为“研究算力如何分配、增益来自哪里”，这个定位是对的，应当保持，不要改口声称提出了新架构。需要说明的一点是：研究团队没有做 Mask-Predict、Deliberation Networks 和 Lee 2020 的完整 cited-by 检索，所以不能排除某篇 2021–2024 年的 workshop 论文已经用 AR hidden states 初始化过 CMLM。

## 文献给“匹配预算下击败强 AR”的先验很低

最有说服力的反面证据来自 NAT 文献的系统性复核。**在每张查到的表格中，用 AR 蒸馏数据训练的 iterative NAT 都只是逼近、而没有超过它的 AR teacher。** CMLM 迭代 10 次后在 WMT14 En-De 上为 27.03，比它的 large teacher 低 1.6 BLEU（[Mask-Predict](https://arxiv.org/pdf/1904.09324)）。Kasai et al. 发现 12-1 的 AR 与 6-6 质量相当（En-De 都是 28.3），batch 1 速度是 2.5 倍，比迭代 10 次的 CMLM 还快；在最大 batch 下，所有 NAR 都比 AR 6-6 慢，CMLM T=10 只有 0.1–0.2 倍（[Kasai et al. 2021](https://arxiv.org/html/2006.10369v4)）。Helcl et al. 的结论更直接：“GPU decoding latency is the only scenario in which non-autoregressive models outperform autoregressive models”（[Helcl et al. 2022](https://arxiv.org/html/2205.01966v1)）。与本提案最相关的校准点是计划引用的 [2]。**在 IWSLT'16 De→En 上，Lee et al. 2020 的连续精炼最好达到 29.7 SacreBLEU，AR beam-4 是 31.5**（[arXiv 2009.07177](https://arxiv.org/pdf/2009.07177)）。

APE 文献说明了收益为什么取决于草稿有多差。WMT 2020 APE 回顾表显示，PBSMT 输出上最好的 δTER 可达 −6.24，2020 年 Wiki NMT（基线 TER 31.56）上甚至达到 −11.35。但在强领域内 NMT（基线 TER 约 16）上，改进不到 1 TER；2019 年 En-Ru **没有任何参赛系统打败“什么都不改”的基线**（[Chatterjee et al. 2020](https://aclanthology.org/2020.wmt-1.75.pdf)）。修改带来的副作用同样稳定：2020 年 En-De 被修改的句子中平均 23.6% 变差，2018 年这一比例是 47.85%，2019 年是 35.11%；WMT 2022 平均 31.2% 变差，而且“systems' final scores are inversely proportional to their aggressiveness”（[Bhattacharyya et al. 2022](https://aclanthology.org/2022.wmt-1.5.pdf)）。连续潜空间 refiner 实际上会改写每个位置，所以它很可能像“激进”的 APE 系统一样，在差草稿上获益、在接近完美的草稿上造成损害。与提案的 cross-fitting 最接近的实验来自 Levenshtein Transformer 的合成 APE：MT 和 refiner 各用一半数据训练，Ro-En RNN-NMT 从 26.2 提升到 28.3。但用全量数据直接训练的 Transformer 已有 31.67（greedy），高于所有 post-edit 结果（[Gu, Wang & Zhao 2019](https://arxiv.org/pdf/1905.11006)）。两边训练数据量不同，不能直接对比，但方向一致：**修好一个弱系统，往往还是比不上一个直接训练好的强系统。**

关于右侧上下文本身的价值，控制最好的证据仍是 Xia et al. 的 stacked decoder 对照。在 WMT'14 En→Fr RNN 上，deliberation 得 31.67，相同深度的双层解码器得 30.40，**超出深度贡献的部分约 +1.27 BLEU**；但解码时间几乎翻倍（964 s → 1924 s）（[Xia et al. 2017](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/12/6775-deliberation-networks-sequence-generation-beyond-one-pass-decoding.pdf)）。Transformer 时代的两遍解码收益（Rewriter-Evaluator 26.45 → 28.13，SB-NMT +1.04 到 +3.92）都没有做算力匹配。其中 Rewriter-Evaluator 的部分收益来自用学习到的 evaluator 从多轮迭代结果中挑选，这在本计划中是被禁止的（[Li et al. 2021](https://arxiv.org/pdf/2012.05414)；[Zhou et al. 2019](https://arxiv.org/pdf/1905.04847)）。FLOPs 账也不利于 refiner。按 Kaplan 的近似，每 token 前向约 2N FLOPs（[Kaplan et al. 2020](https://arxiv.org/html/2001.08361)）。若 N_ref ≈ N_dec、画布长度 ≈ 目标长度，**一轮精炼的矩阵乘 FLOPs 约等于把整句 AR 解码一遍；K=8 约相当于一个参数量 8 倍的 AR 解码器**。所以 refiner 的胜机在延迟上（顺序深度 K·ℓ_ref 对比 T·ℓ_dec），不在 FLOPs 上。这只是推导出的估计，不是文献中测得的数字。

| 比较 | 预期结果 | 依据 |
|---|---|---|
| refiner vs 弱 fold drafter | 大概率明显更好 | APE 在弱 MT 上收益大；LevT 半数据合成 APE +2.1 BLEU |
| refiner vs 强 AR，匹配推理 FLOPs | 大概率持平或落败 | 一轮约等于一次完整 AR 解码；NAT 从未超过 teacher |
| refiner vs DESD AR，batch-1 延迟 | 最有希望，但不确定 | 12-1 AR 在 S1 上已有 2.5× 优势 |
| batch-64 延迟 / 吞吐 | 大概率落败 | Kasai：Smax 下所有 NAR 都慢于 AR 6-6 |
| causal-attention 对照 | 双向约高 0.5–1.5 BLEU | Xia：超出深度贡献 +1.27（RNN，弱基线） |
| no-draft 对照 | 远差于有草稿 | Speculative Correction 的全 mask 消融 |
| 质量随 K 变化 | 2–4 轮后饱和；存在“多轮无效”风险 | Mask-Predict 增量递减；Geiping 的 Bad Run 2 |
| 被修改句子中变差的比例 | 约 20–35% | WMT 2020/2022 APE |

IWSLT14 的绝对分数需要单独校准，因为文献中的数字口径很乱。fairseq 的 `prepare-iwslt14.sh` 会做 Moses 分词和 **lowercase**，验证集取每第 23 行训练数据，测试集由 5 个 TED dev/test 集拼成（约 6.75k 句）（[fairseq 脚本](https://raw.githubusercontent.com/facebookresearch/fairseq/main/examples/translation/prepare-iwslt14.sh)）。常被引用的 `transformer_iwslt_de_en` 约 34–35.5 分，是分词后、小写的 BLEU，没有找到一手来源；fairseq README 本身也没给出这个数字。在 IWSLT14 原始数据（未蒸馏）上，CMLM 迭代 10 次为 32.10，GLAT 为 32.49（[EECR 论文 Table 2](https://arxiv.org/html/2402.09725)）。没有找到 IWSLT14 De-En 的 COMET-22 公开数字。按用户提供的分词方式不同，BLEU 可以相差 1.7–1.8 分（[Schmidt et al. 2022](https://arxiv.org/abs/2205.10577)）。

## 六周的瓶颈是工程与组合爆炸，而非 GPU 时数

算力本身不是问题。一个约 40M 参数的 6-6 IWSLT Transformer，在 Quadro RTX 6000 上一次训练约 2.5 小时（[arXiv 2110.08191](https://arxiv.org/pdf/2110.08191)）。在 A100/H100 上用 fp16 估计需要 1–2 小时；用一半数据训练的 fold drafter 约 0.5–1 小时；refiner 训练时 E[K]=3.75 轮展开，缓存 drafter 状态后每次约 2–5 小时。以上都是估计值。COMET 方面，`wmt22-comet-da` 基于 XLM-R large（[HF 模型卡](https://huggingface.co/Unbabel/wmt22-comet-da)），估计每个系统给 6.75k 句打分只需几分钟；显著性检验可以直接用 `sacrebleu --paired-bs`（默认 1000 次重采样）和 `comet-compare`（[sacrebleu](https://github.com/mjpost/sacrebleu)；[COMET](https://github.com/Unbabel/COMET)）。数据镜像 `dl.fbaipublicfiles.com/fairseq/data/iwslt14/de-en.tgz` 在 2026-11-09 返回 HTTP 200。

真正的风险在规模和依赖链上。按单一训练预算估计，完整计划需要约 25–40 次训练，约 80–300 A100 小时，即使单 seed 也要 30–65 小时（含 pilot）。如果“at each training budget”指的是在 2–3 个预算点上全部重训，再乘以 seed，就会膨胀到 60–120 次。**多训练预算是最大的单项乘数。** 进度上的风险按严重程度依次为：自定义 refiner 和 rewriter 代码里的静默失败（refiner 学会照抄草稿、画布长度或 EOS 处理出错，都可能吞掉几周）；cross-fitting 的严格串行依赖（fold drafter → 生成草稿并缓存 → 训练 refiner，drafter 一改，下游全部作废）；K=8 时 8 倍深度的 unshared refiner 训练稳定性；以及诚实的延迟测量，这需要同型号 GPU、独占节点、warm-up、`torch.cuda.synchronize()`，并计入 padding。FLOPs 统计也有坑。PyTorch 的 `FlopCounterMode` 源码注释写明 “We aren't accounting for causal attention here”，所以 causal 和双向两个变体会被算成相同的 FLOPs，主口径应该用解析计数（[flop_counter.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py)）。不过在 IWSLT 的句长下，注意力项相对 2N·L 很小，这一差异基本可以忽略。

一个 3–4 周能完成的最小可行实验如下：单一训练预算；cased 版本的 IWSLT14（沿用 fairseq 的切分）；两个 cross-fitted 小 drafter（其一同时作为弱基线和测试时 drafter）；强 AR 6-6 和 DESD 12-1 两个基线；一个随机 K 的共享 refiner，测试时 K ∈ {1,2,4,8}；causal 对照和 no-draft 对照；COMET-22、chrF 和带 signature 的 SacreBLEU；refiner 和强 AR 各跑 3 个 seed；batch 1 和 batch 64 的延迟曲线；按句级 chrF 计算的 repair/damage 率。其余内容都按优先级可删减。

## 四个设计缺陷会在实验前就决定成败

**第一，没有 input injection，K 轮可能失效或漂移。** 文献中所有成功的 looped/recurrent-depth 方案，都会在每一轮重新注入输入或初始状态。Yang et al. 发现，不注入时权重共享 Transformer “will quickly diverge after the trained loop iterations”（[arXiv 2311.12424](https://arxiv.org/html/2311.12424v3)）。Geiping et al. 记录了两种失败：一次 hidden state 塌缩（token 间相关性趋近 1.0）；另一次 **1 轮和 32 轮的验证集困惑度完全相同**，说明模型学会了忽略循环状态。修复方法是 sandwich norm，加上把学习率从 4e-4 降到 4e-5（[arXiv 2502.05171](https://arxiv.org/html/2502.05171v2)）。Bansal et al. 用 recall 加 progressive loss，把 512-bit prefix sum 的准确率从 0% 提到 97% 以上（[arXiv 2202.05826](https://arxiv.org/abs/2202.05826)）。目前的计划里，第 t 轮只看得到第 t−1 轮的潜变量和源端，而且只在最后一轮有监督，恰好是最容易出现“Bad Run 2”的配置。

**第二，refiner 很可能塌缩成恒等映射。** refiner 从 drafter 状态的投影出发，又采用残差更新，在草稿较好时照抄是最容易学到的解。APE 中“什么都不改”在高质量 MT 上很难被打败（[Chollampatt et al. 2020](https://arxiv.org/abs/2009.14395)）。Unbabel 为此专门加了 conservativeness 惩罚，这恰好说明另一个方向的风险也存在，即过度修改（[Correia & Martins 2019](https://arxiv.org/abs/1905.13068)）。

**第三，左对齐的固定画布让插入和删除变成非局部编辑。** 在句首补一个漏译词，后面所有位置都要整体平移。对于用逐位置 CE 训练的并行输出头，这是很难学的变换。Mask-Predict 的数据显示长度很重要：用预测的单一长度比用 gold 长度低约 0.7 BLEU（26.56 vs 27.27）（[Mask-Predict](https://ar5iv.labs.arxiv.org/html/1904.09324)）。CTC 类方法用带 blank 的上采样画布让插入变成局部操作（[Libovický & Helcl 2018](https://aclanthology.org/D18-1336/)）。研究团队没有找到“AR NMT 的错误中插入/删除占多少”的可靠数字，所以这个比例必须在项目自己的草稿上实测。

**第四，iteration-vs-depth 对照把参数量和迭代次数混在了一起。** FLOPs 匹配意味着参数量不匹配：K=8 时 unshared 版本有 8 倍参数。Mixture-of-Recursions 在匹配训练算力下发现，单纯的权重共享会降低质量（[arXiv 2507.10524](https://arxiv.org/abs/2507.10524)）。Saunshi et al. 发现 looped 模型推理能力有竞争力，但困惑度更差（[arXiv 2502.17416](https://arxiv.org/abs/2502.17416)）。翻译更接近“知识/困惑度”一端，所以在大数据上 unshared 版本应该占优。但 IWSLT14 只有约 16 万句对，8 倍参数的模型可能过拟合，此时出现零结果或反转，原因可能是正则化不同，而不是“迭代有用”。还有一点：unshared 模型无法在测试时改变 K，每个 K 都要单独训练一个模型，所以“一个模型服务所有预算”本身就是共享设计值得单独报告的实际优势。另外两个较小的风险：refiner 训练时一半样本来自 fold-A 的 hidden space、一半来自 fold-B，测试时只看到其中一个，存在分布偏移；fairseq 流程的小写化会让 COMET（在 cased WMT 数据上训练）的分数失去意义。

## 按优先级排序的修改清单

| 优先级 | 修改 | 理由 / 成本 |
|---|---|---|
| P0 | 去掉 `lowercase.perl`，保留 fairseq 的切分规则，在 train 上训练 SentencePiece/BPE，输出 detokenize 后与 cased 参考比较；附带报告传统的分词小写 BLEU，便于与文献对比 | COMET 和 SacreBLEU 只在 cased、未分词文本上有意义；约 0.5–1 天 |
| P0 | “更强 AR”至少设两个点：6-6，以及参数量相当的 DESD 12-1（或 10-2）；drafter 本身也可以用 DESD | 缺少 DESD 基线，审稿人会判定延迟比较不公平（Kasai, Helcl） |
| P0 | 固定单一训练预算，报告每个系统的训练 FLOPs，而不是在多个预算点重训；最多只为“强 AR vs refiner”加一个小预算点 | 去掉 2–3 倍的最大乘数 |
| P0 | 每轮注入 h₀（[z_t; h₀] 拼接后接 adapter，或 z_t + h₀），用 sandwich norm 和保守的学习率；从第一天起记录“验证 CE 随 K 的变化”和 token 间平均余弦相似度 | 文献中支持最一致的稳定手段；在早期发现 K 无效或塌缩 |
| P0 | 第 1–2 周用 TER/Levenshtein 对齐测量 fold 草稿到参考所需编辑中插入/删除的占比；占比高就改用 2 倍画布加 blank 槽位和 CTC（或去 blank 后的 CE） | 这个比例决定了只做替换的精炼收益上限 |
| P0 | 预注册假设：“refiner 换来的是单位 batch-1 延迟下的质量，代价是吞吐” | 防止 batch-64 的负面结果被解读为整体失败 |
| P1 | 在一个随机中间轮上加共享输出头的 CE（progressive loss）；可选：对 K 加权，让大 K 出现得更多 | 防止模型学成与 K 无关的映射；顺便减少对 probe 的依赖 |
| P1 | 一部分 batch 混入对参考加噪的草稿，或对投影潜变量加 Gaussian noise；每个 K 报告 copy rate 和重复率；repair/damage 按草稿句级 chrF 分箱分层报告 | 对抗照抄解；APE 的收益集中在差草稿上 |
| P1 | unshared 对照只做 K=2 或 K=4；时间允许时加一个参数量匹配的组（加宽的共享 refiner，或 Takase & Kiyono 的 Cycle 部分共享） | 8 倍深度最难训练，而且参数与迭代混淆 |
| P1 | 测试 K=16（超出训练范围），并记录 ‖z_{t+1}−z_t‖ | 成本很低；能区分饱和、发散与振荡 |
| P1 | 测试时固定使用同一个 fold 的 drafter，并分别报告两个 fold 的验证分数；必要时每个 fold 用一个投影层 | hidden space 在不同 fold 间不一致 |
| P1 | 加一个低成本的 soft feedback 变体（每轮重新嵌入 softmax 加权的期望嵌入），作为离散反馈消融的替代 | 文献弱预测纯连续精炼需要锚点；这是信息量最大的消融之一 |
| P2 | 第 1 周就用占位草稿开始写 refiner 代码；第 2 周末冻结 drafter；第 1–2 周搭好解析 FLOPs 和延迟测量框架 | refiner 在关键路径上；drafter 一改，下游缓存全部作废 |
| P2 | 延迟测量清单：同型号 GPU、独占节点、warm-up、同步、取中位数，计入分词、草稿、投影、所有轮次、读出和 padding | Helcl/Kasai 的公平性要求 |
| P2 | 如果 refiner 使用 KD 目标，AR 基线也必须用 KD | Kasai：缺少 KD 的 AR 基线会高估 NAR 的优势 |
| P2 | 相关工作补充 Wang, Hu & Sainath 2022、Speculative Correction、Geiping 2025、Zhang 2026、Kasai 2021、Helcl 2022、Hint-based NAT | 主动承认最近的前例，把贡献定位在评估设计上 |

删减顺序可以沿用计划原有思路，并稍作扩展：人工评估 → 第二个任务 → 多训练预算 → 编辑类型分类 → K=8 的 unshared 对照 → 跨轮 probe（用最终输出头解码中间状态作为有偏的替代）→ deliberation rewriter（删掉要写明是局限）→ 额外 seed。**不能删的是：DESD 基线、causal 对照、同硬件上 batch 1 和 batch 64 的延迟、detokenize 后的 COMET 和 chrF。**

## Conclusion

这个项目最有价值的产出，很可能不是“refiner 赢了”，而是一张能说明“何时值得把算力从生成转移到修订”的质量–延迟分解图。文献已经说明，单看 FLOPs，把同样的预算花在更强的 AR 上几乎总能赢；仍然悬而未决的问题是：在 batch-1 延迟这一维度上，右侧上下文到底值多少，又有多少只是深度带来的效果。causal 对照加上 unshared-depth 对照，恰好可以用 Transformer 和 MT 在受控条件下回答这个问题。据研究团队检索所见，2017 年以来还没有人在算力匹配的条件下回答过它。因此，一个干净的负结果，例如“在匹配 DESD 的延迟下 refiner 打平，增益完全来自深度”，与正结果同样可以发表在课程报告里。

另一个启示是：项目成败更多取决于前两周的“卫生工作”，而不是 refiner 本身是否巧妙。input injection、cased 数据流程和插入/删除比例的实测，都是一天以内的工作量，却决定了后面四周的结果能否被解释。建议把这三项连同 DESD 基线一起写进第 1–2 周的交付物，并在第 2 周末依据“验证 CE 随 K 的变化”做一次 go/no-go 判断：如果这条曲线是平的，就先修 refiner，不要进入预算对比。

## 参考文献与核验状态

核验口径：**已核实**表示研究团队在本轮检索中打开过 arXiv/ACL/出版方页面或全文；**部分核实**表示只见到检索摘要或二手转述，论文存在但具体数字或细节未逐一复核；**未核实**表示来自背景知识、本轮未打开。

### plan.md 中原有的 9 条引用

| # | 文献 | 状态 | 备注 |
|---|---|---|---|
| 1 | Ghazvininejad et al. 2019, Mask-Predict, EMNLP-IJCNLP — [arXiv 1904.09324](https://arxiv.org/abs/1904.09324) | 已核实 | 全文表格已读 |
| 2 | Lee, Shu & Cho 2020, Iterative Refinement in the Continuous Space for NAT, EMNLP — [arXiv 2009.07177](https://arxiv.org/abs/2009.07177) | 已核实 | 已读摘要和 IWSLT'16 表格；潜变量初始化的细节来自背景知识 |
| 3 | Xia et al. 2017, Deliberation Networks, NeurIPS — [PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/c6036a69be21cb660499b75718a3ef24-Paper.pdf) | 已核实 | 数字取自全文 |
| 4 | Gu, Wang & Zhao 2019, Levenshtein Transformer, NeurIPS — [arXiv 1905.11006](https://arxiv.org/abs/1905.11006) | 已核实 | 已读 Table 1 和 Table 3 |
| 5 | **Gupta et al. 2026, Speculative Refinement, GEM** — [arXiv 2606.27474](https://arxiv.org/abs/2606.27474)；[ACL 2026.gem-main.33](https://aclanthology.org/2026.gem-main.33/) | **已核实** | 作者 Aditi Gupta, Neel Mishra, Kushagra Trivedi, Pawan Kumar；GEM 2026 Workshop（San Diego），pp. 355–363；arXiv v1 提交于 2026-06-25；与 plan.md 一致 |
| 6 | **Yu et al. 2026, Breaking Diffusion: Parallel Reasoning with Draft Refinement** — [arXiv 2610.26542](https://arxiv.org/abs/2610.26542) | **已核实（预印本）** | 作者 Jaesang Yu, Seoyeon Byun, Yun Wang, Yan Lu, Juho Kim；v1 提交于 2026-10-19；未找到同行评审出处；摘要页未说明 denoiser 是否双向、修订轮数是多少，全文未读 |
| 7 | Cettolo et al. 2014, Report on the 11th IWSLT Evaluation Campaign — [ACL 2014.iwslt-evaluation.1](https://aclanthology.org/2014.iwslt-evaluation.1/) | 已核实 | IWSLT 2014, pp. 2–17 |
| 8 | Rei et al. 2022, COMET-22 — [ACL 2022.wmt-1.52](https://aclanthology.org/2022.wmt-1.52/) | 已核实 | WMT 2022, pp. 578–585；checkpoint 见 [HF 模型卡](https://huggingface.co/Unbabel/wmt22-comet-da) |
| 9 | Post 2018, A Call for Clarity in Reporting BLEU Scores — [ACL W18-6319](https://aclanthology.org/W18-6319/) | 已核实 | WMT 2018, pp. 186–191 |

### 本报告新增、已核实的文献

Speculative Correction 2026 [arXiv 2608.02625](https://arxiv.org/abs/2608.02625)；Wang, Hu & Sainath 2022 [arXiv 2112.11442](https://arxiv.org/abs/2112.11442)；Zhang 2026 Draft-Conditioned Latent Refinement [arXiv 2605.15557](https://arxiv.org/abs/2605.15557)；Geiping et al. 2025 [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)；Yang et al. 2024 Looped Transformers [arXiv 2311.12424](https://arxiv.org/abs/2311.12424)；Kasai et al. 2021 Deep Encoder, Shallow Decoder [arXiv 2006.10369](https://arxiv.org/abs/2006.10369)；Helcl, Haddow & Birch 2022 [arXiv 2205.01966](https://arxiv.org/abs/2205.01966)；Schmidt et al. 2022 [arXiv 2205.10577](https://arxiv.org/abs/2205.10577)；Kaplan et al. 2020 [arXiv 2001.08361](https://arxiv.org/abs/2001.08361)；Chatterjee et al. 2020 WMT20 APE Findings [ACL 2020.wmt-1.75](https://aclanthology.org/2020.wmt-1.75.pdf)；Bhattacharyya et al. 2022 WMT22 APE Findings [ACL 2022.wmt-1.5](https://aclanthology.org/2022.wmt-1.5.pdf)；Li et al. 2021 Rewriter-Evaluator [arXiv 2012.05414](https://arxiv.org/abs/2012.05414)；Zhou, Zhang & Zong 2019 SB-NMT [arXiv 1905.04847](https://arxiv.org/abs/1905.04847)；Kim & Rush 2016 Seq-KD [arXiv 1606.07947](https://arxiv.org/abs/1606.07947)；Zhou, Neubig & Gu 2020 Understanding KD in NAT [arXiv 1911.02727](https://arxiv.org/abs/1911.02727)；Li et al. 2019 Hint-based NAT [arXiv 1909.06708](https://arxiv.org/abs/1909.06708)；Raunak et al. 2023 [arXiv 2305.14878](https://arxiv.org/abs/2305.14878)；Chen et al. 2023 Iterative Translation Refinement [arXiv 2306.03856](https://arxiv.org/abs/2306.03856)；Feng et al. 2024 TEaR [arXiv 2402.16379](https://arxiv.org/abs/2402.16379)；Ki & Carpuat 2024 [arXiv 2404.07851](https://arxiv.org/abs/2404.07851)；Rewrite-NAT [ACL 2021.emnlp-main.265](https://aclanthology.org/2021.emnlp-main.265.pdf)；DisCo [arXiv 2001.05136](https://arxiv.org/abs/2001.05136)；SMART [arXiv 2001.08785](https://arxiv.org/abs/2001.08785)；LRD [arXiv 2510.11052](https://arxiv.org/abs/2510.11052)；LAD [ACL 2025.emnlp-demos.8](https://aclanthology.org/2025.emnlp-demos.8.pdf)；NAT4AT [ACM DL](https://dl.acm.org/doi/10.1145/3589334.3645527)；EECR 论文 [arXiv 2402.09725](https://arxiv.org/abs/2402.09725)；fairseq [prepare-iwslt14.sh](https://raw.githubusercontent.com/facebookresearch/fairseq/main/examples/translation/prepare-iwslt14.sh) 与 [translation README](https://github.com/facebookresearch/fairseq/blob/main/examples/translation/README.md)；[PyTorch flop_counter.py](https://github.com/pytorch/pytorch/blob/main/torch/utils/flop_counter.py)；[sacrebleu](https://github.com/mjpost/sacrebleu)；[COMET](https://github.com/Unbabel/COMET)。

### 部分核实（只见到检索摘要，或数字来自二手资料）

Mixture-of-Recursions [arXiv 2507.10524](https://arxiv.org/abs/2507.10524)；Saunshi et al. 2025 [arXiv 2502.17416](https://arxiv.org/abs/2502.17416)；Bansal et al. 2022 [arXiv 2202.05826](https://arxiv.org/abs/2202.05826)；Takase & Kiyono [arXiv 2104.06022](https://arxiv.org/abs/2104.06022)；Chollampatt et al. 2020 [arXiv 2009.14395](https://arxiv.org/abs/2009.14395)；Correia & Martins 2019 [arXiv 1905.13068](https://arxiv.org/abs/1905.13068)；GLAT [arXiv 2008.07905](https://arxiv.org/abs/2008.07905)；Align-Refine 流式后续 [arXiv 2204.07556](https://arxiv.org/abs/2204.07556)；PRoDeliberation [ACL 2024.findings-emnlp.820](https://aclanthology.org/2024.findings-emnlp.820.pdf)；ReFusion [arXiv 2512.13586](https://arxiv.org/abs/2512.13586)；Evo [arXiv 2603.06617](https://arxiv.org/abs/2603.06617)；2025–2026 年的 looped/latent LM 系列（[2511.21882](https://arxiv.org/abs/2511.21882)、[2605.26797](https://arxiv.org/abs/2605.26797)、[2605.11011](https://arxiv.org/abs/2605.11011)、[2610.07591](https://arxiv.org/abs/2610.07591)），只看到标题和摘要；IWSLT14 训练时长报告 [arXiv 2110.08191](https://arxiv.org/pdf/2110.08191)；Zhang et al. 2018 的 +2.73 BLEU 来自二手摘要。

### 未核实（来自背景知识，本轮未打开，引用前须复核）

Universal Transformer 在 WMT14 上约 28.9 vs 28.0 的数字 [arXiv 1807.03819](https://arxiv.org/abs/1807.03819)；ALBERT 的共享消融 [arXiv 1909.11942](https://arxiv.org/abs/1909.11942)；Subformer [arXiv 2101.00234](https://arxiv.org/abs/2101.00234)；DEQ [arXiv 1909.01377](https://arxiv.org/abs/1909.01377)；Lee, Mansimov & Cho 2018 的加噪训练与自适应停止细节 [arXiv 1802.06901](https://arxiv.org/abs/1802.06901)；Novak et al. 2016 约 0.7 BLEU 的提升 [arXiv 1610.06602](https://arxiv.org/abs/1610.06602)；CMLMC 的 OpenReview 链接 [I2Hw58KHp8O](https://openreview.net/forum?id=I2Hw58KHp8O)；Libovický & Helcl 2018 和 Imputer 的上采样比例；SUNDAE [arXiv 2112.06749](https://arxiv.org/abs/2112.06749)；BD3-LM [arXiv 2503.09573](https://arxiv.org/abs/2503.09573)；`transformer_iwslt_de_en` 约 34–35.5 BLEU 及其维度（512 还是 256，两处资料冲突，需查 fairseq 源码）；wmt22-comet-da 约 580M 参数；本报告中所有 GPU 时数、FLOPs 换算和运行次数都是推导出的估计，不是测量值。

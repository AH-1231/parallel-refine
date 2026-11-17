# Project Plan: AR Drafting + Bidirectional Parallel Refinement

## Research Question and Motivation

Can fast autoregressive (AR) drafting followed by bidirectional parallel refinement improve text generation quality under fixed training and inference budgets? Writers can revise an earlier choice after seeing later content; standard single-pass AR decoding commits to tokens without this opportunity. We will test whether spending computation on revising a complete candidate is more effective than allocating the same budget to a stronger AR generator, and whether right-side draft information explains any advantage.

## Relation to Prior Work

Mask-Predict [1] established iterative parallel generation, and Lee et al. [2] refine non-autoregressive translations entirely in a continuous latent space. Deliberation networks [3] rewrite a complete first-pass draft with a second AR decoder, and the Levenshtein Transformer [4] refines through explicit insertions and deletions. Speculative Refinement [5] combines AR drafts with masked diffusion, and DRLM [6] studies complete-draft parallel revision without reverse diffusion. Building on these, this project studies how to allocate computation between drafting and refinement, and separates the effects of bidirectional context, initialization, iteration, and additional computation through controlled comparisons.

## Architecture and Training

- Given a prompt, a small causal Transformer generates a draft block.
- The refiner reads the drafter's final-layer hidden states for the block, mapped by a linear projection into its own representation space; the drafter is frozen during refiner training.
- A stack of Transformer layers, with weights shared across rounds, then updates the block's continuous latent representations through bidirectional attention for K rounds, conditioned on the prompt.
- No token sampling or argmax is fed back between rounds.
- A parallel output head decodes tokens only after the final round; the block is then committed.
- The draft is left-aligned on a fixed-capacity canvas with EOS and PAD, supporting variable output lengths without test-time reference lengths; since updates are position-wise, insertions and deletions require shifting later tokens.
- Training backpropagates token cross-entropy from the final readout through all rounds, with K sampled from {1, 2, 4, 8} so one refiner serves every K rounds.
- A diffusion objective is an optional extension.
- Small models will be trained from scratch, with sizes fixed after a runtime pilot.

## Initial Experimental Testbed

- IWSLT14 German-to-English translation [7], roughly 160k training pairs in common preprocessing setups, provides a controlled conditional generation task with explicit inputs and references.
- Initially, each target sentence forms one block; smaller blocks are an extension.
- Claims will be limited to evaluated settings.
- Fix the data split and tokenizer, fit preprocessing on training data only, and tune on validation data.
- Source-draft-reference triples come only from training inputs and, since drafts of a drafter's own training data are unrealistically good, are **two-fold cross-fitted** (each half drafted by a drafter trained on the other half, charged to the budget).
- Test-time drafts come from one of these fold drafters, so the refiner never reads hidden states from an unseen drafter; a reserved subset will check that training and test drafts have matching error rates.

## Baselines and Budget Control

- Compare:
  - the weak drafter,
  - a stronger direct AR model,
  - draft-conditioned AR rewriting [3] that reads the same projected drafter states,
  - continuous parallel refinement with K = 1, 2, 4, or 8.
- All AR components, including the drafter and rewriter, get the same validation-tuned greedy/beam sweep.
- **Causal-attention** and **no-draft** controls isolate right-context and initialization effects.
- Because K weight-shared rounds are computationally a deeper network, a refiner with K times as many **unshared layers, applied once at matched FLOPs**, separates iteration from depth.
- A discrete-feedback refiner is an optional ablation.
- Aggregate training FLOPs include all models, unrolled refinement training, and draft-data generation.
- At each training budget, compare quality at matched inference FLOPs and separately at matched latency on identical hardware at batch sizes 1 and 64.
- Count prompt processing, refinement, output decoding, padding, and cache rebuilding.
- Evaluation models will not select or rerank outputs.

## Evaluation and Analysis

- Main outcomes: quality–compute and quality–latency curves at fixed training budgets.
- Metrics: reference-based COMET with the fixed `Unbabel/wmt22-comet-da` checkpoint [8], alongside chrF and SacreBLEU [9]; record scoring settings.
- Since the output head is trained only on the final round, probes trained on frozen intermediate states will track quality across rounds offline.
- Paired bootstrap intervals and multiple seeds for key comparisons.
- Report repair and damage rates (drafts whose sentence score rises or falls beyond a fixed threshold) and classify edits as substitutions, insertions, or deletions.
- Analyze how draft quality, iteration count, and attention visibility affect gains and degradation.
- A blinded sample will check fluency and whether score changes reflect verified repairs.

## Plan and Deliverables

| Period | Work |
|---|---|
| Weeks 1–2 | Data preparation, cross-fitted drafts, AR baselines, runtime pilot |
| Weeks 3–4 | Refiner training and budget allocation experiments |
| Week 5 | Ablations and error analysis |
| Final week | Statistical checks and report |

- Core result: the matched-budget comparison with the causal-attention control.
- Cut first if time runs short: the discrete-feedback ablation and human evaluation.
- Deliverables: a working system and evidence on when right-context revision helps or harms generation.
- Stretch goal: a second text generation task. Negative results remain useful if their causes are analyzed.

## References

1. Ghazvininejad et al. 2019. Mask-Predict: Parallel Decoding of Conditional Masked Language Models. EMNLP-IJCNLP.
2. Lee, Shu, and Cho. 2020. Iterative Refinement in the Continuous Space for Non-Autoregressive Neural Machine Translation. EMNLP.
3. Xia et al. 2017. Deliberation Networks: Sequence Generation Beyond One-Pass Decoding. NeurIPS.
4. Gu, Wang, and Zhao. 2019. Levenshtein Transformer. NeurIPS.
5. Gupta et al. 2026. Speculative Refinement: A Hybrid Autoregressive Diffusion Decoding Strategy and Its Behavior Across Benchmarks. GEM.
6. Yu et al. 2026. Breaking Diffusion: Parallel Reasoning with Draft Refinement. arXiv:2610.26542.
7. Cettolo et al. 2014. Report on the 11th IWSLT Evaluation Campaign. IWSLT.
8. Rei et al. 2022. COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task. WMT.
9. Post. 2018. A Call for Clarity in Reporting BLEU Scores. WMT.

## Literature Review & Feasibility Notes

完整分析见 [literature_review_zh.md](literature_review_zh.md)。

- **可行性**：收窄到单一训练预算 + 核心对照后，6 周可行。完整计划约需 25–40 次训练、80–300 A100 小时（估计值）。瓶颈在自定义代码，以及 drafter → 草稿缓存 → refiner 这条串行依赖链。
- **新颖性**：没有找到完整做过这套组合的工作（冻结 AR drafter 的 hidden states → 权重共享的双向潜空间多轮精炼 → MT 上的算力匹配评估），但每个零件都有前例，例如 Lee et al. 2020、Deliberation Networks、Wang, Hu & Sainath 2022（ASR Align-Refine）、Speculative Correction 2026、Geiping et al. 2025。贡献应定位在受控的算力分配研究，不要声称提出了新架构。
- **预期结果**：refiner 应明显优于弱 drafter；在匹配 FLOPs 和 batch-64 吞吐下，大概率不敌强 AR（NAT 从未超过其 teacher；Kasai et al. 2021 中 12-1 AR 的 batch-1 速度是 CMLM 的 2.5 倍）。batch-1 延迟是唯一现实的胜机。causal 对照预计测出约 0.5–1.5 BLEU 的右侧上下文效应；被修改句子中约 20–35% 会变差（WMT APE）。
- **引用核实**：plan.md 的 9 条引用均已核实存在。Gupta et al. 2026 = arXiv 2606.27474 / ACL 2026.gem-main.33；Yu et al. 2026 = arXiv 2610.26542，仅为预印本。
- P0：去掉 fairseq 流程中的 lowercase，在 cased、detokenized 文本上计算 COMET 和 SacreBLEU，可附带报告传统的小写 BLEU。
- P0：“更强 AR”至少包括 6-6 和参数量相当的 DESD 12-1；缺少 DESD 基线，延迟比较会被判为不公平。
- P0：固定单一训练预算，报告每个系统的训练 FLOPs，不在多个预算点重训。
- P0：每轮重新注入 h₀，配合 sandwich norm 和保守的学习率；从第一天起记录“验证 CE 随 K 的变化”，防止 K 轮失效或 hidden state 塌缩。
- P0：在第 1–2 周实测草稿中插入/删除编辑的占比；如果占比高，改用带 blank 槽位的 2 倍画布和 CTC。
- P1：加入中间轮 CE（progressive loss）和加噪草稿以对抗照抄；每个 K 报告 copy rate 和重复率；repair/damage 按草稿质量分层报告。
- P1：unshared 对照只做 K=2 或 K=4，并注明参数量与迭代次数的混淆；可加做 K=16 外推和 soft-feedback 变体。
- 不可删减：DESD 基线、causal 对照、同硬件上 batch 1 和 batch 64 的延迟、detokenize 后的 COMET 和 chrF。第 2 周末依据“验证 CE 随 K 的变化”做一次 go/no-go 判断。

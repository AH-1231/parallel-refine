# v3 变更：refiner 改为读取草稿 token

> 2026-12-05 · 相关文档：[RESEARCH_PLAN.md](../RESEARCH_PLAN.md) · [PILOT_RESULTS.md](../PILOT_RESULTS.md)

## 1. 改了什么

pilot v1/v2 的 refiner 读取冻结 drafter 的末层 decoder hidden states。v3 改为直接读取**草稿 token**和**源句 token**，不再依赖任何 drafter 的表示空间。

| 部分 | v1/v2（`--draft_input hidden`） | v3（`--draft_input tokens`，默认） |
|---|---|---|
| 草稿 | z₀[j] = W_fold · h_j，h_j 是冻结 drafter 的末层状态 | z₀[j] = emb(y_j)·√d，embedding 由 refiner 自己学 |
| 源端 | 冻结 drafter 的 encoder 输出 → 每个 fold 一个投影 → 2 层适配层 | refiner 自己的 embedding + 4 层双向 encoder（`--src_layers 4`） |
| embedding | — | 源端和草稿共用一张表（joint BPE）；输出头仍是独立的 Linear，不和 embedding 绑定，以免额外引入 copy 先验，和 hidden 版本混在一起比较 |
| 每个 fold 一组参数 | 有（W_fold、源端投影） | 没有，fold 只决定草稿由哪个 drafter 写 |
| 训练时 | 需要加载两个 drafter，并逐 batch 做 teacher forcing | 不加载 drafter，只读 `drafts_v2.pt` 里缓存的 token id |
| 画布、CTC、轮数、input injection | 不变 | 不变 |

旧路径保留为 `--draft_input hidden`，作为消融。旧 checkpoint 的 cfg 里没有 `draft_input`，默认按 `hidden` 加载。`submit_pilot.sh` 和 `submit_v2.sh` 已显式加上 `--draft_input hidden`，复现结果不变。

## 2. 对齐方式

- **tokens（v3）：** 画布第 j 格就是草稿第 j 个 token y_j，草稿的 EOS 也占一格，**没有错位**。见 `model.token_inputs`。
- **hidden（v1/v2）：** 草稿前面拼上 BOS 后再喂给 drafter，所以第 j 格的 h_j 由 (BOS, y_<j) 算出，是**发出** y_j 的那个状态。它用来预测 y_j，但它的输入里从来没有 y_j 本身。见 `model.drafter_states`。

所以在 hidden 版本里，"位置 j 上是哪个 token"只能间接地从 h_j 的 argmax 读出。token 版本把这一点变成显式输入。

## 3. 为什么换

1. **refiner 和 drafter 解耦。** refiner 可以读任何系统的草稿。`evaluate.py` 现在会对 token refiner 额外跑 strong AR 的 beam5 草稿（`*_strongdraft`），也可以用 `--extra_drafts name=path.txt` 读任意系统输出的 detok 文本。这也消除了一个分布偏移：hidden 版本训练时一半样本来自 fold-A drafter 的表示空间、一半来自 fold-B，测试时却只会看到 A。
2. **工程更省事。** 草稿本来就以 token id 缓存（`drafts_v2.pt`，约 15 MB）；如果缓存 hidden states，约 16 万句 × 30 token × 512 维 × 2 字节 ≈ 5 GB。训练时也省掉了 drafter 的前向。drafter 改了以后，只需要重新生成草稿。
3. **更容易对抗照抄。** token 级噪声好构造，见 §4。
4. **和文献直接可比。** APE、Align-Refine、SpecRef 都在 token 上修改。

## 4. 草稿噪声（`--noise p --noise_frac f --noise_mix s,d,i`）

`data.DraftNoiser`：

- 只作用于训练草稿，验证和测试的草稿不加噪；
- 选中比例为 `f` 的句子（默认 0.5），对其中每个 token，以概率 p·s 替换、p·d 删除、p·i 在其后插入一个 token；
- 替换和插入用的 token 从**训练集目标端的 unigram 分布**里采样，而不是在词表上均匀采样，免得噪声 token 太容易被认出来；
- 默认比例 0.6 / 0.2 / 0.2，参考了草稿 → 参考的编辑构成（替换 68%）。

只给一半句子加噪，是为了让 refiner 仍然能看到真实的、未加噪的草稿分布；如果全部加噪，测试时草稿比训练时干净，refiner 容易过度修改。目标仍是参考译文。

已知局限：随机 unigram token 不像真实的翻译错误。更像的噪声，比如从 drafter 的 top-k 里采样，或者用另一个 drafter 的输出互换，可以作为下一步。

## 5. 代价（如实记录）

- **丢掉了 drafter 的不确定性信息。** h_j 里有 drafter 在这一位置有多犹豫、还有哪些备选；token 只保留 argmax。按 APE 的经验，最需要改的恰恰是 drafter 不确定的位置。一个折中办法是在草稿缓存里每个 token 额外存一个 drafter 的 log-prob（每 token 1 个数），作为可选特征；没有分数的系统就填默认值。**还没实现。**
- **新颖性基本没了。** 报告认定的唯一新组合是"用冻结 AR drafter 的 hidden states 初始化潜空间 refiner"。改成 token 后，系统约等于"以草稿为条件的 CMLM"，或者 Align-Refine 用在 MT 上。好在 RESEARCH_PLAN 的贡献定位本来就是"受控的算力分配研究，不是新架构"。hidden 版本保留下来，可以回答一个有意义的问题："drafter 的内部状态比它的 token 多带了多少有用信息？"
- **基线跟着改。** deliberation rewriter 也改成读同样的草稿 token，见 §6。

## 6. AR rewriter 基线（`train_ar.py --rewriter`）

`model.Rewriter`：

- 源句和草稿分别做 embedding，各自的位置都从 0 开始，再加上 segment embedding；
- 两段拼接后用**联合 encoder**编码，让 self-attention 自己对齐草稿和源句；
- AR decoder 对联合 memory 做 cross-attention。

它和 token refiner 用**同一份 cross-fit 训练草稿**，也支持同样的 `--noise`。解码用 `greedy(model, src, draft)` 或 `beam_search(..., draft=draft)`。v3 的配置是 d=512、4 层 encoder、3 层 decoder、4 万步。

## 7. v3 实验（`bash slurm/submit_v3.sh`）

复用 v2 的 drafterA2、drafterB2、strong2 和 `drafts_v2.pt`，不重训 AR。

| 名称 | 设置 | 回答的问题 |
|---|---|---|
| `tok_bi` | tokens，2× 画布 + CTC，K∈{1,2,4,8} | 主模型 |
| `tok_bi_noise` | 同上，加 `--noise 0.1 --noise_frac 0.5` | 草稿噪声能否减少 damage、让 refiner 更多利用草稿 |
| `tok_causal` / `tok_nodraft` / `tok_unshared8` | 和 v2 的对照相同 | RQ2 / RQ3 / RQ4 |
| `rw_tok` | AR rewriter，读同样的草稿 token | 同样的信息交给 AR 解码，效果如何 |
| v2 的 `ctc_bi`（已有） | hidden 输入 | 和 `tok_bi` 对比：token 和 hidden states 哪个好。**注意有混淆：**源端也不同（冻结 drafter encoder + 2 层适配，对比自己的 4 层 encoder） |

流程：5 个 refiner 和 1 个 rewriter 并行训练 → `tune_blank.py` 在 valid 上为每个模型、每个 K 选 blank 惩罚，写入 `results/blank_tuning_v3.json` → `evaluate.py --blank_pen results/blank_tuning_v3.json`，在 test 上直接用选好的惩罚。v2 的主表是另外手动合并 blank 惩罚的。

新增的输出：

- `tok_bi_K{1,4}_strongdraft`：refine strong AR 的 beam5 输出，copy、repair、damage 和 bootstrap 都以 `strong_beam5` 为基准；
- `rw_tok_{greedy,beam5}`、`rw_tok_greedy_strongdraft`；
- bootstrap 增加 `tok_bi_K*_vs_rw_tok_greedy`，以及 `tok_bi_K*_strongdraft_vs_strong_beam5`。

**最先要看的：**

1. `tok_bi` 和 `tok_nodraft` 的差距：读草稿是否终于有用了（v2 的核心失败）；
2. copy rate：在 v2 的 8% 基础上有没有上升；
3. `tok_bi_K*_strongdraft` 和 `strong_beam5` 比较。

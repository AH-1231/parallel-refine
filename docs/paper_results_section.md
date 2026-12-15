# Results

All numbers are reported on the IWSLT14 German→English test set (6,750 sentences) using cased, detokenized SacreBLEU and chrF. Unless noted, refiners are evaluated on **real** weak-AR greedy drafts. Significance uses 1,000 paired bootstrap resamples; intervals that exclude zero are treated as significant. Each configuration uses a single random seed.

## Experimental variants

We compare several refiner training regimes that share the same architecture (weight-shared bidirectional blocks, CTC readout on a 2× canvas) but differ in how the draft is represented, how training drafts are constructed, and what token sequence is used as the supervision target:

| Variant | Draft representation | Training drafts | Training target |
|---|---|---|---|
| v2 | Drafter final-layer hidden states | Cross-fitted weak AR drafts | Reference |
| v3 | Draft token embeddings | Cross-fitted weak AR drafts | Reference |
| KD (draft-conditioned) | Draft token embeddings | Cross-fitted weak AR drafts | Strong-AR translations |
| v4 `rn_mix` | Draft token embeddings | 50% noised references + 50% real AR drafts | Reference |
| v4 `rn_kd_mix` | Draft token embeddings | 50% noised strong-AR outputs + 50% real AR drafts | Strong-AR translations |

As controls, we also train causal-attention and no-draft (source-only initialization) refiners, and a strong full-data AR baseline. A separate **copy-draft sanity check** trains the refiner to reproduce the draft itself rather than the reference.

Synthetic noise for v4 corrupts each reference (or strong-AR) token independently with a sentence-level rate $r$ drawn uniformly from $[0,0.3]$ or $[0,0.5]$; corrupted tokens are replaced (60%), deleted (20%), or followed by a random insertion (20%). This yields training drafts at roughly 65 / 50 BLEU, far above the real weak-AR draft quality of 25.8 BLEU.

## Main result: refining real AR drafts does not beat the draft

Table~1 summarizes test quality when systems must improve a real weak-AR draft. The draft itself scores 25.78 BLEU. A stronger AR model reaches 27.63 / 28.98 BLEU (greedy / beam-5). **No draft-conditioned refiner exceeds the draft it reads.**

**Table 1.** Test quality on real weak-AR drafts. “Damaged” is the fraction of sentences whose sentence-level chrF drops by more than 5 after refinement.

| System | BLEU | chrF | Damaged | ΔBLEU vs.\ draft |
|---|---:|---:|---:|---:|
| Weak AR draft (greedy) | 25.78 | 50.69 | — | — |
| Strong AR (greedy / beam-5) | 27.63 / 28.98 | 52.50 / 53.71 | — | — |
| v2 (hidden states) | 23.74 | 48.80 | 27% | −2.0 |
| v3 (token input) | 23.23 | 49.33 | 21% | −2.6 |
| KD, draft-conditioned | 23.90 | 49.99 | — | −1.9 |
| v4 `rn_mix` | 24.79 | 49.97 | **8%** | −1.0 |
| v4 `rn_kd_mix` | 24.77 | 50.88 | 10% | −1.0 |
| KD, **no draft** ($K{=}8$) | **26.29** | **52.71** | — | **+0.51** |

Relative to the draft, v2 is significantly worse (about $-2.0$ BLEU). Switching from continuous drafter states (v2) to explicit draft tokens (v3) does not help and slightly increases the gap ($-2.6$). Distilling toward strong-AR outputs while still conditioning on the weak draft (KD, draft-conditioned) remains below the draft ($-1.9$). Mixing noised references into training (v4) narrows the gap to about $-1.0$ BLEU and cuts the damage rate from 21% (v3) to 8%, but still fails to surpass the draft.

The only system that significantly beats the weak AR draft is the **KD no-draft** refiner at $K{=}8$ (+0.51 BLEU, 95% CI $[+0.20,+0.79]$; +1.7 chrF). That model is best understood as an iterative parallel decoder trained with sequence-level distillation, not as an editor of AR drafts: it does not read draft content (length is still taken from the weak draft), uses substantially more compute than the weak AR alone (about 35 GFLOPs/sentence at $K{=}4$, roughly $12\times$ the drafter), and remains 1.34 BLEU below the original strong AR greedy baseline.

## The draft pathway works; selective editing of real MT drafts does not

A copy-draft sanity check confirms that the architecture can encode and reproduce AR drafts when that is the training objective (approximately 98 BLEU against the draft and $>90\%$ exact copy rate). Training losses for the main refiners also decrease normally. Thus the failure mode is not a broken draft encoder or an optimization collapse.

Instead, draft-conditioned models behave like weak source-conditioned generators that largely ignore the draft. On real drafts, copy rates stay low (on the order of 7–8% in early CTC runs), while damage rates are high. Validation negative log-likelihood for draft-reading models is eventually overtaken by no-draft models (e.g., 3.36 vs.\ 3.04), indicating that—even during training—conditioning on real weak-AR drafts is not the better solution under reference (or teacher) supervision.

Bidirectional self-attention consistently helps relative to a causal refiner, but only by about $+0.2$ BLEU across v2/v3—statistically significant yet far smaller than the deficit relative to the draft. Quality is largely insensitive to the number of refinement rounds $K$ for draft-conditioned models; gains from iteration appear primarily in the KD no-draft setting ($K{=}1\rightarrow K{=}8$: $+1.61$ BLEU), where the model is free to iteratively refine a source-initialized latent trajectory.

## Controlled denoising: the refiner *can* learn to repair synthetic errors

To test whether parallel latent refinement can learn editing at all, we feed **noised references** as test drafts and measure whether models recover toward the clean reference (Table~2).

**Table 2.** BLEU when the test draft is a noised reference (not a real AR hypothesis).

| Noise level | Noised draft | v4 `rn_mix` after refine | v3 after refine |
|---|---:|---:|---:|
| 0% (clean reference) | 100 | 87.9 | 45.4 |
| 10% | 72.9 | **75.7 (+2.8)** | 35.7 (−37) |
| 30% | 36.4 | **49.0 (+12.6)** | 22.1 (−14) |
| 50% | 16.1 | **29.3 (+13.2)** | 12.9 (−3) |

The v4 mixture model improves every noise bucket, with gains up to $+13.2$ BLEU. In contrast, v3—trained only on real weak-AR drafts toward the reference—**destroys** even a clean reference draft (100 → 45.4 BLEU), consistent with learning to regenerate from the source rather than to trust and edit the canvas. Mixture training is therefore effective at teaching repair of **synthetic** errors and at reducing over-editing on real drafts, but those skills do not transfer enough to push real AR drafts above 25.8 BLEU.

## Why real-draft refinement fails

We attribute the persistent gap to a **mismatch between training edit distributions and real MT drafts**, not to non-convergence:

1. **Real drafts are hard, ambiguous supervision.** Aligning a weak-AR draft to the reference requires about 10.5 word-level edits per sentence on average, many of which are fluent paraphrases rather than clear local errors. Under full-sequence CTC/CE toward the reference, discarding the draft and regenerating from the source is often easier than learning which tokens to keep.

2. **Synthetic noise is too weak and the wrong type.** Training noised drafts sit near 50–65 BLEU, whereas real drafts are at 25.8 BLEU (roughly the difficulty of ${\sim}40\%$ uniform corruption). Real MT errors are often fluent mistranslations; our noise is random substitution/deletion/insertion.

3. **Noise-only training does not adapt to real drafts.** A model trained solely on noised references (`rn_full`) shows rising validation NLL on real drafts over training, i.e., it becomes *worse* at the evaluation distribution we care about. Checkpoints selected on that deteriorating real-draft validation metric are not meaningful and are omitted from the main comparison.

## Takeaways

Under matched IWSLT14 conditions, allocating compute to bidirectional latent refinement of a weak AR draft **does not** outperform simply keeping the draft, nor does it approach a stronger AR model trained on the same data budget. The system can read drafts (copy sanity) and can learn to repair synthetic noise (v4 probe), and distillation plus iterative parallel decoding can beat the weak AR when the draft content is ignored—but **selective post-editing of realistic AR hypotheses remains unsolved** with the present objective and noise design. Closing the gap likely requires training drafts whose error rate and error type more closely match real MT outputs (e.g., stronger corruption and model-based confusions), rather than further depth or round count alone.

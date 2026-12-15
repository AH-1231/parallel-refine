# AR Drafting + Bidirectional Latent Parallel Refinement

A controlled study of whether computation is better spent on **revising a complete autoregressive (AR) draft with a bidirectional, weight-shared latent refiner** or on **a stronger AR model**, under matched training/inference budgets. Testbed: IWSLT14 German→English, small models trained from scratch.

> Status (pilot v2): the refiner does **not** yet beat the draft it reads. See [PILOT_RESULTS.md](PILOT_RESULTS.md) for the full analysis.
> v3 (in progress): the refiner reads draft **tokens** instead of drafter hidden states. See [docs/v3_token_input_zh.md](docs/v3_token_input_zh.md).
> Docs are in Chinese; the original English proposal is in [docs/proposal.md](docs/proposal.md).

## Method

1. A small causal **drafter** (enc-dec Transformer) greedily decodes a full target sentence.
2. The **refiner** builds `z0` from the draft.
   - v3 (`--draft_input tokens`, default): `z0[j]` is the embedding of draft token j. The source goes through the refiner's own encoder. No drafter is needed, so any system's output can be refined, and the AR rewriter baseline reads the same tokens.
   - v1/v2 (`--draft_input hidden`): `z0` is the frozen drafter's final-layer decoder states, one per draft token: the state that emitted it. Each drafter has its own linear projection.
3. A stack of Transformer blocks with **weights shared across K rounds** updates the latents. Self-attention over the canvas is bidirectional, cross-attention reads the source, and `z0` is re-injected every round. No tokens are fed back between rounds.
4. A parallel output head decodes once after the final round.
   - v1: left-aligned canvas + position-wise CE.
   - v2: 2× upsampled canvas + **CTC**, so insertions and deletions stay local.
5. Training samples K ∈ {1,2,4,8} per batch. Refiner training drafts are **two-fold cross-fitted**: each half of the training set is drafted by a drafter trained on the other half. v3 can optionally add token-level substitution, deletion and insertion noise to training drafts (`--noise`).

Controls: causal-attention refiner (right context), no-draft refiner (initialization), and an 8-layer unshared refiner applied once (iteration vs. depth at matched FLOPs). Baselines: the weak drafter, a stronger 6-6 AR model, and (v3) an AR rewriter that reads source and draft tokens.

## Pilot results (test, 6,750 sentences, cased SacreBLEU)

| System | BLEU | chrF |
|---|---|---|
| Drafter greedy / beam5 | 25.78 / 27.02 | 50.69 / 51.84 |
| Strong AR greedy / beam5 | 27.63 / 28.98 | 52.50 / 53.71 |
| Refiner, bidirectional, K=2 (CTC + blank penalty) | 23.74 | 48.80 |
| Refiner, causal, K=2 | 23.54 | 48.64 |
| Refiner, no draft, K=4 | 24.00 | 50.35 |
| Unshared 8 layers × 1 round | 23.10 | 48.06 |

Paired-bootstrap 95% CIs:

| Comparison | Δ BLEU | 95% CI |
|---|---|---|
| Refiner − drafter | −2.04 | [−2.28, −1.80] |
| Bidirectional − causal (K≥2) | +0.20 to +0.35 | lower bound > 0 |
| Shared K=4 − unshared 8 layers | +0.57 | [+0.36, +0.78] |

Main open problem: the no-draft control does as well as the draft-reading refiner, so the refiner is not exploiting the draft. Candidate fixes are listed in [PILOT_RESULTS.md §6](PILOT_RESULTS.md).

## Repository layout

```
src/
  prep_data.py      IWSLT14 download -> cased/detok split, 2 folds, SentencePiece BPE 10k
  model.py          Seq2Seq (drafter / strong AR), Rewriter, greedy + beam search, Refiner (tokens or hidden; CE or CTC)
  data.py           loading, token-based batching, DraftNoiser
  train_ar.py       train drafters / strong AR / AR rewriter (--rewriter)
  make_drafts.py    cross-fitted train drafts; valid/test drafts (greedy + beam5)
  train_refiner.py  train refiner variants (--draft_input, --noise, --causal, --no_draft, --layers, --Ks, --ctc --upsample)
  evaluate.py       BLEU/chrF, paired bootstrap, copy/repair/damage, edit mix, latency (bs 1/64), FLOPs;
                    token refiners also refine strong-AR beam drafts and --extra_drafts text files
  tune_blank.py     CTC blank-logit penalty tuned on valid, applied to test
slurm/              Slurm job scripts (smoke test, pilot v1, pilot v2, v3)
results/            JSON summaries of v1 / v2 / blank tuning
docs/               original proposal, literature/feasibility review, v3 token-input change (zh)
RESEARCH_PLAN.md    research questions, hypotheses, protocol, timeline (zh)
PILOT_RESULTS.md    pilot results and diagnosis (zh)
```

## Reproduce

```bash
pip install -r requirements.txt          # torch with CUDA, sentencepiece, sacrebleu, numpy
python src/prep_data.py                  # downloads IWSLT14 (fairseq mirror) -> data/

cp slurm/local.env.example slurm/local.env   # set partition / account / python path
source slurm/local.env
sbatch slurm/smoke.sbatch                # ~5 min end-to-end check with tiny models
bash slurm/submit_v2.sh                  # full v2 pipeline (~1.5 GPU-hours on one H200)
bash slurm/submit_v3.sh                  # v3 token-input refiners + rewriter (needs v2 drafters/drafts)
```

Notes:
- Preprocessing follows fairseq's `prepare-iwslt14.sh` split but **does not lowercase or Moses-tokenize**. Scores are cased, detokenized SacreBLEU and are not directly comparable to the commonly reported lowercased, tokenized IWSLT14 numbers.
- Latency is measured without CUDA graphs or `torch.compile`, so batch-1 numbers are dominated by Python overhead.
- Pilot runs used one seed per configuration, and COMET has not been run yet.

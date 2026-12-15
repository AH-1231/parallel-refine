#!/bin/bash
# v3: the refiner reads draft *tokens* (and the source) instead of the frozen drafter's hidden states, so it
# no longer depends on any drafter's representation space. Reuses the v2 drafters / strong AR / drafts_v2.pt
# (the v2 ctc_* refiners are the hidden-state ablation). Adds token-level draft noise and an AR rewriter that
# reads the same draft tokens.
set -euo pipefail
source "$(dirname "$0")/common.sh"
R="--time=2:00:00 slurm/run.sbatch"
for f in data/drafts_v2.pt ckpt/drafterA2/best.pt ckpt/strong2/best.pt; do
  [ -f "$f" ] || { echo "missing $f: run slurm/submit_v2.sh first" >&2; exit 1; }
done
# own 4-layer source encoder replaces "frozen drafter encoder + 2 adapter layers"
C="--drafts drafts_v2.pt --draft_input tokens --ctc --upsample 2 --src_layers 4"
N="--noise 0.1 --noise_frac 0.5"
j1=$(sbatch --parsable -J tok_bi $R train_refiner.py --name tok_bi $C)
j2=$(sbatch --parsable -J tok_bi_noise $R train_refiner.py --name tok_bi_noise $C $N)
j3=$(sbatch --parsable -J tok_causal $R train_refiner.py --name tok_causal --causal $C)
j4=$(sbatch --parsable -J tok_nodraft $R train_refiner.py --name tok_nodraft --no_draft $C)
j5=$(sbatch --parsable -J tok_unsh8 $R train_refiner.py --name tok_unshared8 --layers 8 --Ks 1 $C)
# AR rewriter on the same cross-fitted draft tokens; joint [src; draft] encoder 4 layers, AR decoder 3 layers
j6=$(sbatch --parsable -J rw_tok $R train_ar.py --name rw_tok --rewriter --drafts drafts_v2.pt \
  --d 512 --enc 4 --dec 3 --drop 0.3 --attn_drop 0 --act_drop 0 --steps 40000)
REFS=tok_bi,tok_bi_noise,tok_causal,tok_nodraft,tok_unshared8
jT=$(sbatch --parsable -J tune_blank3 -d afterany:$j1:$j2:$j3:$j4:$j5 --time=1:30:00 slurm/run.sbatch tune_blank.py \
  --refiners $REFS --out blank_tuning_v3)
jE=$(sbatch --parsable -J eval3 -d afterany:$j6:$jT --time=3:00:00 slurm/run.sbatch evaluate.py \
  --drafter drafterA2 --strong strong2 --drafts drafts_v2.pt --refiners $REFS --rewriters rw_tok \
  --main tok_bi --causal tok_causal --unshared tok_unshared8 --blank_pen results/blank_tuning_v3.json \
  --out test_results_v3)
echo "tok_bi=$j1 tok_bi_noise=$j2 tok_causal=$j3 tok_nodraft=$j4 tok_unsh8=$j5 rw_tok=$j6 tune_blank3=$jT eval3=$jE" | tee logs/v3_jobs.txt

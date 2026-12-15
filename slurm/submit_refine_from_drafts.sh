#!/bin/bash
# Draft -> reference refinement, reusing existing drafterA2/B2 + drafts_v2.pt.
# Trains: strong AR baseline, ctc_bi / causal / no_draft / unshared, then evaluate + blank tune.
#
# From repo root (login node):
#   source slurm/local.env
#   bash slurm/submit_refine_from_drafts.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

PART="${SBATCH_PARTITION:?set SBATCH_PARTITION in slurm/local.env}"
ACCT="${SBATCH_ACCOUNT:?set SBATCH_ACCOUNT in slurm/local.env}"
R="--partition=$PART --account=$ACCT --time=2:00:00 slurm/run.sbatch"

for f in ckpt/drafterA2/best.pt ckpt/drafterB2/best.pt data/drafts_v2.pt; do
  if [[ ! -f $f ]]; then
    echo "missing $f — finish drafter/drafts first" >&2
    exit 1
  fi
done

# Strong AR baseline (full data); needed by evaluate.py
jS=$(sbatch --parsable -J strong2 --partition=$PART --account=$ACCT --time=3:00:00 slurm/run.sbatch \
  train_ar.py --name strong2 --fold all --steps 80000 --attn_drop 0 --act_drop 0)

C="--drafts drafts_v2.pt --drafterA drafterA2 --drafterB drafterB2 --ctc --upsample 2"
j1=$(sbatch --parsable -J ctc_bi $R train_refiner.py --name ctc_bi $C)
j2=$(sbatch --parsable -J ctc_causal $R train_refiner.py --name ctc_causal --causal $C)
j3=$(sbatch --parsable -J ctc_nodraft $R train_refiner.py --name ctc_nodraft --no_draft $C)
j4=$(sbatch --parsable -J ctc_unsh8 $R train_refiner.py --name ctc_unshared8 --layers 8 --Ks 1 $C)

jE=$(sbatch --parsable -J eval2 -d afterany:$j1:$j2:$j3:$j4,afterok:$jS $R \
  evaluate.py --drafter drafterA2 --strong strong2 --drafts drafts_v2.pt \
  --refiners ctc_bi,ctc_causal,ctc_nodraft,ctc_unshared8 \
  --main ctc_bi --causal ctc_causal --unshared ctc_unshared8 --out test_results_v2)

jT=$(sbatch --parsable -J tune_blank -d afterany:$j1:$j2:$j3:$j4 \
  --partition=$PART --account=$ACCT --time=1:00:00 slurm/run.sbatch tune_blank.py)

echo "strong2=$jS ctc_bi=$j1 ctc_causal=$j2 ctc_nodraft=$j3 ctc_unsh8=$j4 eval2=$jE tune_blank=$jT" \
  | tee logs/refine_from_drafts_jobs.txt
squeue -u "$USER"

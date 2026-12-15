#!/bin/bash
# Copy-draft sanity check: train the v3 token refiner (same config as tok_bi) with the draft itself as target,
# then measure how exactly it reproduces test drafts. Rules out a broken draft-reading pathway.
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ -f data/drafts_v2.pt ] || { echo "missing data/drafts_v2.pt" >&2; exit 1; }
C="--drafts drafts_v2.pt --draft_input tokens --ctc --upsample 2 --src_layers 4"
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
  j=$(sbatch --parsable -J smoke_copy --time=0:20:00 slurm/run.sbatch train_refiner.py --name smoke_copy $C \
    --targets draft --smoke --steps 40 --eval_every 20)
  sbatch --parsable -J smoke_copy_ev -d afterok:$j --time=0:20:00 slurm/run.sbatch sanity_copy.py \
    --refiner smoke_copy --smoke --Ks 1,4 --out smoke_sanity_copy
  exit 0
fi
j1=$(sbatch --parsable -J copy_draft --time=2:00:00 slurm/run.sbatch train_refiner.py --name copy_draft $C --targets draft)
j2=$(sbatch --parsable -J sanity_ev -d afterok:$j1 --time=1:00:00 slurm/run.sbatch sanity_copy.py --refiner copy_draft \
  --compare tok_bi,rn_mix --blank_pen "results/blank_tuning_v3.json+results/blank_tuning_v4.json" --out sanity_copy)
echo "copy_draft=$j1 sanity_ev=$j2" | tee logs/sanity_jobs.txt

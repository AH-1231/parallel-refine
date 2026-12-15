#!/bin/bash
# Pilot v1 (kept for reproducibility; superseded by v2): left-aligned canvas + position-wise CE.
set -euo pipefail
source "$(dirname "$0")/common.sh"
R=slurm/run.sbatch
D="--d 256 --ff 1024 --heads 4 --enc 3 --dec 3 --drop 0.3 --steps 20000"
jA=$(sbatch --parsable -J dA $R train_ar.py --name drafterA --fold A $D)
jB=$(sbatch --parsable -J dB $R train_ar.py --name drafterB --fold B $D)
jS=$(sbatch --parsable -J strong $R train_ar.py --name strong --fold all --steps 40000)
jD=$(sbatch --parsable -J drafts -d afterok:$jA:$jB $R make_drafts.py)
j1=$(sbatch --parsable -J ref_bi -d afterok:$jD $R train_refiner.py --draft_input hidden --name ref_bi)
j2=$(sbatch --parsable -J ref_causal -d afterok:$jD $R train_refiner.py --draft_input hidden --name ref_causal --causal)
j3=$(sbatch --parsable -J ref_nodraft -d afterok:$jD $R train_refiner.py --draft_input hidden --name ref_nodraft --no_draft)
j4=$(sbatch --parsable -J ref_unsh8 -d afterok:$jD $R train_refiner.py --draft_input hidden --name ref_unshared8 --layers 8 --Ks 1)
jE=$(sbatch --parsable -J eval -d afterany:$j1:$j2:$j3:$j4,afterok:$jS $R evaluate.py)
echo "drafterA=$jA drafterB=$jB strong=$jS drafts=$jD ref_bi=$j1 ref_causal=$j2 ref_nodraft=$j3 ref_unsh8=$j4 eval=$jE" | tee logs/pilot_jobs.txt

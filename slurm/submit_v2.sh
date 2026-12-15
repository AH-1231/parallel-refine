#!/bin/bash
# Pilot v2: fairseq-style dropout (attn/act 0), longer AR training, CTC refiner on a 2x canvas,
# then blank-penalty tuning on valid.
set -euo pipefail
source "$(dirname "$0")/common.sh"
R="--time=2:00:00 slurm/run.sbatch"
AR="--attn_drop 0 --act_drop 0"
D="--d 256 --ff 1024 --heads 4 --enc 3 --dec 3 --drop 0.3 --steps 40000 $AR"
jA=$(sbatch --parsable -J dA2 $R train_ar.py --name drafterA2 --fold A $D)
jB=$(sbatch --parsable -J dB2 $R train_ar.py --name drafterB2 --fold B $D)
jS=$(sbatch --parsable -J strong2 --time=3:00:00 slurm/run.sbatch train_ar.py --name strong2 --fold all --steps 80000 $AR)
jD=$(sbatch --parsable -J drafts2 -d afterok:$jA:$jB $R make_drafts.py --drafterA drafterA2 --drafterB drafterB2 --out drafts_v2.pt)
C="--drafts drafts_v2.pt --drafterA drafterA2 --drafterB drafterB2 --ctc --upsample 2 --draft_input hidden"
dep="afterok:$jD"
j1=$(sbatch --parsable -J ctc_bi -d $dep $R train_refiner.py --name ctc_bi $C)
j2=$(sbatch --parsable -J ctc_causal -d $dep $R train_refiner.py --name ctc_causal --causal $C)
j3=$(sbatch --parsable -J ctc_nodraft -d $dep $R train_refiner.py --name ctc_nodraft --no_draft $C)
j4=$(sbatch --parsable -J ctc_unsh8 -d $dep $R train_refiner.py --name ctc_unshared8 --layers 8 --Ks 1 $C)
jE=$(sbatch --parsable -J eval2 -d afterany:$j1:$j2:$j3:$j4,afterok:$jS $R evaluate.py --drafter drafterA2 --strong strong2 \
  --drafts drafts_v2.pt --refiners ctc_bi,ctc_causal,ctc_nodraft,ctc_unshared8 --main ctc_bi --causal ctc_causal \
  --unshared ctc_unshared8 --out test_results_v2)
jT=$(sbatch --parsable -J tune_blank -d afterany:$j1:$j2:$j3:$j4 --time=1:00:00 slurm/run.sbatch tune_blank.py)
echo "drafterA2=$jA drafterB2=$jB strong2=$jS drafts2=$jD ctc_bi=$j1 ctc_causal=$j2 ctc_nodraft=$j3 ctc_unsh8=$j4 eval2=$jE tune_blank=$jT" | tee logs/v2_jobs.txt

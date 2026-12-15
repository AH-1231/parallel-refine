#!/bin/bash
# KD: strong2 beam-5 outputs replace the references as training targets (sequence-level KD), to test whether
# NAT-style multimodality ("will" vs "are going to" mixed into "are they to") is behind the refiner's damage.
#   arm A: refiner trained on KD targets, reading the v2 drafts (drafters trained on references)
#   arm B: drafters also trained on KD targets, so drafts and targets share the teacher's mode
#   strong_kd: the strong AR baseline trained on the same KD targets (KD also helps AR; keeps the comparison fair)
# Refiners use the v3 token-input config. Evaluation always scores against the human references.
set -euo pipefail
source "$(dirname "$0")/common.sh"
R="--time=2:00:00 slurm/run.sbatch"
for f in data/drafts_v2.pt ckpt/strong2/best.pt ckpt/drafterA2/best.pt; do
  [ -f "$f" ] || { echo "missing $f: run slurm/submit_v2.sh first" >&2; exit 1; }
done
KD="--targets kd --kd kd_strong2"
AR="--attn_drop 0 --act_drop 0"
DR="--d 256 --ff 1024 --heads 4 --enc 3 --dec 3 --drop 0.3 --steps 40000 $AR"
C="--draft_input tokens --ctc --upsample 2 --src_layers 4 $KD"

jK=$(sbatch --parsable -J make_kd --time=0:30:00 slurm/run.sbatch make_kd.py --teacher strong2 --out kd_strong2)
k="afterok:$jK"
# arm A
jA1=$(sbatch --parsable -J kdA_bi -d $k $R train_refiner.py --name kdA_bi --drafts drafts_v2.pt $C)
jA2=$(sbatch --parsable -J kdA_nodraft -d $k $R train_refiner.py --name kdA_nodraft --no_draft --drafts drafts_v2.pt $C)
# KD-trained strong AR and drafters
jS=$(sbatch --parsable -J strong_kd -d $k --time=3:00:00 slurm/run.sbatch train_ar.py --name strong_kd --fold all \
  --steps 80000 $AR $KD)
jDA=$(sbatch --parsable -J kd_dA -d $k $R train_ar.py --name kd_drafterA --fold A $DR $KD)
jDB=$(sbatch --parsable -J kd_dB -d $k $R train_ar.py --name kd_drafterB --fold B $DR $KD)
jD=$(sbatch --parsable -J drafts_kd -d afterok:$jDA:$jDB $R make_drafts.py --drafterA kd_drafterA --drafterB kd_drafterB \
  --out drafts_kd.pt)
# arm B
jB1=$(sbatch --parsable -J kdB_bi -d afterok:$jD $R train_refiner.py --name kdB_bi --drafts drafts_kd.pt $C)
jB2=$(sbatch --parsable -J kdB_nodraft -d afterok:$jD $R train_refiner.py --name kdB_nodraft --no_draft --drafts drafts_kd.pt $C)
# blank penalty on valid, then test (KD changes the output length distribution, so retune)
jTA=$(sbatch --parsable -J tune_kdA -d afterany:$jA1:$jA2 --time=1:30:00 slurm/run.sbatch tune_blank.py \
  --drafter drafterA2 --drafts drafts_v2.pt --refiners kdA_bi,kdA_nodraft --out blank_tuning_kdA)
jTB=$(sbatch --parsable -J tune_kdB -d afterany:$jB1:$jB2 --time=1:30:00 slurm/run.sbatch tune_blank.py \
  --drafter kd_drafterA --drafts drafts_kd.pt --refiners kdB_bi,kdB_nodraft --out blank_tuning_kdB)
jEA=$(sbatch --parsable -J eval_kdA -d afterok:$jTA,afterany:$jS --time=3:00:00 slurm/run.sbatch evaluate.py \
  --drafter drafterA2 --strong strong2 --extra_ar strong_kd --drafts drafts_v2.pt --refiners kdA_bi,kdA_nodraft \
  --main kdA_bi --causal none --unshared none --blank_pen results/blank_tuning_kdA.json --out test_results_kdA)
jEB=$(sbatch --parsable -J eval_kdB -d afterok:$jTB,afterany:$jS --time=3:00:00 slurm/run.sbatch evaluate.py \
  --drafter kd_drafterA --strong strong2 --extra_ar strong_kd --drafts drafts_kd.pt --refiners kdB_bi,kdB_nodraft \
  --main kdB_bi --causal none --unshared none --blank_pen results/blank_tuning_kdB.json --out test_results_kdB)
echo "make_kd=$jK kdA_bi=$jA1 kdA_nodraft=$jA2 strong_kd=$jS kd_dA=$jDA kd_dB=$jDB drafts_kd=$jD kdB_bi=$jB1" \
  "kdB_nodraft=$jB2 tune_kdA=$jTA tune_kdB=$jTB eval_kdA=$jEA eval_kdB=$jEB" | tee logs/kd_jobs.txt

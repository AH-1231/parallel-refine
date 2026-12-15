#!/bin/bash
# v4 (advisor's suggestion): weak-AR drafts are a poor training input, because a draft and its reference differ
# by ~10 edits/sentence, much of it paraphrase rather than error, so "draft -> reference" is a noisy mapping.
# Instead train on synthetic drafts = the training target with token noise at a per-sentence rate ~ U(0, max),
# where the edits to undo are exactly the injected ones. Test drafts are still the real drafter A greedy drafts.
#   rn_full / rn_full_p5 : all training drafts are noised targets (max rate 0.3 / 0.5)
#   rn_mix               : half noised targets, half real cross-fitted AR drafts
#   rn_kd_mix            : rn_mix on KD targets (strong2 beam-5), where KD already helped the no-draft refiner
# probe_denoise then measures the sub-skill directly: given noised references, does the refiner repair them?
set -euo pipefail
source "$(dirname "$0")/common.sh"
R="--time=2:00:00 slurm/run.sbatch"
for f in data/drafts_v2.pt data/kd_strong2.pt ckpt/drafterA2/best.pt ckpt/strong2/best.pt; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 1; }
done
C="--drafts drafts_v2.pt --draft_input tokens --ctc --upsample 2 --src_layers 4"
j1=$(sbatch --parsable -J rn_full $R train_refiner.py --name rn_full $C --ref_draft_frac 1.0 --ref_noise 0.3)
j2=$(sbatch --parsable -J rn_full_p5 $R train_refiner.py --name rn_full_p5 $C --ref_draft_frac 1.0 --ref_noise 0.5)
j3=$(sbatch --parsable -J rn_mix $R train_refiner.py --name rn_mix $C --ref_draft_frac 0.5 --ref_noise 0.3)
j4=$(sbatch --parsable -J rn_kd_mix $R train_refiner.py --name rn_kd_mix $C --ref_draft_frac 0.5 --ref_noise 0.3 \
  --targets kd --kd kd_strong2)
REFS=rn_full,rn_full_p5,rn_mix,rn_kd_mix
jT=$(sbatch --parsable -J tune_v4 -d afterany:$j1:$j2:$j3:$j4 --time=1:30:00 slurm/run.sbatch tune_blank.py \
  --drafts drafts_v2.pt --refiners $REFS --out blank_tuning_v4)
jE=$(sbatch --parsable -J eval_v4 -d afterok:$jT --time=3:00:00 slurm/run.sbatch evaluate.py \
  --drafter drafterA2 --strong strong2 --drafts drafts_v2.pt --refiners $REFS --main rn_mix --causal none \
  --unshared none --blank_pen results/blank_tuning_v4.json --out test_results_v4)
# denoising probe on test: v4 models next to v3 / KD models (draft-reading and no-draft)
PR="$REFS,tok_bi,tok_nodraft,kdA_bi,kdA_nodraft"
PB="results/blank_tuning_v4.json+results/blank_tuning_v3.json+results/blank_tuning_kdA.json"
jP=$(sbatch --parsable -J probe_v4 -d afterok:$jT --time=2:00:00 slurm/run.sbatch probe_denoise.py \
  --refiners $PR --blank_pen $PB --out probe_denoise_v4)
echo "rn_full=$j1 rn_full_p5=$j2 rn_mix=$j3 rn_kd_mix=$j4 tune_v4=$jT eval_v4=$jE probe_v4=$jP" | tee logs/v4_jobs.txt

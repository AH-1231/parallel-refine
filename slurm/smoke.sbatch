#!/bin/bash
# End-to-end smoke test with tiny models (~5 min): sbatch slurm/smoke.sbatch (from repo root)
#SBATCH --job-name=pr-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/src"
PY="${PYTHON:-python}"
S="--smoke --d 64 --ff 128 --enc 1 --dec 1 --steps 40 --eval_every 20 --warmup 10 --attn_drop 0 --act_drop 0"
$PY train_ar.py --name smoke_dA --fold A $S
$PY train_ar.py --name smoke_dB --fold B $S
$PY train_ar.py --name smoke_strong $S
$PY make_drafts.py --smoke --drafterA smoke_dA --drafterB smoke_dB --out drafts_smoke.pt
$PY train_ar.py --name smoke_rw --rewriter --drafts drafts_smoke.pt --noise 0.1 $S
R="--smoke --drafts drafts_smoke.pt --drafterA smoke_dA --drafterB smoke_dB --d 64 --ff 128 --steps 40 --eval_every 20 --warmup 10"
for spec in "ce:--draft_input hidden" "ctc:--draft_input hidden --ctc --upsample 2" \
            "tok:--draft_input tokens --ctc --upsample 2 --noise 0.1"; do
  tag=${spec%%:*}; mode=${spec#*:}
  $PY train_refiner.py --name smoke_${tag}_bi $R $mode
  $PY train_refiner.py --name smoke_${tag}_causal --causal $R $mode
  $PY train_refiner.py --name smoke_${tag}_unsh --layers 8 --Ks 1 $R $mode
  RW=$([ "$tag" = tok ] && echo "--rewriters smoke_rw --extra_drafts self=../results/smoke_ce.drafter_greedy.txt --blank_pen 1.5" || true)
  $PY evaluate.py --smoke --drafter smoke_dA --strong smoke_strong --drafts drafts_smoke.pt \
    --refiners smoke_${tag}_bi,smoke_${tag}_causal,smoke_${tag}_unsh --main smoke_${tag}_bi \
    --causal smoke_${tag}_causal --unshared smoke_${tag}_unsh --out smoke_${tag} $RW
done
echo SMOKE_OK

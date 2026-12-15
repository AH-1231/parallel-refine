#!/bin/bash
# KD smoke test (~15 min): sbatch slurm/smoke_kd.sbatch (from repo root)
# Real teacher (strong2) on 4000 train + 300 valid sentences, so this also shows real KD quality and the
# full-train generation time; everything trained downstream is tiny.
#SBATCH --job-name=kd-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/src"
PY="${PYTHON:-python}"
KD="--targets kd --kd kd_smoke"
$PY make_kd.py --smoke --teacher strong2 --out kd_smoke

S="--smoke --d 64 --ff 128 --enc 1 --dec 1 --steps 40 --eval_every 20 --warmup 10 --attn_drop 0 --act_drop 0"
# arm A drafts: drafters trained on references (as in v2)
$PY train_ar.py --name smoke_kdr_dA --fold A $S
$PY train_ar.py --name smoke_kdr_dB --fold B $S
$PY make_drafts.py --smoke --drafterA smoke_kdr_dA --drafterB smoke_kdr_dB --out drafts_kdA_smoke.pt
# arm B drafts: drafters trained on KD targets; plus the KD-trained strong AR baseline
$PY train_ar.py --name smoke_kd_dA --fold A $KD $S
$PY train_ar.py --name smoke_kd_dB --fold B $KD $S
$PY train_ar.py --name smoke_kd_strong $KD $S
$PY make_drafts.py --smoke --drafterA smoke_kd_dA --drafterB smoke_kd_dB --out drafts_kdB_smoke.pt

R="--smoke --d 64 --ff 128 --steps 40 --eval_every 20 --warmup 10 --draft_input tokens --ctc --upsample 2 --src_layers 4 $KD"
for arm in A B; do
  dA=$([ $arm = A ] && echo smoke_kdr_dA || echo smoke_kd_dA)
  $PY train_refiner.py --name smoke_kd${arm}_bi --drafts drafts_kd${arm}_smoke.pt $R
  $PY train_refiner.py --name smoke_kd${arm}_nodraft --no_draft --drafts drafts_kd${arm}_smoke.pt $R
  $PY evaluate.py --smoke --drafter $dA --strong strong2 --extra_ar smoke_kd_strong --drafts drafts_kd${arm}_smoke.pt \
    --refiners smoke_kd${arm}_bi,smoke_kd${arm}_nodraft --main smoke_kd${arm}_bi --causal none --unshared none \
    --blank_pen 1.5 --out smoke_kd${arm}
done
$PY - <<'EOF'
import json
for arm in "AB":
    print("== arm", arm)
    for k, v in json.load(open(f"../results/smoke_kd{arm}.json"))["systems"].items():
        print(f"{k:32s} {v}")
EOF
echo KD_SMOKE_OK

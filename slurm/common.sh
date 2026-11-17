# Sourced by the submit scripts: cd to repo root, load cluster settings, make log dir.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f slurm/local.env ] && source slurm/local.env
export PYTHON="${PYTHON:-python}"
mkdir -p logs

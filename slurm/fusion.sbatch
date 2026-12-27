#!/bin/bash
#SBATCH --job-name=r1-fusion
#SBATCH --partition=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/repo/scripts"
code="${FUSION_CODE:-repo}"
dest="${FUSION_OUT:-results/23-fusion}"
py=env/native/bin/python
case "$1" in
    train)
        "$py" "$code/scripts/train_fusion.py" --reports repo/reports --data results/22-calibration --out "$dest/model.json" ;;
    predict)
        input=()
        if [[ "$2" == fresh ]]; then
            input=(--scores results/21-ten-forward/scores.json)
        elif [[ "$2" != archive ]]; then
            exit 2
        fi
        "$py" "$code/scripts/run_fusion.py" predict --reports repo/reports --model "$dest/model.json" \
            --out "$dest/$2" "${input[@]}" ;;
    evaluate)
        [[ "$2" == archive || "$2" == fresh ]]
        "$py" "$code/scripts/run_fusion.py" evaluate --reports repo/reports --out "$dest/$2" \
            --expected-sha256 "$3" ;;
    *) exit 2 ;;
esac

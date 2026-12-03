#!/bin/bash
#SBATCH --job-name=spit_student_six
#SBATCH --partition=unrestricted
#SBATCH --gres=gpu:a800:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=7-00:00:00
#SBATCH --output=spit_student_six_%j.out
#SBATCH --error=spit_student_six_%j.err
#SBATCH --no-requeue
set -euo pipefail
: "${PROJECT:?}"
: "${STUDENT_CODE:?}"
: "${TEACHER:?}"
: "${COCO_ROOT:?}"
: "${OUTPUT:?}"
module purge
module load devel/anaconda3
source "$PROJECT/.venv/bin/activate"
if [ -f "$PROJECT/.venv/spit_cuda_env.sh" ]; then source "$PROJECT/.venv/spit_cuda_env.sh"; fi
export PYTHONPATH="$PROJECT/src:$PROJECT/third_party/SPiT:${PYTHONPATH:-}"
export CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
echo 'a4635196ec22ec67e5f19fa9b7de3e2d134204326f55bb7c2b380b864505e882  '"$TEACHER" | sha256sum -c -
mkdir -p "$OUTPUT/manifests"
find -L "$COCO_ROOT/images/train2017" -maxdepth 1 -type f -iname '*.jpg' | LC_ALL=C sort > "$OUTPUT/manifests/train.txt.new"
find -L "$COCO_ROOT/images/val2017" -maxdepth 1 -type f -iname '*.jpg' | LC_ALL=C sort > "$OUTPUT/manifests/val.txt.new"
test "$(wc -l < "$OUTPUT/manifests/train.txt.new")" -eq 118287
test "$(wc -l < "$OUTPUT/manifests/val.txt.new")" -eq 5000
if [ -f "$OUTPUT/manifests/train.txt" ]; then
  cmp "$OUTPUT/manifests/train.txt.new" "$OUTPUT/manifests/train.txt"
  cmp "$OUTPUT/manifests/val.txt.new" "$OUTPUT/manifests/val.txt"
else
  mv "$OUTPUT/manifests/train.txt.new" "$OUTPUT/manifests/train.txt"
  mv "$OUTPUT/manifests/val.txt.new" "$OUTPUT/manifests/val.txt"
fi
COMMON=(--teacher "$TEACHER" --train-manifest "$OUTPUT/manifests/train.txt" --val-manifest "$OUTPUT/manifests/val.txt" --batch 4 --workers 4 --epochs 600 --patience 100)
python "$STUDENT_CODE/src/train_six.py" --teacher "$TEACHER" --train-manifest "$OUTPUT/manifests/train.txt" --val-manifest "$OUTPUT/manifests/val.txt" --batch 4 --workers 0 --epochs 1 --patience 100 --max-train-batches 2 --max-val-batches 2 --output "$OUTPUT/smoke_$SLURM_JOB_ID"
resume=()
if [ -f "$OUTPUT/train/training_state.pt" ]; then resume+=(--resume); fi
python "$STUDENT_CODE/src/train_six.py" "${COMMON[@]}" --output "$OUTPUT/train" "${resume[@]}"

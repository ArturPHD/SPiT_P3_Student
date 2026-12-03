#!/bin/bash
#SBATCH --job-name=spit_student_p3
#SBATCH --partition=unrestricted
#SBATCH --gres=gpu:a800:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=2-00:00:00
#SBATCH --output=spit_student_%j.out
#SBATCH --error=spit_student_%j.err
#SBATCH --no-requeue
set -euo pipefail
: "${PROJECT:?set PROJECT to the existing YOLO project}"
: "${STUDENT_CODE:?set STUDENT_CODE to this repository}"
: "${TEACHER:?set TEACHER to the trained P3 checkpoint}"
: "${MANIFEST:?set MANIFEST to the nested train image list}"
: "${OUTPUT:?set OUTPUT to a new output directory}"
module purge
module load devel/anaconda3
source "$PROJECT/.venv/bin/activate"
if [ -f "$PROJECT/.venv/spit_cuda_env.sh" ]; then source "$PROJECT/.venv/spit_cuda_env.sh"; fi
export PYTHONPATH="$PROJECT/src:$PROJECT/third_party/SPiT:${PYTHONPATH:-}"
export CUPY_CACHE_DIR="$PROJECT/.cache/cupy"
echo 'a4635196ec22ec67e5f19fa9b7de3e2d134204326f55bb7c2b380b864505e882  '"$TEACHER" | sha256sum -c -
echo '2447b37ba151c26875b43f32aa0581bc3c7c55017663cd8731fa7e0f4578a236  '"$MANIFEST" | sha256sum -c -
test "$(wc -l < "$MANIFEST")" -eq 11829
mkdir -p "$OUTPUT"
python "$STUDENT_CODE/src/spit_student.py" --teacher "$TEACHER" --manifest "$MANIFEST" --output "$OUTPUT/smoke" --epochs 1 --batch 2 --workers 0 --max-batches 2
python "$STUDENT_CODE/src/spit_student.py" --teacher "$TEACHER" --manifest "$MANIFEST" --output "$OUTPUT/train" --epochs 10 --batch 4 --workers 4 --widths 16 32 48

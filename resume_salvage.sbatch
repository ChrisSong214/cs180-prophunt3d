#!/bin/bash
#SBATCH --job-name=resume_gw
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/resume_gateway_%j.out
#SBATCH --error=logs/resume_gateway_%j.err

set -eo pipefail

module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/180

cd /mnt/scratch/user/chrsong/cs180-prophunt3d
DB="data/gateway_salvage/colmap/database.db"
IMGS="data/gateway_salvage/images"
SPARSE="data/gateway_salvage/colmap/sparse"
mkdir -p "$SPARSE"

echo "=== [1/3] Finishing any remaining exhaustive pairs ==="
colmap exhaustive_matcher \
  --database_path "$DB" \
  --FeatureMatching.use_gpu 1

echo "=== [2/3] Running COLMAP sparse mapper ==="
colmap mapper \
  --database_path "$DB" \
  --image_path "$IMGS" \
  --output_path "$SPARSE" \
  --Mapper.ba_global_function_tolerance 1e-6

echo "=== [3/3] Checking COLMAP Sub-Models ==="
BEST_DIR=""
BEST_COUNT=0
for d in "$SPARSE"/*; do
  [[ -d "$d" ]] || continue
  COUNT=$(colmap model_analyzer --path "$d" 2>&1 | awk '/Registered images:/ {print $NF}')
  ERR=$(colmap model_analyzer --path "$d" 2>&1 | awk '/Mean reprojection error:/ {print $NF}')
  echo "  $d -> ${COUNT:-0} images (reproj error: ${ERR:-N/A})"
  if [[ "${COUNT:-0}" -gt "$BEST_COUNT" ]]; then
    BEST_COUNT="${COUNT:-0}"
    BEST_DIR="$d"
  fi
done

echo "Best sub-model: ${BEST_DIR} (${BEST_COUNT} registered images)"

if [[ -n "$BEST_DIR" && "$BEST_COUNT" -ge 50 ]]; then
  if [[ "$BEST_DIR" != "$SPARSE/0" ]]; then
    mv "$SPARSE/0" "$SPARSE/0_small" 2>/dev/null || true
    mv "$BEST_DIR" "$SPARSE/0"
  fi
  python -c "
from pathlib import Path
from nerfstudio.process_data.colmap_utils import colmap_to_json
n = colmap_to_json(
    recon_dir=Path('data/gateway_salvage/colmap/sparse/0'),
    output_dir=Path('data/gateway_salvage'),
)
print(f'Wrote transforms.json with {n} frames')
"
fi

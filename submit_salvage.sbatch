#!/bin/bash
#SBATCH --job-name=salvage_gw
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/salvage_gateway_%j.out
#SBATCH --error=logs/salvage_gateway_%j.err

set -eo pipefail

module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/180

cd /mnt/scratch/user/chrsong/cs180-prophunt3d
rm -rf data/gateway_salvage

echo "=== [1/2] Running 600-frame exhaustive COLMAP salvage ==="
ns-process-data video \
  --data data/gateway.MOV \
  --output-dir data/gateway_salvage \
  --num-frames-target 600 \
  --matching-method exhaustive

echo "=== [2/2] Checking COLMAP Sub-Models ==="
BEST_DIR=""
BEST_COUNT=0
for d in data/gateway_salvage/colmap/sparse/*; do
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

if [[ -n "$BEST_DIR" && "$BEST_DIR" != "data/gateway_salvage/colmap/sparse/0" && "$BEST_COUNT" -ge 50 ]]; then
  echo "Promoting ${BEST_DIR} to sparse/0 and rebuilding transforms.json..."
  mv data/gateway_salvage/colmap/sparse/0 data/gateway_salvage/colmap/sparse/0_small
  mv "$BEST_DIR" data/gateway_salvage/colmap/sparse/0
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

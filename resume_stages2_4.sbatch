#!/bin/bash
#SBATCH --job-name=garfield_s2_4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/garfield_gateway_%j.out
#SBATCH --error=logs/garfield_gateway_%j.err

set -eo pipefail

module load CBI miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/180

cd /mnt/scratch/user/chrsong/cs180-prophunt3d

export TORCH_HOME=/mnt/scratch/user/chrsong/.cache/torch
export HF_HOME=/mnt/scratch/user/chrsong/.cache/huggingface
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QT_QPA_PLATFORM=offscreen
export TCNN_CUDA_ARCHITECTURES="120"
export TORCH_CUDA_ARCH_LIST="12.0"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

GARFIELD_CONFIG="outputs/gateway/garfield/2026-12-04_213340/config.yml"
DATA_DIR="data/gateway_salvage"
EXPORT_DIR="exports/gateway"
PROP_SCALE="${PROP_SCALE:-0.35}"

echo "=== Resuming Stages 2-4 using Stage 1 config: ${GARFIELD_CONFIG} ==="

echo "[2/4] Training Stage B (garfield-gauss)..."
ns-train garfield-gauss \
  --data "${DATA_DIR}" \
  --experiment-name gateway \
  --output-dir outputs \
  --pipeline.garfield-ckpt "${GARFIELD_CONFIG}" \
  --vis tensorboard \
  --viewer.quit-on-train-completion True

GAUSS_CONFIG=$(ls -t outputs/gateway/garfield-gauss/*/config.yml | head -n 1)
echo "Found Stage B config: ${GAUSS_CONFIG}"

echo "[3/4] Exporting static room collision mesh..."
mkdir -p "${EXPORT_DIR}"
ns-export poisson \
  --load-config "${GARFIELD_CONFIG}" \
  --output-dir "${EXPORT_DIR}/room_mesh" \
  --num-points 500000 \
  --normal-method open3d \
  --remove-outliers True

echo "[4/4] Splitting Gaussians into PropHunt assets..."
python export_prophunt_assets.py \
  --config "${GAUSS_CONFIG}" \
  --output-dir "${EXPORT_DIR}" \
  --scale "${PROP_SCALE}"

echo "=== ALL STAGES COMPLETE ==="

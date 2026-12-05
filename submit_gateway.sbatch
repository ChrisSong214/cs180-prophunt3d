#!/usr/bin/env bash
#SBATCH --job-name=garfield_gateway
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/scratch/user/chrsong/cs180-prophunt3d/logs/%x_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/cs180-prophunt3d/logs/%x_%j.err

set -eo pipefail

echo "=== Job Started: $(date) on $(hostname) ==="
nvidia-smi

module load CBI
module load miniforge3/26.3.2-3
module load cuda/12.8 2>/dev/null || module load cuda 2>/dev/null || true

eval "$(mamba shell hook --shell bash)"
mamba activate /mnt/scratch/user/chrsong/envs/180

export CUDA_HOME="/mnt/scratch/user/chrsong/envs/180"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

export TORCH_HOME="/mnt/scratch/user/chrsong/.cache/torch"
export HF_HOME="/mnt/scratch/user/chrsong/.cache/huggingface"
export HF_HUB_OFFLINE=1
export QT_QPA_PLATFORM=offscreen
export TRANSFORMERS_OFFLINE=1
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="/mnt/scratch/user/chrsong/wheelhouse"
export TCNN_CUDA_ARCHITECTURES="120"
export TORCH_CUDA_ARCH_LIST="12.0"

cd /mnt/scratch/user/chrsong/cs180-prophunt3d

# Verify GPU + tiny-cuda-nn + gsplat on the compute node
python -c "import torch, tinycudann, gsplat; print('Verified:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__, '| Cap:', torch.cuda.get_device_capability())"

# 0. Preprocess video with COLMAP (skips if transforms.json already exists)
if [ ! -f "data/gateway_salvage/transforms.json" ]; then
  if [ -d "data/gateway_salvage/images" ] && [ "$(ls -A data/gateway_salvage/images)" ]; then
    echo "[0/4] Running COLMAP (sequential matching) on existing frames..."
    ns-process-data images \
      --data data/gateway_salvage_salvage/images \
      --output-dir data/gateway \
      --skip-image-processing \
      --matching-method sequential
  else
    echo "[0/4] Extracting frames & running COLMAP (sequential matching) on data/gateway.MOV..."
    ns-process-data video \
      --data data/gateway_salvage.MOV \
      --output-dir data/gateway \
      --num-frames-target 300 \
      --matching-method sequential
  fi
fi

# Guard: verify COLMAP registered enough frames before training
python -c "
import json, sys
with open('data/gateway_salvage/transforms.json') as f:
    n = len(json.load(f).get('frames', []))
print(f'[0/4] Verified transforms.json: {n} registered frames')
if n < 50:
    print('ERROR: Too few registered frames for training (<50). Aborting.', file=sys.stderr)
    sys.exit(1)
"

# Guard: verify COLMAP registered enough frames before training
python -c "
import json, sys
with open('data/gateway_salvage/transforms.json') as f:
    n = len(json.load(f).get('frames', []))
print(f'[0/4] Verified transforms.json: {n} registered frames')
if n < 50:
    print('ERROR: Too few registered frames for training (<50). Aborting.', file=sys.stderr)
    sys.exit(1)
" 

# 1. Stage A: Train base GARField
echo "[1/4] Training Stage A (GARField)..."
ns-train garfield \
  --data data/gateway_salvage \
  --experiment-name gateway \
  --vis tensorboard \
  --viewer.quit-on-train-completion True

GARFIELD_CONFIG=$(ls -td outputs/gateway/garfield/*/config.yml | head -n 1)
echo "Found Stage A config: ${GARFIELD_CONFIG}"

# 2. Stage B: Lift to garfield-gauss
echo "[2/4] Training Stage B (garfield-gauss)..."
ns-train garfield-gauss \
  --data data/gateway_salvage \
  --experiment-name gateway \
  --pipeline.garfield-ckpt "${GARFIELD_CONFIG}" \
  --vis tensorboard \
  --viewer.quit-on-train-completion True

GAUSS_CONFIG=$(ls -td outputs/gateway/garfield-gauss/*/config.yml | head -n 1)
echo "Found Stage B config: ${GAUSS_CONFIG}"

# 3. Export static room collision mesh
echo "[3/4] Exporting static room mesh..."
ns-export poisson \
  --load-config "${GARFIELD_CONFIG}" \
  --output-dir exports/gateway/room_mesh \
  --target-num-faces 250000 \
  --num-pixels-per-side 1024 \
  --normal-method open3d \
  --num-points 1500000 \
  --remove-outliers True \
  --use-bounding-box True \
  --bounding-box-min -4.0 -4.0 -2.0 \
  --bounding-box-max 4.0 4.0 3.0

# 4. Extract PropHunt assets
echo "[4/4] Extracting PropHunt assets..."
python export_prophunt_assets.py \
  --config "${GAUSS_CONFIG}" \
  --output-dir exports/gateway \
  --scale 0.25 \
  --min-cluster-size 400 \
  --max-prop-extent 1.5 --min-prop-extent 0.08

echo "=== Job Completed: $(date) ==="

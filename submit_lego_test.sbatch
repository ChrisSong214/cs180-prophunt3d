#!/usr/bin/env bash
#SBATCH --job-name=garfield_lego
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/scratch/user/chrsong/cs180-prophunt3d/logs/%x_%j.out
#SBATCH --error=/mnt/scratch/user/chrsong/cs180-prophunt3d/logs/%x_%j.err

set -euo pipefail

echo "=== Job Started: $(date) on $(hostname) ==="

# 1. Load modules and activate 180 environment
module load CBI
module load miniforge3/26.3.2-3
eval "$(mamba shell hook --shell bash)"
set +u
mamba activate /mnt/scratch/user/chrsong/envs/180
set -u

# 2. Use the CUDA 12.8+ toolkit installed inside envs/180
export CUDA_HOME="/mnt/scratch/user/chrsong/envs/180"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# 3. Enforce offline caches & Blackwell (sm_120) build flags
export TORCH_HOME="/mnt/scratch/user/chrsong/.cache/torch"
export HF_HOME="/mnt/scratch/user/chrsong/.cache/huggingface"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="/mnt/scratch/user/chrsong/wheelhouse"
export TCNN_CUDA_ARCHITECTURES="120"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=8

cd /mnt/scratch/user/chrsong/cs180-prophunt3d
mkdir -p exports/lego_test

nvidia-smi
echo "Using nvcc: $(which nvcc) | CUDA_HOME: $CUDA_HOME"

# 4. Compile tiny-cuda-nn and gsplat offline for Blackwell (sm_120) if needed
if ! python -c "import torch, tinycudann, gsplat; x = torch.randn(2, 3, device='cuda'); print('CUDA OK')" 2>/dev/null; then
  echo "[Setup] Compiling tiny-cuda-nn and gsplat offline for Blackwell (sm_120)..."
  pip install --no-index --no-build-isolation --no-deps --force-reinstall \
    /mnt/scratch/user/chrsong/wheelhouse/tiny-cuda-nn/bindings/torch
  pip install --no-index --no-build-isolation --no-deps --force-reinstall \
    /mnt/scratch/user/chrsong/wheelhouse/gsplat
fi

python -c "import torch, tinycudann, gsplat; print('Verified:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__, '| Cap:', torch.cuda.get_device_capability())"

# 5. Stage A: Train base GARField
echo "[1/4] Training Stage A (GARField)..."
ns-train garfield \
  --data data/nerf_synthetic/nerf_synthetic/lego \
  --experiment-name lego_test \
  --vis tensorboard \
  --viewer.quit-on-train-completion True \
  blender-data

GARFIELD_CONFIG=$(ls -td outputs/lego_test/garfield/*/config.yml | head -n 1)
echo "Found Stage A config: ${GARFIELD_CONFIG}"

# 6. Stage B: Lift to garfield-gauss
echo "[2/4] Training Stage B (garfield-gauss)..."
ns-train garfield-gauss \
  --data data/nerf_synthetic/nerf_synthetic/lego \
  --experiment-name lego_test \
  --pipeline.garfield-ckpt "${GARFIELD_CONFIG}" \
  --vis tensorboard \
  --viewer.quit-on-train-completion True \
  blender-data

GAUSS_CONFIG=$(ls -td outputs/lego_test/garfield-gauss/*/config.yml | head -n 1)
echo "Found Stage B config: ${GAUSS_CONFIG}"

# 7. Export static room mesh + split PropHunt assets
echo "[3/4] Exporting Poisson mesh..."
ns-export poisson \
  --load-config "${GARFIELD_CONFIG}" \
  --output-dir exports/lego_test/room_mesh \
  --num-points 500000 \
  --remove-outliers True

echo "[4/4] Exporting PropHunt .ply and .glb assets..."
python export_prophunt_assets.py \
  --config "${GAUSS_CONFIG}" \
  --output-dir exports/lego_test \
  --scale 0.25

echo "=== DONE: $(date) | Assets in exports/lego_test/ ==="

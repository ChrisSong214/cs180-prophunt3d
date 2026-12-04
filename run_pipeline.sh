#!/usr/bin/env bash
set -euo pipefail

# --- Configuration (override via env vars if desired) ---
VIDEO_PATH="${VIDEO_PATH:-videos/room_walkthrough.mp4}"
SCENE_NAME="${SCENE_NAME:-berkeley_room}"
DATA_DIR="${DATA_DIR:-data/${SCENE_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
EXPORT_DIR="${EXPORT_DIR:-exports/${SCENE_NAME}}"
PROP_SCALE="${PROP_SCALE:-0.35}"   # Scale in Nerfstudio scene units (tune between 0.15 and 0.6)

# --- Offline CoreHPC Blackwell Environment ---
export TORCH_HOME="${TORCH_HOME:-/mnt/scratch/user/chrsong/.cache/torch}"
export HF_HOME="${HF_HOME:-/mnt/scratch/user/chrsong/.cache/huggingface}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
<<<<<<< Updated upstream
export TCNN_CUDA_ARCHITECTURES="120"
=======
export QT_QPA_PLATFORM=offscreen
export TCNN_CUDA_ARCHITECTURES="120"
export TORCH_CUDA_ARCH_LIST="12.0"
>>>>>>> Stashed changes

# --- Preflight checks ---
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "ERROR: No GPU detected. Run this script inside an sbatch job or srun GPU session." >&2
  exit 1
fi

<<<<<<< Updated upstream
if [[ ! -f "${VIDEO_PATH}" ]]; then
  echo "ERROR: Video not found at ${VIDEO_PATH}" >&2
  exit 1
fi

=======
>>>>>>> Stashed changes
# Pipe-free helper to find the newest file matching a glob (safe under pipefail)
latest_file() {
  local newest=""
  for f in "$@"; do
    [[ -e "$f" ]] || continue
    if [[ -z "$newest" || "$f" -nt "$newest" ]]; then
      newest="$f"
    fi
  done
  if [[ -z "$newest" ]]; then
    echo "ERROR: No files matched: $*" >&2
    return 1
  fi
  echo "$newest"
}

# 1. Extract sharp frames + run COLMAP camera pose estimation
if [[ -f "${DATA_DIR}/transforms.json" ]]; then
  echo "[1/5] Found existing ${DATA_DIR}/transforms.json, skipping ns-process-data."
else
<<<<<<< Updated upstream
=======
  if [[ ! -f "${VIDEO_PATH}" ]]; then
    echo "ERROR: Video not found at ${VIDEO_PATH}" >&2
    exit 1
  fi
>>>>>>> Stashed changes
  echo "[1/5] Processing video with COLMAP..."
  ns-process-data video \
    --data "${VIDEO_PATH}" \
    --output-dir "${DATA_DIR}" \
    --num-frames-target 300 \
    --matching-method exhaustive
fi

# 2. Stage A: Train GARField (NeRF + SAM + 3D Scale-Conditioned Affinity Field)
echo "[2/5] Training base GARField model..."
ns-train garfield \
  --data "${DATA_DIR}" \
  --experiment-name "${SCENE_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --vis tensorboard \
  --viewer.quit-on-train-completion True

GARFIELD_CONFIG=$(latest_file "${OUTPUT_DIR}/${SCENE_NAME}/garfield"/*/config.yml)
echo "Found Stage A config: ${GARFIELD_CONFIG}"

# 3. Stage B: Lift to Gaussian Splatting (garfield-gauss)
echo "[3/5] Training garfield-gauss..."
ns-train garfield-gauss \
  --data "${DATA_DIR}" \
  --experiment-name "${SCENE_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --pipeline.garfield-ckpt "${GARFIELD_CONFIG}" \
  --vis tensorboard \
  --viewer.quit-on-train-completion True

GAUSS_CONFIG=$(latest_file "${OUTPUT_DIR}/${SCENE_NAME}/garfield-gauss"/*/config.yml)
echo "Found Stage B config: ${GAUSS_CONFIG}"

# 4. Export coarse static room mesh for avatar walking/jumping
echo "[4/5] Exporting static room collision mesh..."
mkdir -p "${EXPORT_DIR}"
ns-export poisson \
  --load-config "${GARFIELD_CONFIG}" \
  --output-dir "${EXPORT_DIR}/room_mesh" \
  --num-points 500000 \
  --normal-method open3d \
  --remove-outliers True

# 5. Cluster Gaussians into static_room.ply, prop_XX.ply, and convex hull colliders
echo "[5/5] Splitting Gaussians into PropHunt assets..."
python export_prophunt_assets.py \
  --config "${GAUSS_CONFIG}" \
  --output-dir "${EXPORT_DIR}" \
  --scale "${PROP_SCALE}"

echo "Done! Assets saved to ${EXPORT_DIR}"

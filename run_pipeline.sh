#!/usr/bin/env bash
set -euo pipefail

# --- Configuration ---
VIDEO_PATH="videos/room_walkthrough.mp4"
SCENE_NAME="berkeley_room"
DATA_DIR="data/${SCENE_NAME}"
OUTPUT_DIR="outputs"
EXPORT_DIR="exports/${SCENE_NAME}"
PROP_SCALE="0.35"   # Physical scale in meters (tune between 0.15 and 0.6)

# 1. Extract sharp frames + run COLMAP camera pose estimation
echo "[1/5] Processing video with COLMAP..."
ns-process-data video \
  --data "${VIDEO_PATH}" \
  --output-dir "${DATA_DIR}" \
  --num-frames-target 300 \
  --matching-method exhaustive

# 2. Stage A: Train GARField (NeRF + SAM + 3D Scale-Conditioned Affinity Field)
echo "[2/5] Training base GARField model..."
ns-train garfield \
  --data "${DATA_DIR}" \
  --experiment-name "${SCENE_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --viewer.quit-on-train-completion True

# Locate the latest Stage A config.yml
GARFIELD_CONFIG=$(ls -td "${OUTPUT_DIR}/${SCENE_NAME}/garfield"/*/config.yml | head -n 1)
echo "Found Stage A config: ${GARFIELD_CONFIG}"

# 3. Stage B: Lift to Gaussian Splatting (garfield-gauss)
echo "[3/5] Training garfield-gauss..."
ns-train garfield-gauss \
  --data "${DATA_DIR}" \
  --experiment-name "${SCENE_NAME}" \
  --output-dir "${OUTPUT_DIR}" \
  --pipeline.garfield-ckpt "${GARFIELD_CONFIG}" \
  --viewer.quit-on-train-completion True

GAUSS_CONFIG=$(ls -td "${OUTPUT_DIR}/${SCENE_NAME}/garfield-gauss"/*/config.yml | head -n 1)
echo "Found Stage B config: ${GAUSS_CONFIG}"

# 4. Export coarse static room mesh for avatar walking/jumping (for Erson)
echo "[4/5] Exporting static room collision mesh..."
mkdir -p "${EXPORT_DIR}"
ns-export poisson \
  --load-config "${GARFIELD_CONFIG}" \
  --output-dir "${EXPORT_DIR}/room_mesh" \
  --num-points 500000 \
  --remove-outliers True

# 5. Cluster Gaussians into static_room.ply, prop_XX.ply, and convex hull colliders
echo "[5/5] Splitting Gaussians into PropHunt assets..."
python export_prophunt_assets.py \
  --config "${GAUSS_CONFIG}" \
  --output-dir "${EXPORT_DIR}" \
  --scale "${PROP_SCALE}"

echo "Done! Assets saved to ${EXPORT_DIR}"
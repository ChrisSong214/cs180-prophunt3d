import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from nerfstudio.utils.eval_utils import eval_setup

try:
    from cuml.cluster.hdbscan import HDBSCAN
    USING_CUML = True
except ImportError:
    from sklearn.cluster import HDBSCAN
    USING_CUML = False


def save_gaussian_ply(path: Path, means, scales, quats, opacities, f_dc, f_rest):
    """Save a subset of 3D Gaussians in standard 3DGS .ply format."""
    n = means.shape[0]
    normals = np.zeros((n, 3), dtype=np.float32)

    # Normalize quaternions to unit length
    quat_norms = np.linalg.norm(quats, axis=1, keepdims=True)
    quats = quats / np.clip(quat_norms, 1e-8, None)

    # Standard 3DGS .ply expects f_dc as (N, 3) and f_rest as channel-contiguous (N, 3, K)
    f_dc_flat = f_dc.reshape(n, -1).astype(np.float32)
    if f_rest is not None and f_rest.size > 0:
        if f_rest.ndim == 3 and f_rest.shape[2] == 3:
            f_rest_flat = f_rest.transpose(0, 2, 1).reshape(n, -1).astype(np.float32)
        else:
            f_rest_flat = f_rest.reshape(n, -1).astype(np.float32)
    else:
        f_rest_flat = np.zeros((n, 0), dtype=np.float32)

    dtype_list = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
    ]
    dtype_list += [(f"f_dc_{i}", "f4") for i in range(f_dc_flat.shape[1])]
    dtype_list += [(f"f_rest_{i}", "f4") for i in range(f_rest_flat.shape[1])]
    dtype_list += [("opacity", "f4")]
    dtype_list += [(f"scale_{i}", "f4") for i in range(scales.shape[1])]
    dtype_list += [(f"rot_{i}", "f4") for i in range(quats.shape[1])]

    elements = np.empty(n, dtype=dtype_list)
    elements["x"] = means[:, 0]
    elements["y"] = means[:, 1]
    elements["z"] = means[:, 2]
    elements["nx"] = normals[:, 0]
    elements["ny"] = normals[:, 1]
    elements["nz"] = normals[:, 2]
    for i in range(f_dc_flat.shape[1]):
        elements[f"f_dc_{i}"] = f_dc_flat[:, i]
    for i in range(f_rest_flat.shape[1]):
        elements[f"f_rest_{i}"] = f_rest_flat[:, i]
    elements["opacity"] = opacities.reshape(-1)
    for i in range(scales.shape[1]):
        elements[f"scale_{i}"] = scales[:, i]
    for i in range(quats.shape[1]):
        elements[f"rot_{i}"] = quats[:, i]

    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


def build_convex_collider(points: np.ndarray, out_path: Path) -> dict:
    """Remove floater Gaussians and export a simplified convex hull collider (.glb)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
    clean_pts = np.asarray(pcd_clean.points)

    if len(clean_pts) < 10:
        clean_pts = points

    try:
        hull = trimesh.PointCloud(clean_pts).convex_hull
    except Exception:
        # Fallback for flat/coplanar props where Qhull fails
        bmin = clean_pts.min(axis=0)
        bmax = clean_pts.max(axis=0)
        extents = np.maximum(bmax - bmin, 1e-3)
        center = (bmin + bmax) / 2.0
        transform = np.eye(4)
        transform[:3, 3] = center
        hull = trimesh.creation.box(extents=extents, transform=transform)

    hull.export(str(out_path))
    bounds = hull.bounds
    return {
        "min_bound": bounds[0].tolist(),
        "max_bound": bounds[1].tolist(),
        "center": hull.centroid.tolist(),
        "extents": (bounds[1] - bounds[0]).tolist(),
    }


@torch.no_grad()
def query_affinity_features(pipeline, means_tensor: torch.Tensor, scale: float, batch_size: int = 65536) -> np.ndarray:
    """Query GARField's scale-conditioned affinity features using the model's native API."""
    gp = pipeline.garfield_pipeline
    if isinstance(gp, (list, tuple)):
        gp = gp[0]
    grouping_model = gp.model

    feats = []
    for i in range(0, means_tensor.shape[0], batch_size):
        pts = means_tensor[i : i + batch_size]
        f = grouping_model.get_grouping_at_points(pts, scale)
<<<<<<< Updated upstream
        feats.append(f.cpu().numpy())
=======
        feats.append(f.float().cpu().numpy())
>>>>>>> Stashed changes

    return np.concatenate(feats, axis=0)


def cluster_with_downsampling(
    positions: np.ndarray,
    features: np.ndarray,
    scale: float,
    min_cluster_size: int,
    max_cluster_points: int = 60000,
) -> np.ndarray:
<<<<<<< Updated upstream
    """Voxel-downsample before HDBSCAN (matching GARField), then propagate labels via nearest neighbor."""
    pc_o3d = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
    min_bound = np.clip(pc_o3d.get_min_bound(), -1.0, 1.0)
    max_bound = np.clip(pc_o3d.get_max_bound(), -1.0, 1.0)
    downsample_size = max(0.01 * scale, 1e-4)

    pc_ds, _, ids = pc_o3d.voxel_down_sample_and_trace(downsample_size, min_bound, max_bound)
    id_vec = np.array([pt_ids[0] for pt_ids in ids], dtype=np.int64)

=======
    """Voxel-downsample before HDBSCAN, then propagate labels via nearest neighbor."""
    pc_o3d = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(positions))
    min_bound = np.percentile(positions, 1, axis=0)
    max_bound = np.percentile(positions, 99, axis=0)
    downsample_size = max(0.01 * scale, 1e-4)

    _, _, ids = pc_o3d.voxel_down_sample_and_trace(downsample_size, min_bound, max_bound)
    id_vec = np.array([pt_ids[0] for pt_ids in ids], dtype=np.int64)

    if len(id_vec) == 0:
        id_vec = np.arange(len(positions), dtype=np.int64)

>>>>>>> Stashed changes
    # Cap point count so CPU sklearn HDBSCAN stays fast and within RAM
    if not USING_CUML and len(id_vec) > max_cluster_points:
        rng = np.random.default_rng(42)
        keep = rng.choice(len(id_vec), size=max_cluster_points, replace=False)
        id_vec = id_vec[keep]

    ds_positions = positions[id_vec]
    ds_features = features[id_vec]

    # Scale min_cluster_size down proportionally to the downsample ratio
    ds_ratio = len(id_vec) / max(len(positions), 1)
    ds_min_cluster = max(15, int(min_cluster_size * ds_ratio))

    print(
        f"Running HDBSCAN ({'GPU cuml' if USING_CUML else 'CPU sklearn'}) on "
        f"{len(id_vec)}/{len(positions)} downsampled Gaussians (min_cluster_size={ds_min_cluster})..."
    )
    clusterer = HDBSCAN(
        min_cluster_size=ds_min_cluster,
        min_samples=min(30, ds_min_cluster),
        cluster_selection_epsilon=0.1,
        metric="euclidean",
    )
    ds_labels = clusterer.fit_predict(ds_features)

    # Propagate cluster labels from downsampled Gaussians to all visible Gaussians
    tree = cKDTree(ds_positions)
    _, nn_idx = tree.query(positions, workers=-1)
    return ds_labels[nn_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True, help="Path to garfield-gauss config.yml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=0.35, help="GARField grouping scale (scene units)")
    parser.add_argument("--min-cluster-size", type=int, default=400, help="Min Gaussians per valid cluster")
    parser.add_argument("--max-prop-extent", type=float, default=1.5, help="Max bounding-box side for movable props")
    parser.add_argument("--min-prop-extent", type=float, default=0.08, help="Min bounding-box side to filter noise")
    parser.add_argument("--max-cluster-points", type=int, default=60000, help="Cap for CPU HDBSCAN downsampling")
    args = parser.parse_args()

    props_dir = args.output_dir / "props"
    colliders_dir = args.output_dir / "colliders"
    props_dir.mkdir(parents=True, exist_ok=True)
    colliders_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint from {args.config}...")
    _, pipeline, _, _ = eval_setup(args.config, test_mode="inference")
    model = pipeline.model

    means_t = model.means.detach()
    means = means_t.cpu().numpy()
    scales = model.scales.detach().cpu().numpy()
    quats = model.quats.detach().cpu().numpy()
    opacities_t = model.opacities.detach()
    opacities = opacities_t.cpu().numpy()
    f_dc = model.features_dc.detach().cpu().numpy()
    f_rest = model.features_rest.detach().cpu().numpy() if hasattr(model, "features_rest") else None

<<<<<<< Updated upstream
    vis_mask = (1.0 / (1.0 + np.exp(-opacities.squeeze()))) > 0.05
=======
    vis_mask = (torch.sigmoid(opacities_t).squeeze(-1) > 0.05).cpu().numpy()
>>>>>>> Stashed changes
    print(f"Total Gaussians: {len(means)} | Visible (>0.05 opacity): {vis_mask.sum()}")

    print(f"Querying GARField affinity field at scale={args.scale}...")
    vis_mask_t = torch.from_numpy(vis_mask).to(means_t.device)
    features = query_affinity_features(pipeline, means_t[vis_mask_t], args.scale)

    vis_labels = cluster_with_downsampling(
        means[vis_mask],
        features,
        scale=args.scale,
        min_cluster_size=args.min_cluster_size,
        max_cluster_points=args.max_cluster_points,
    )

    full_labels = np.full(len(means), -1, dtype=np.int32)
    full_labels[vis_mask] = vis_labels

    # Only include visible unclustered Gaussians in the static room shell
    static_mask = np.zeros(len(means), dtype=bool)
    static_mask[(full_labels == -1) & vis_mask] = True

    manifest = {"scale": args.scale, "props": []}
    prop_idx = 0

    for cid in sorted(set(vis_labels)):
        if cid == -1:
            continue

        c_mask = full_labels == cid
        if int(c_mask.sum()) < args.min_cluster_size:
            static_mask |= c_mask
            continue

        c_pts = means[c_mask]
        # Use 2nd-98th percentile extents so stray floaters don't falsely reject valid props
        extents = np.percentile(c_pts, 98, axis=0) - np.percentile(c_pts, 2, axis=0)
        max_side = float(extents.max())

        if max_side > args.max_prop_extent or max_side < args.min_prop_extent:
            static_mask |= c_mask
            continue

        prop_idx += 1
        prop_name = f"prop_{prop_idx:02d}"
        ply_path = props_dir / f"{prop_name}.ply"
        collider_path = colliders_dir / f"{prop_name}_collider.glb"

        save_gaussian_ply(
            ply_path,
            means[c_mask], scales[c_mask], quats[c_mask],
            opacities[c_mask], f_dc[c_mask],
            f_rest[c_mask] if f_rest is not None else None,
        )
        bbox_info = build_convex_collider(c_pts, collider_path)
        manifest["props"].append({
            "id": prop_name,
            "num_gaussians": int(c_mask.sum()),
            "ply": str(ply_path.relative_to(args.output_dir)),
            "collider": str(collider_path.relative_to(args.output_dir)),
            **bbox_info,
        })
        print(f"  Exported {prop_name}: {c_mask.sum()} gaussians, max_extent={max_side:.2f}")

    static_ply = args.output_dir / "static_room.ply"
    save_gaussian_ply(
        static_ply,
        means[static_mask], scales[static_mask], quats[static_mask],
        opacities[static_mask], f_dc[static_mask],
        f_rest[static_mask] if f_rest is not None else None,
    )
    print(f"Exported static_room.ply ({static_mask.sum()} gaussians)")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest with {len(manifest['props'])} props to {manifest_path}")


if __name__ == "__main__":
    main()

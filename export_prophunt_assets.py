import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh
from plyfile import PlyData, PlyElement
from nerfstudio.utils.eval_utils import eval_setup

# Prefer GPU HDBSCAN (cuml) if installed; fall back to CPU sklearn HDBSCAN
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

    # Flatten spherical harmonics
    f_dc_flat = f_dc.reshape(n, -1)
    f_rest_flat = f_rest.reshape(n, -1) if f_rest is not None else np.zeros((n, 0), dtype=np.float32)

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
    attrs = np.concatenate(
        [means, normals, f_dc_flat, f_rest_flat, opacities.reshape(n, 1), scales, quats],
        axis=1,
    )
    elements[:] = list(map(tuple, attrs))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


def build_convex_collider(points: np.ndarray, out_path: Path) -> dict:
    """Remove floater Gaussians and export a simplified convex hull collider (.glb)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
    clean_pts = np.asarray(pcd_clean.points)

    if len(clean_pts) < 10:
        clean_pts = points

    hull = trimesh.PointCloud(clean_pts).convex_hull
    hull.export(str(out_path))

    bounds = hull.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    return {
        "min_bound": bounds[0].tolist(),
        "max_bound": bounds[1].tolist(),
        "center": hull.centroid.tolist(),
        "extents": (bounds[1] - bounds[0]).tolist(),
    }


@torch.no_grad()
def query_affinity_features(pipeline, means_tensor: torch.Tensor, scale: float, batch_size: int = 65536):
    """Query GARField's scale-conditioned grouping field at all Gaussian centers."""
    grouping_field = pipeline.garfield_pipeline.model.grouping_field
    device = means_tensor.device
    feats = []

    for i in range(0, means_tensor.shape[0], batch_size):
        pts = means_tensor[i : i + batch_size]
        scale_tensor = torch.full((pts.shape[0], 1), scale, device=device)
        # Normalize positions to the field's spatial distortion if applicable
        hash_enc = grouping_field.get_hash(pts)
        f = grouping_field.get_mlp(hash_enc, scale_tensor)
        f = torch.nn.functional.normalize(f, dim=-1)
        feats.append(f.cpu().numpy())

    return np.concatenate(feats, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True, help="Path to garfield-gauss config.yml")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=0.35, help="GARField grouping scale (meters)")
    parser.add_argument("--min-cluster-size", type=int, default=400, help="Min Gaussians per valid cluster")
    parser.add_argument("--max-prop-extent", type=float, default=1.5, help="Max bounding-box side (m) for movable props")
    parser.add_argument("--min-prop-extent", type=float, default=0.08, help="Min bounding-box side (m) to filter noise")
    args = parser.parse_args()

    props_dir = args.output_dir / "props"
    colliders_dir = args.output_dir / "colliders"
    props_dir.mkdir(parents=True, exist_ok=True)
    colliders_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint from {args.config}...")
    _, pipeline, _, _ = eval_setup(args.config, test_mode="inference")
    model = pipeline.model

    # Extract raw Gaussian parameters
    means_t = model.means.detach()
    means = means_t.cpu().numpy()
    scales = model.scales.detach().cpu().numpy()
    quats = model.quats.detach().cpu().numpy()
    opacities = model.opacities.detach().cpu().numpy()
    f_dc = model.features_dc.detach().cpu().numpy()
    f_rest = model.features_rest.detach().cpu().numpy() if hasattr(model, "features_rest") else None

    # Filter out nearly transparent ghost Gaussians
    vis_mask = (1.0 / (1.0 + np.exp(-opacities.squeeze()))) > 0.05
    print(f"Total Gaussians: {len(means)} | Visible (>0.05 opacity): {vis_mask.sum()}")

    # Query GARField affinity features
    print(f"Querying GARField affinity field at scale={args.scale}...")
    features = query_affinity_features(pipeline, means_t[vis_mask], args.scale)

    # Cluster with HDBSCAN
    print(f"Running HDBSCAN ({'GPU cuml' if USING_CUML else 'CPU sklearn'})...")
    clusterer = HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        cluster_selection_epsilon=0.05,
        metric="euclidean",
    )
    vis_labels = clusterer.fit_predict(features)

    # Map labels back to full Gaussian array (-1 = noise / static shell)
    full_labels = np.full(len(means), -1, dtype=np.int32)
    full_labels[vis_mask] = vis_labels

    static_mask = np.zeros(len(means), dtype=bool)
    static_mask[full_labels == -1] = True

    manifest = {"scale": args.scale, "props": []}
    prop_idx = 0

    for cid in sorted(set(vis_labels)):
        if cid == -1:
            continue

        c_mask = full_labels == cid
        c_pts = means[c_mask]
        extents = c_pts.max(axis=0) - c_pts.min(axis=0)
        max_side = float(extents.max())

        # Heuristic: very large clusters are walls/floors/tables -> merge into static shell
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
        print(f"  Exported {prop_name}: {c_mask.sum()} gaussians, max_extent={max_side:.2f}m")

    # Export remaining architecture as static_room.ply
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
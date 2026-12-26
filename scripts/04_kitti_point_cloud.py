# Load verified sample
from google.colab import drive
from pathlib import Path
import json, hashlib, time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree
from PIL import Image
import matplotlib.pyplot as plt

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
stage2 = json.loads(
    (ROOT/"outputs/stage02_status.json").read_text()
)
stage3 = json.loads(
    (ROOT/"outputs/stage03_status.json").read_text()
)
assert stage2["stage_02"] == "PASS"
assert stage3["stage_03"] == "NUMERICAL_CHECKS_PASS"
CACHE = Path(stage2["sample_cache"])
OUT = ROOT/"outputs/kitti"/CACHE.name/"point_cloud"
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads(
    (CACHE/"manifest.json").read_text()
)
ids = manifest["ids"]
assert len(ids) == stage3["frames"]
VOXELS = [0.10, 0.20, 0.40, 0.80]
SEED = 42

# Read data and clean XYZ


def verified_bytes(kind, fid, ext):
    p = CACHE/"training"/kind/(fid+ext)
    data = p.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == manifest["records"][kind][fid]["sha256"]
    )
    return data


def load_cloud(fid):
    raw = np.frombuffer(
        verified_bytes("velodyne", fid, ".bin"),
        dtype="<f4"
    ).reshape(-1, 4)
    xyz = raw[:, :3].astype(np.float64)

    # Remove nonfinite points
    clean = xyz[np.isfinite(xyz).all(axis=1)]
    assert len(clean) > 0
    return len(raw), clean


def make_cloud(xyz):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    return pcd


def read_projection(fid):
    c = {}
    shapes = {
        "P2": (3, 4),
        "R0_rect": (3, 3),
        "Tr_velo_to_cam": (3, 4)
    }
    for line in verified_bytes(
        "calib", fid, ".txt"
    ).decode().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            if key in shapes:
                c[key] = np.array(
                    value.split(),
                    dtype=float
                ).reshape(shapes[key])

    assert set(c) == set(shapes)
    R4 = np.eye(4)
    T4 = np.eye(4)
    R4[:3, :3] = c["R0_rect"]
    T4[:3, :] = c["Tr_velo_to_cam"]
    from io import BytesIO
    with Image.open(
        BytesIO(verified_bytes("image_2", fid, ".png"))
    ) as im:
        width, height = im.size

    return c["P2"] @ R4 @ T4, width, height


def count_image_points(xyz, M, width, height):
    q = xyz @ M[:, :3].T + M[:, 3]
    front = (
        (q[:, 2] > 1e-6)
        & np.isfinite(q).all(axis=1)
    )
    uv = q[front, :2] / q[front, 2, None]
    return int((
        (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)

    ).sum())

# Verify downsampling
toy = np.array([
    [0., 0, 0],
    [.02, 0, 0],
    [2., 0, 0],
    [2.02, 0, 0]
])
toy_down = np.asarray(
    make_cloud(toy).voxel_down_sample(0.5).points
)
assert len(toy_down) == 2
np.testing.assert_allclose(
    np.sort(toy_down[:, 0]),
    [0.01, 2.01],
    atol=1e-8
)
print("Voxel centroid test: PASS")

# Compare voxel sizes
rows = []
preview = {}
rng = np.random.default_rng(SEED)
for i, fid in enumerate(ids):
    n_raw, xyz = load_cloud(fid)
    M, width, height = read_projection(fid)
    base_image_count = count_image_points(
        xyz, M, width, height
    )
    assert base_image_count > 0
    source = make_cloud(xyz)
    sample = xyz[rng.choice(
        len(xyz),
        size=min(5000, len(xyz)),
        replace=False
    )]
    for voxel in [0.0] + VOXELS:
        if voxel == 0.0:
            # Original cleaned cloud
            reduced = xyz
            elapsed = 0.0
            distances = np.zeros(len(sample))
        else:
            start = time.perf_counter()
            down = source.voxel_down_sample(voxel)
            reduced = np.asarray(down.points).copy()
            elapsed = (
                time.perf_counter()-start
            ) * 1000
            assert 0 < len(reduced) <= len(xyz)

            # Original points -> nearest reduced point
            distances, _ = cKDTree(reduced).query(
                sample, k=1
            )

        in_image = count_image_points(
            reduced, M, width, height
        )
        rows.append({
            "frame_id": fid,
            "voxel_m": voxel,
            "raw_points": n_raw,
            "clean_points": len(xyz),
            "points_after": len(reduced),
            "retained_percent":
                100 * len(reduced) / len(xyz),

            "reduction_percent":
                100 * (1-len(reduced)/len(xyz)),

            "voxel_ms": elapsed,
            "nn_mean_m":
                float(distances.mean()),

            "nn_p95_m":
                float(np.percentile(distances, 95)),

            "in_image_points": in_image,
            "image_count_ratio_percent":
                100 * in_image / base_image_count
        })
        if i == 0:
            preview[voxel] = reduced.copy()

    if (i+1) % 10 == 0 or i+1 == len(ids):
        print(f"Processed {i+1}/{len(ids)} frames")

# Aggregate results
df = pd.DataFrame(rows)
df.to_csv(
    OUT/"voxel_per_frame.csv",
    index=False
)
summary = df.groupby(
    "voxel_m",
    as_index=False
).agg(
    mean_points=("points_after", "mean"),
    mean_reduction_percent=(
        "reduction_percent", "mean"
    ),
    median_voxel_ms=("voxel_ms", "median"),
    mean_nn_m=("nn_mean_m", "mean"),
    mean_frame_p95_m=("nn_p95_m", "mean"),
    worst_frame_p95_m=("nn_p95_m", "max"),
    mean_image_count_ratio_percent=(
        "image_count_ratio_percent", "mean"
    )
)
summary.to_csv(
    OUT/"voxel_summary.csv",
    index=False
)
print(summary.round(4).to_string(index=False))

# Compare point clouds visually
fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9),
    layout="constrained"
)
for ax, (voxel, xyz) in zip(
    axes.flat,
    preview.items()
):
    area = (
        (np.abs(xyz[:, 0]) <= 60)
        & (np.abs(xyz[:, 1]) <= 35)
    )
    p = xyz[area]
    sc = ax.scatter(
        p[:, 0],
        p[:, 1],
        c=p[:, 2],
        s=.5,
        cmap="viridis",
        vmin=-3,
        vmax=3
    )
    title = (
        "Clean baseline"
        if voxel == 0
        else f"Voxel {voxel:.2f} m"
    )
    ax.set(
        title=f"{title} | {len(xyz):,} points",
        xlabel="X (m)",
        ylabel="Y (m)",
        aspect="equal",
        xlim=(-60, 60),
        ylim=(-35, 35)
    )

axes.flat[-1].axis("off")
fig.colorbar(
    sc,
    ax=axes.ravel().tolist(),
    label="Z (m)",
    shrink=.8
)
fig.savefig(
    OUT/"voxel_bev_comparison.png",
    dpi=140
)
plt.show()
plt.close(fig)

# Plot quantitative analysis
fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8),
    layout="constrained"
)
x = summary.voxel_m
for ax, key, title, ylabel in [
    (
        axes[0, 0],
        "mean_reduction_percent",
        "Point reduction",
        "Reduction (%)"
    ),
    (
        axes[0, 1],
        "mean_frame_p95_m",
        "Geometry deviation",
        "Mean per-frame P95 (m)"
    ),
    (
        axes[1, 0],
        "median_voxel_ms",
        "Downsampling cost",
        "Median time (ms)"
    ),
    (
        axes[1, 1],
        "mean_image_count_ratio_percent",
        "Projected point-count ratio",
        "Ratio to baseline (%)"
    )

]:
    ax.plot(
        x,
        summary[key],
        marker="o"
    )
    ax.set(
        title=title,
        xlabel="Voxel size (m); 0 = baseline",
        ylabel=ylabel,
        xticks=x
    )
    ax.grid(alpha=.25)

fig.savefig(
    OUT/"voxel_tradeoffs.png",
    dpi=140
)
plt.show()
plt.close(fig)

# Save final report
report = {
    "stage_04": "CHECKS_PASS",
    "frames": len(ids),
    "voxel_sizes_m": VOXELS,
    "nn_sample_max_per_frame": 5000,
    "seed": SEED,
    "cleaning":
        "Remove nonfinite XYZ only; no ground removal or ROI crop",

    "reflectance":
        "Not used in XYZ-only voxel experiment",

    "results":
        summary.to_dict(orient="records"),

    "selected_voxel":
        "PENDING_ANALYSIS",

    "true_depth_error":
        "NOT_MEASURED",

    "verified_at_utc":
        datetime.now(timezone.utc).isoformat()
}
text = json.dumps(report, indent=2)
(OUT/"stage04_status.json").write_text(text)
(ROOT/"outputs/stage04_status.json").write_text(text)
print(text)
print("STAGE 04 CHECKS: PASS")

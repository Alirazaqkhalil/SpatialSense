# Restore verified KITTI sample
from google.colab import drive
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from datetime import datetime, timezone

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
stage2 = json.loads(
    (ROOT/"outputs/stage02_status.json").read_text()
)
assert stage2["stage_02"] == "PASS"
CACHE = Path(stage2["sample_cache"])
DATA = Path(stage2["runtime_root"])
OUT = ROOT/"outputs/kitti"/CACHE.name/"projection"
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads(
    (CACHE/"manifest.json").read_text()
)
ids = manifest["ids"]
assert len(ids) == stage2["frames"]
for kind, ext in {
    "image_2": ".png",
    "velodyne": ".bin",
    "calib": ".txt"
}.items():
    for fid in ids:
        rel = Path("training")/kind/(fid+ext)
        saved = (CACHE/rel).read_bytes()
        expected = manifest["records"][kind][fid]["sha256"]
        assert hashlib.sha256(saved).hexdigest() == expected
        dest = DATA/rel
        if (
            not dest.exists()
            or hashlib.sha256(dest.read_bytes()).hexdigest() != expected
        ):
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name+".part")
            tmp.write_bytes(saved)
            tmp.replace(dest)

# Read RGB, LiDAR and calibration


def read_frame(fid):
    with Image.open(DATA/f"training/image_2/{fid}.png") as im:
        rgb = np.array(im.convert("RGB"))

    points = np.fromfile(
        DATA/f"training/velodyne/{fid}.bin",
        dtype="<f4"
    ).reshape(-1, 4)
    assert np.isfinite(points).all() and len(points)>0
    calib = {}
    shapes = {
        "P2": (3, 4),
        "R0_rect": (3, 3),
        "Tr_velo_to_cam": (3, 4)
    }
    for line in (
        DATA/f"training/calib/{fid}.txt"
    ).read_text().splitlines():
        if ":" in line:
            key, values = line.split(":", 1)
            if key in shapes:
                calib[key] = np.array(
                    values.split(),
                    dtype=np.float64
                ).reshape(shapes[key])

    assert set(calib) == set(shapes)
    assert np.allclose(
        calib["P2"][2, :3],
        [0, 0, 1],
        atol=1e-8
    )
    for R in (
        calib["R0_rect"],
        calib["Tr_velo_to_cam"][:, :3]
    ):
        assert np.allclose(
            R.T @ R,
            np.eye(3),
            atol=1e-4
        )
        assert np.isclose(
            np.linalg.det(R),
            1,
            atol=1e-4
        )

    return rgb, points, calib

# LiDAR -> rectified camera -> image


def project_lidar(xyz, calib, image_shape, shift_x=0.0):
    P = calib["P2"]
    R0 = calib["R0_rect"]
    Tr = calib["Tr_velo_to_cam"]
    xyz = np.asarray(xyz, dtype=np.float64)

    # Transform into reference camera coordinates
    camera = xyz @ Tr[:, :3].T + Tr[:, 3]

    # Rectification
    rect = camera @ R0.T

    # Controlled calibration sensitivity experiment
    rect[:, 0] += shift_x

    # Project into homogeneous image coordinates
    h = rect @ P[:, :3].T + P[:, 3]
    depth = h[:, 2]
    uv = np.full((len(xyz), 2), np.nan)
    front = (
        (depth > 1e-6)
        & np.isfinite(h).all(axis=1)
    )

    # Perspective division
    uv[front] = h[front, :2] / depth[front, None]
    height, width = image_shape[:2]

    # Keep points inside image boundaries
    valid = (
        front
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )
    return uv, depth, valid

# Verify using known example
test_calib = {
    "P2": np.array([
        [800., 0, 320, 0],
        [0, 800, 240, 0],
        [0, 0, 1, 0]
    ]),
    "R0_rect": np.eye(3),
    "Tr_velo_to_cam": np.hstack([
        np.eye(3),
        np.zeros((3, 1))
    ])
}
test_xyz = np.array([
    [1., .5, 10.],
    [0, 0, -1.],
    [20, 0, 1.]
])
uv, z, ok = project_lidar(
    test_xyz,
    test_calib,
    (480, 640)
)
np.testing.assert_allclose(
    uv[0],
    [400, 280]
)
np.testing.assert_array_equal(
    ok,
    [True, False, False]
)
print("Known pixel / filtering tests: PASS")

# Project all frames and evaluate
rows = []
for fid in ids:
    rgb, points, c = read_frame(fid)
    xyz = points[:, :3]
    start = time.perf_counter()
    uv, depth, valid = project_lidar(
        xyz,
        c,
        rgb.shape
    )
    elapsed = (time.perf_counter()-start)*1000
    assert valid.any(), f"No visible points in {fid}"

    # Numerical cross-check using full homogeneous matrices
    R4 = np.eye(4)
    R4[:3, :3] = c["R0_rect"]
    T4 = np.eye(4)
    T4[:3, :] = c["Tr_velo_to_cam"]
    M = c["P2"] @ R4 @ T4
    v = xyz[valid].astype(np.float64)
    homogeneous = np.column_stack([
        v,
        np.ones(len(v))
    ])
    q = homogeneous @ M.T
    uv_ref = q[:, :2] / q[:, 2, None]
    residual = np.linalg.norm(
        uv[valid]-uv_ref,
        axis=1
    )
    assert residual.max() < 1e-6

    # Sensitivity experiment: 10 cm translation error
    uv_shift, _, valid_shift = project_lidar(
        xyz,
        c,
        rgb.shape,
        shift_x=0.10
    )
    common = valid & valid_shift
    assert common.any()
    displacement = np.linalg.norm(
        uv[common]-uv_shift[common],
        axis=1
    )
    rows.append({
        "frame_id": fid,
        "lidar_points": len(points),
        "visible_points": int(valid.sum()),
        "visible_percent": 100*valid.mean(),
        "projection_ms": elapsed,
        "consistency_rmse_px": float(
            np.sqrt(np.mean(residual**2))
        ),
        "consistency_max_px": float(
            residual.max()
        ),
        "shift_10cm_mean_px": float(
            displacement.mean()
        ),
        "shift_10cm_common_points": int(
            common.sum()
        )
    })

df = pd.DataFrame(rows)
df.to_csv(
    OUT/"projection_metrics.csv",
    index=False
)

# Visualize projected LiDAR
for fid in ids[:3]:
    rgb, points, c = read_frame(fid)
    uv, depth, valid = project_lidar(
        points[:, :3],
        c,
        rgb.shape
    )
    take = np.flatnonzero(valid)

    # Draw distant points first
    take = take[np.argsort(depth[take])[::-1]]
    fig, ax = plt.subplots(
        figsize=(15, 5),
        layout="constrained"
    )
    ax.imshow(rgb)
    sc = ax.scatter(
        uv[take, 0],
        uv[take, 1],
        c=depth[take],
        s=2,
        cmap="turbo_r",
        vmin=0,
        vmax=80,
        alpha=.8
    )
    ax.set_xlim(0, rgb.shape[1])
    ax.set_ylim(rgb.shape[0], 0)
    ax.axis("off")
    ax.set_title(
        f"KITTI {fid} | projected {len(take):,} LiDAR points"
    )
    fig.colorbar(
        sc,
        ax=ax,
        label="Camera depth Z (m)",
        extend="max"
    )
    fig.savefig(
        OUT/f"{fid}_projection.png",
        dpi=150
    )
    plt.show()
    plt.close(fig)

# Plot quantitative analysis
fig, ax = plt.subplots(
    1, 2,
    figsize=(12, 4),
    layout="constrained"
)
ax[0].hist(
    df["visible_percent"],
    bins=12,
    color="#3278b8"
)
ax[0].set(
    title="Points inside RGB image",
    xlabel="Percentage of LiDAR points",
    ylabel="Frames"
)
ax[1].hist(
    df["shift_10cm_mean_px"],
    bins=12,
    color="#e58b35"
)
ax[1].set(
    title="Calibration sensitivity: +10 cm in camera X",
    xlabel="Mean pixel displacement",
    ylabel="Frames"
)
fig.savefig(
    OUT/"projection_analysis.png",
    dpi=150
)
plt.show()
plt.close(fig)

# Save final report
report = {
    "stage_03": "NUMERICAL_CHECKS_PASS",
    "dataset": stage2["dataset"],
    "frames": len(df),
    "mean_visible_points": float(
        df.visible_points.mean()
    ),
    "mean_visible_percent": float(
        df.visible_percent.mean()
    ),
    "median_projection_ms": float(
        df.projection_ms.median()
    ),
    "max_consistency_residual_px": float(
        df.consistency_max_px.max()
    ),
    "mean_frame_rmse_consistency_px": float(
        df.consistency_rmse_px.mean()
    ),
    "mean_frame_shift_10cm_px": float(
        df.shift_10cm_mean_px.mean()
    ),
    "true_reprojection_error":
        "NOT_MEASURED_NO_PIXEL_CORRESPONDENCES",

    "visual_alignment": "PENDING_REVIEW",
    "verified_at_utc":
        datetime.now(timezone.utc).isoformat()
}
(OUT/"stage03_status.json").write_text(
    json.dumps(report, indent=2)
)
(ROOT/"outputs/stage03_status.json").write_text(
    json.dumps(report, indent=2)
)
print(df.describe().round(6).to_string())
print(json.dumps(report, indent=2))
print("STAGE 03 NUMERICAL CHECKS: PASS")

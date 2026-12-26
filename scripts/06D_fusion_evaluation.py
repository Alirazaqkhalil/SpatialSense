# SpatialSense — Stage 06D
# Final Fusion Evaluation & 3D Viewer
from google.colab import drive
from pathlib import Path
from collections import Counter
from io import BytesIO
import hashlib, json, time, sys, subprocess
import importlib.util
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from IPython.display import display

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
OUT = ROOT / "outputs"


def read_json(p):
    return json.loads(Path(p).read_text())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def atomic(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(p)


def save_json(p, obj):
    atomic(
        p,
        json.dumps(obj, indent=2, allow_nan=False).encode()
    )


def verified(p, expected):
    data = p.read_bytes()
    assert sha(data) == expected, (
        f"Checksum mismatch: {p}"
    )
    return data

# Load the frozen model and test split
a, d, f, g, c = [
    read_json(OUT / f"stage{s}_status.json")
    for s in ("05a", "05d", "06a", "06b", "06c")
]
assert (
    a["stage_05A"]
    == d["stage_05D"]
    == f["stage_06A"]
    == "PASS"
)
assert (
    g["stage_06B"]
    == c["stage_06C"]
    == "CHECKS_PASS"
)
assert g["split"] == c["split"] == "val"
assert not c["test_used"]
policy = read_json(c["frozen_config"])
assert policy["selection_split"] == "val"
assert not policy["test_used"]
assert (
    policy["method"]
    == c["selected_method"]
    == "median_all"
)
assert (
    policy["weights_sha256"]
    == d["weights_sha256"]
    == g["weights_sha256"]
)
assert policy["association_identity"] == g["identity"]
assert (
    policy["matching_iou"]
    == d["fixed_threshold"]["matching_iou"]
    == 0.5
)
assert sha(
    Path(d["weights"]).read_bytes()
) == d["weights_sha256"]

# Load the exact localization functions saved in Stage 06C
kernel = verified(
    Path(policy["kernel"]),
    policy["kernel_sha256"]
)
exec(
    compile(
        kernel,
        str(policy["kernel"]),
        "exec"
    )
)
method = policy["method"]
params = policy["parameters"]
names = a["classes"]
assert names == [
    "Car",
    "Pedestrian",
    "Cyclist"
]
splits = read_json(
    a["split_manifest"]
)["splits"]
ids = sorted(splits["test"])
assert len(ids) == len(set(ids)) == 250
assert not set(ids) & set(
    splits["val"] + splits["train"]
)
source = Path(a["cache"])
fusion = Path(f["fusion_cache"])
sm = read_json(
    source / "download_manifest.json"
)
fm = read_json(
    f["manifest"]
)
assert set(fm["splits"]["test"]) == set(ids)

# Previously saved test predictions
pred = pd.read_csv(
    d["predictions_csv"],
    dtype={"frame_id": str}
)
frames = pd.read_csv(
    d["frames_csv"],
    dtype={"frame_id": str}
).set_index("frame_id")
matched = pd.read_csv(
    f["matched_frames_csv"],
    dtype={"frame_id": str}
)
test_frames = matched[
    matched.split == "test"
].set_index("frame_id")
assert frames.index.is_unique
assert test_frames.index.is_unique
assert (
    set(frames.index)
    == set(test_frames.index)
    == set(ids)
)
assert set(pred.frame_id) <= set(ids)
assert len(pred) == d["prediction_count"]
assert not pred.duplicated([
    "frame_id",
    "detection_id"
]).any()
assert int(
    frames.detection_count.sum()
) == len(pred)
groups = {
    fid: q.sort_values("detection_id")
    for fid, q in pred.groupby("frame_id")
}
res = (
    OUT
    / "kitti/fusion_val250_test250_seed42"
    / "final_test"
)
res.mkdir(parents=True, exist_ok=True)

# Experiment settings
# Each condition: (voxel size, camera X translation error)
VARIANTS = {
    "raw": (0.0, 0.0),
    "voxel_0.10": (0.10, 0.0),
    "voxel_0.20": (0.20, 0.0),
    "calib_x_plus_10cm": (0.0, 0.10)
}
if importlib.util.find_spec("open3d") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "open3d==0.20.0"
    ])

import open3d as o3d

assert o3d.__version__ == "0.20.0", (
    "Use Stage 04 Open3D version."
)
if importlib.util.find_spec("plotly") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "plotly==5.24.1"
    ])

import plotly.graph_objects as go

# Geometry Functions


def downsample(xyz, size):
    if size == 0:
        return xyz

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(
        xyz.astype(np.float64)
    )
    reduced = cloud.voxel_down_sample(size)
    return np.asarray(
        reduced.points
    ).copy()


def matrices(cal):
    keys = {}
    for line in cal.decode().splitlines():
        k, sep, v = line.partition(":")
        if sep and k in (
            "P2",
            "R0_rect",
            "Tr_velo_to_cam"
        ):
            keys[k] = np.array(
                v.split(),
                dtype=float
            )

    P = keys["P2"].reshape(3, 4)
    R = keys["R0_rect"].reshape(3, 3)
    T = keys["Tr_velo_to_cam"].reshape(3, 4)
    assert all(
        np.isfinite(x).all()
        for x in (P, R, T)
    )
    return P, R, T


def project(xyz, P, R, T, w, h, shift=0.):
    # LiDAR coordinates -> Rectified camera coordinates
    rect = (
        xyz @ T[:, :3].T + T[:, 3]
    ) @ R.T

    # Deliberate calibration perturbation
    rect[:, 0] += shift

    # Rectified camera coordinates -> Image
    q = rect @ P[:, :3].T + P[:, 3]
    ok = (
        (rect[:, 2] > 0)
        & (q[:, 2] > 1e-8)
        & np.isfinite(q).all(axis=1)
    )
    uv = q[ok, :2] / q[ok, 2:3]
    rect = rect[ok]
    keep = (
        (uv >= 0) & (uv < [w, h])
    ).all(axis=1)
    return uv[keep], rect[keep]


def read_gt(fid, w, h):
    label = verified(
        source / "training/label_2" / f"{fid}.txt",
        sm["label_2"][fid]["sha256"]
    )
    gt = []
    for j, line in enumerate(
        label.decode().splitlines()
    ):
        v = line.split()
        if not v or v[0] not in names:
            continue

        assert len(v) == 15
        assert np.isfinite(
            np.array(v[1:], float)
        ).all()
        box = np.clip(
            np.array(v[4:8], float),
            0,
            [w, h, w, h]
        )
        dim = np.array(v[8:11], float)
        loc = np.array(v[11:14], float)
        assert (box[2:] > box[:2]).all()
        assert (dim > 0).all()
        assert loc[2] > 0
        gt.append({
            "gt_id": j,
            "class_id": names.index(v[0]),
            "box": box,
            "center": gt_center(loc, dim[0])
        })

    return gt

# Numerical Tests
p = np.array([
    [0.0, 0.0, 2.0],
    [0.01, 0.01, 2.0]
])
assert np.allclose(
    downsample(p, 0.1),
    [[0.005, 0.005, 2.0]]
)
P = np.array([
    [100., 0., 50., -10.],
    [0., 100., 40., 0.],
    [0., 0., 1., 0.]
])
R = np.eye(3)
T = np.column_stack((
    R,
    np.zeros(3)
))
u, x = project(
    p[:1], P, R, T, 100, 80
)
v, y = project(
    p[:1], P, R, T, 100, 80, 0.1
)
assert np.allclose(
    v-u,
    [[5., 0.]]
)
assert np.allclose(
    y-x,
    [[0.1, 0., 0.]]
)
print(
    "Voxel centroid / projection / "
    "calibration perturbation tests: PASS"
)

# Held-out evaluation
rows = []
times = []
gt_rows = []
counts = Counter()
preview = None
for i, fid in enumerate(ids, 1):
    w = int(frames.loc[fid, "width"])
    h = int(frames.loc[fid, "height"])
    assert (w, h) == (
        int(test_frames.loc[fid, "width"]),
        int(test_frames.loc[fid, "height"])
    )
    q = groups.get(
        fid,
        pred.iloc[:0]
    )
    assert len(q) == int(
        frames.loc[fid, "detection_count"]
    )
    assert q.detection_id.tolist() == list(
        range(len(q))
    )
    boxes = q[[
        "x1",
        "y1",
        "x2",
        "y2",
        "confidence",
        "class_id"
    ]].to_numpy(dtype=float)
    assert np.isfinite(boxes).all()
    assert np.isin(
        boxes[:, 5],
        range(3)
    ).all()
    assert q.class_name.tolist() == [
        names[int(k)]
        for k in boxes[:, 5]
    ]
    boxes[:, :4] = np.clip(
        boxes[:, :4],
        0,
        [w, h, w, h]
    )
    assert (
        boxes[:, 2:4] > boxes[:, :2]
    ).all()
    assert (
        (boxes[:, 4] >= 0.25-1e-6)
        & (boxes[:, 4] <= 1)
    ).all()

    # Load verified LiDAR scan
    raw = verified(
        fusion
        / "training/velodyne"
        / f"{fid}.bin",
        fm["records"]["velodyne"][fid]["sha256"]
    )
    pts = np.frombuffer(
        raw,
        dtype="<f4"
    ).reshape(-1, 4)[:, :3]
    assert len(pts) == int(
        test_frames.loc[fid, "lidar_points"]
    )
    pts = pts[
        np.isfinite(pts).all(axis=1)
    ].astype(np.float64)

    # Read calibration
    cal = verified(
        fusion / "training/calib" / f"{fid}.txt",
        fm["records"]["calib"][fid]["sha256"]
    )
    P, R, T = matrices(cal)

    # A. Run the four fixed experiment conditions
    estimates = {}
    scene = None
    for variant, (voxel, shift) in VARIANTS.items():
        t = time.perf_counter()
        reduced = downsample(
            pts,
            voxel
        )
        voxel_ms = (
            (time.perf_counter() - t) * 1000
            if voxel else 0.
        )
        t = time.perf_counter()
        uv, xyz = project(
            reduced,
            P, R, T,
            w, h,
            shift
        )
        project_ms = (
            time.perf_counter() - t
        ) * 1000
        t = time.perf_counter()
        result = []

        # Associate LiDAR points and estimate position
        for box in boxes:
            mask = np.all(
                (uv >= box[:2])
                & (uv < box[2:4]),
                axis=1
            )
            pos, n = estimate_position(
                method,
                xyz[mask],
                uv[mask],
                box,
                params
            )
            result.append((
                pos,
                n,
                int(mask.sum())
            ))

        assoc_ms = (
            time.perf_counter() - t
        ) * 1000
        estimates[variant] = result
        times.append([
            fid,
            variant,
            len(pts),
            len(reduced),
            len(uv),
            voxel_ms,
            project_ms,
            assoc_ms,
            voxel_ms
            + project_ms
            + assoc_ms
        ])

        # Use reduced scene for viewing only
        if variant == "voxel_0.20":
            scene = xyz

    # B. Evaluate using Ground Truth
    gt = read_gt(fid, w, h)
    assert len(gt) == int(
        frames.loc[fid, "gt_count"]
    )
    counts.update(
        names[t["class_id"]]
        for t in gt
    )
    matches = greedy_match(
        boxes,
        gt,
        threshold=0.50
    )
    used = {
        j: k
        for k, (j, _) in matches.items()
    }
    for j, item in enumerate(gt):
        gt_rows.append([
            fid,
            item["gt_id"],
            names[item["class_id"]],
            *item["center"],
            used.get(j, -1)
        ])

    for variant, result in estimates.items():
        for j, (pos, n, candidates) in enumerate(result):
            ref = (
                gt[matches[j][0]]["center"]
                if j in matches
                else np.full(3, np.nan)
            )
            success = pos is not None
            p = (
                pos
                if success
                else np.full(3, np.nan)
            )
            err = p - ref
            rows.append([
                fid,
                j,
                variant,
                names[int(boxes[j, 5])],
                boxes[j, 4],
                *boxes[j, :4],
                candidates,
                n,
                success,
                j in matches,
                gt[matches[j][0]]["gt_id"]
                if j in matches else -1,
                *p,
                *ref,
                err[2],
                abs(err[2]),
                abs(
                    np.linalg.norm(p)
                    - np.linalg.norm(ref)
                ),
                np.linalg.norm(err)
            ])

    # Select first eligible frame for visualization only
    if preview is None and any(
        p is not None
        for p, _, _ in estimates["raw"]
    ):
        preview = (
            fid,
            scene,
            gt
        )

    if i % 25 == 0:
        print(
            f"Test: {i}/250",
            flush=True
        )

# Save detail tables
assert dict(counts) == (
    a["class_counts"]["test"]
)
assert len(rows) == (
    len(pred) * len(VARIANTS)
)
detail = pd.DataFrame(
    rows,
    columns=[
        "frame_id",
        "detection_id",
        "variant",
        "class_name",
        "confidence",
        "x1", "y1", "x2", "y2",
        "candidate_count",
        "used_points",
        "success",
        "matched",
        "gt_id",
        "est_x",
        "est_y",
        "est_z",
        "gt_x",
        "gt_y",
        "gt_z",
        "depth_bias_m",
        "depth_abs_m",
        "distance_abs_m",
        "position_error_m"
    ]
)
gt_df = pd.DataFrame(
    gt_rows,
    columns=[
        "frame_id",
        "gt_id",
        "class_name",
        "gt_x",
        "gt_y",
        "gt_z",
        "matched_detection_id"
    ]
)
timing = pd.DataFrame(
    times,
    columns=[
        "frame_id",
        "variant",
        "raw_points",
        "retained_points",
        "visible_points",
        "voxel_ms",
        "projection_ms",
        "association_estimation_ms",
        "geometry_ms"
    ]
)
assert len(gt_df) == d["gt_objects"]
assert len(timing) == (
    250 * len(VARIANTS)
)
assert not detail.duplicated([
    "frame_id",
    "detection_id",
    "variant"
]).any()
raw = detail[
    detail.variant == "raw"
]
assert raw[
    raw.matched
].duplicated([
    "frame_id",
    "gt_id"
]).sum() == 0
detail.to_csv(
    res / "test_localization_details.csv",
    index=False
)
gt_df.to_csv(
    res / "test_ground_truth_centers.csv",
    index=False
)
timing.to_csv(
    res / "test_processing_times.csv",
    index=False
)

# Test metrics
summary = []
for variant in VARIANTS:
    for name in ["All"] + names:
        q = detail[
            detail.variant == variant
        ]
        n_gt = (
            len(gt_df)
            if name == "All"
            else counts[name]
        )
        if name != "All":
            q = q[
                q.class_name == name
            ]

        e = q[
            q.matched & q.success
        ]
        n_match = int(
            q.matched.sum()
        )
        summary.append({
            "variant": variant,
            "class_name": name,
            "gt_objects": n_gt,
            "detections": len(q),
            "matched_2d": n_match,
            "estimates": int(
                q.success.sum()
            ),
            "matched_estimates": len(e),
            "detection_support_pct": (
                100 * q.success.mean()
                if len(q) else None
            ),
            "gt_localized_pct": (
                100 * len(e) / n_gt
                if n_gt else None
            ),
            "gt_within_1m_pct": (
                100 * (
                    e.position_error_m <= 1
                ).sum() / n_gt
                if n_gt else None
            ),
            "gt_within_2m_pct": (
                100 * (
                    e.position_error_m <= 2
                ).sum() / n_gt
                if n_gt else None
            ),
            "depth_mae_m": (
                e.depth_abs_m.mean()
            ),
            "depth_rmse_m": np.sqrt(
                (e.depth_abs_m**2).mean()
            ),
            "depth_bias_m": (
                e.depth_bias_m.mean()
            ),
            "distance_mae_m": (
                e.distance_abs_m.mean()
            ),
            "position_mae_m": (
                e.position_error_m.mean()
            ),
            "position_rmse_m": np.sqrt(
                (e.position_error_m**2).mean()
            ),
            "position_p90_m": (
                e.position_error_m.quantile(.9)
            )
        })

summary = pd.DataFrame(summary)
summary.to_csv(
    res / "test_metrics.csv",
    index=False
)
overall = summary[
    summary.class_name == "All"
].set_index("variant")

# Processing time and point reduction
ts = timing.groupby(
    "variant",
    sort=False
)[[
    "voxel_ms",
    "projection_ms",
    "association_estimation_ms",
    "geometry_ms"
]].median()
ts["mean_point_reduction_pct"] = (
    timing.assign(
        reduction=100 * (
            1 - timing.retained_points
            / timing.raw_points
        )
    )
    .groupby("variant")
    .reduction.mean()
)
ts.to_csv(
    res / "stress_timings.csv"
)

# Paired stress tests
paired = []
base = raw[
    raw.matched & raw.success
].set_index([
    "frame_id",
    "detection_id"
])
assert len(base) > 0
for variant in VARIANTS:
    q = detail[
        (detail.variant == variant)
        & detail.matched
        & detail.success
    ].set_index([
        "frame_id",
        "detection_id"
    ])
    pair = base.index.intersection(
        q.index
    )
    paired.append({
        "variant": variant,
        "common_matches": len(pair),
        "raw_position_mae_m": (
            base.loc[
                pair,
                "position_error_m"
            ].mean()
        ),
        "variant_position_mae_m": (
            q.loc[
                pair,
                "position_error_m"
            ].mean()
        ),
        "delta_position_mae_m": (
            q.loc[
                pair,
                "position_error_m"
            ]
            - base.loc[
                pair,
                "position_error_m"
            ]
        ).mean()
    })

paired = pd.DataFrame(paired)
paired.to_csv(
    res / "paired_stress_comparison.csv",
    index=False
)
print("\nHeld-out test (raw) by class:")
print(
    summary[
        summary.variant == "raw"
    ].round(4).to_string(index=False)
)
print("\nStress comparison (paired with raw):")
print(
    paired.round(4).to_string(index=False)
)
print("\nGeometry timings (ms) and point reduction:")
print(
    ts.round(4).to_string()
)

# Plot experiment results


def save_fig(fig, p):
    buf = BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=140,
        bbox_inches="tight"
    )
    atomic(
        p,
        buf.getvalue()
    )
    plt.close(fig)

fig, ax = plt.subplots(
    1, 2,
    figsize=(14, 4.5)
)
overall[[
    "depth_mae_m",
    "distance_mae_m",
    "position_mae_m"
]].plot.bar(
    ax=ax[0],
    rot=15
)
ax[0].set(
    ylabel="Error (m)",
    title="Held-out successful matches"
)
overall[[
    "gt_localized_pct",
    "gt_within_1m_pct",
    "gt_within_2m_pct"
]].plot.bar(
    ax=ax[1],
    rot=15
)
ax[1].set(
    ylabel="Fraction of all GT (%)",
    ylim=(0, 105),
    title="Coverage and position accuracy"
)
fig.tight_layout()
save_fig(
    fig,
    res / "test_comparison.png"
)

# RGB and bird's-eye view
assert preview is not None
fid, scene, gt = preview
rgb = verified(
    source / "training/image_2" / f"{fid}.png",
    sm["image_2"][fid]["sha256"]
)
with Image.open(BytesIO(rgb)) as im:
    image = np.array(
        im.convert("RGB")
    )

q = raw[
    raw.frame_id == fid
]
e = q[q.success]
colors = {
    "Car": "#22c55e",
    "Pedestrian": "#f59e0b",
    "Cyclist": "#38bdf8"
}
fig, ax = plt.subplots(
    2, 1,
    figsize=(14, 9),
    gridspec_kw={
        "height_ratios": [1, 1.5]
    }
)

# RGB image with predictions
ax[0].imshow(image)
for r in q.itertuples():
    color = colors[r.class_name]
    ax[0].add_patch(
        Rectangle(
            (r.x1, r.y1),
            r.x2-r.x1,
            r.y2-r.y1,
            fill=False,
            ec=color,
            lw=1.6
        )
    )
    label = (
        f"{r.class_name} | Z {r.est_z:.1f} m"
        if r.success
        else f"{r.class_name} | no depth"
    )
    ax[0].text(
        r.x1,
        r.y1,
        label,
        color=color,
        fontsize=8,
        bbox={
            "fc": "black",
            "alpha": .7,
            "pad": 1
        }
    )

ax[0].set_title(
    f"Test frame {fid} — frozen predictions and depth"
)
ax[0].axis("off")

# Bird's-eye view
ax[1].scatter(
    scene[:, 0],
    scene[:, 2],
    s=.7,
    c="gray",
    alpha=.4
)
for name in names:
    p = e[
        e.class_name == name
    ]
    ax[1].scatter(
        p.est_x,
        p.est_z,
        s=45,
        c=colors[name],
        marker="x",
        label=name
    )

ax[1].scatter(
    0, 0,
    marker="^",
    c="black",
    s=60,
    label="Camera origin"
)
ax[1].set(
    xlabel="Camera X right (m)",
    ylabel="Camera Z forward (m)",
    title="BEV — estimated locations"
)
ax[1].set_aspect(
    "equal",
    adjustable="datalim"
)
ax[1].legend()
ax[1].grid(alpha=.2)
fig.tight_layout()
save_fig(
    fig,
    res / "test_scene_preview.png"
)

# Interactive 3D viewer
viewer = go.Figure()

# Point cloud
viewer.add_trace(
    go.Scatter3d(
        x=scene[:, 0],
        y=scene[:, 2],
        z=-scene[:, 1],
        mode="markers",
        name="Projected LiDAR (0.20 m viewer only)",
        marker=dict(
            size=1.5,
            color=scene[:, 2],
            colorscale="Viridis",
            opacity=.65
        )
    )
)

# Estimated object locations
for name in names:
    p = e[
        e.class_name == name
    ]
    texts = [
        f"{name} | range "
        f"{np.linalg.norm([r.est_x, r.est_y, r.est_z]):.1f} m"
        for r in p.itertuples()
    ]
    viewer.add_trace(
        go.Scatter3d(
            x=p.est_x,
            y=p.est_z,
            z=-p.est_y,
            mode="markers+text",
            text=texts,
            textposition="top center",
            marker=dict(
                size=6,
                color=colors[name]
            ),
            name=name
        )
    )

# Optional Ground Truth centers (hidden by default)
ref = np.array([
    t["center"]
    for t in gt
], dtype=float).reshape(-1, 3)
viewer.add_trace(
    go.Scatter3d(
        x=ref[:, 0],
        y=ref[:, 2],
        z=-ref[:, 1],
        mode="markers",
        marker=dict(
            size=5,
            color="white",
            symbol="diamond"
        ),
        name="GT centers (evaluation only)",
        visible="legendonly"
    )
)

# Camera origin
viewer.add_trace(
    go.Scatter3d(
        x=[0],
        y=[0],
        z=[0],
        mode="markers",
        marker=dict(
            size=7,
            color="red"
        ),
        name="Camera origin"
    )
)
viewer.update_layout(
    title=(
        f"SpatialSense | Frozen test frame "
        f"{fid} | {method}"
    ),
    height=720,
    template="plotly_dark",
    scene=dict(
        xaxis_title="X right (m)",
        yaxis_title="Z forward (m)",
        zaxis_title="-Y up (m)",
        aspectmode="data"
    )
)

# Save offline interactive viewer
atomic(
    res / "spatialsense_3d_viewer.html",
    viewer.to_html(
        include_plotlyjs=True,
        full_html=True
    ).encode()
)

# Save report
report = {
    "stage_06D": "CHECKS_PASS",
    "split": "test",
    "frames": len(ids),
    "detections": len(pred),
    "gt_objects": len(gt_df),
    "matched_2d": int(
        raw.matched.sum()
    ),
    "unmatched_detections": int(
        (~raw.matched).sum()
    ),
    "unmatched_gt": (
        len(gt_df)
        - int(raw.matched.sum())
    ),
    "selected_method": method,
    "frozen_config": c["frozen_config"],
    "kernel_sha256": policy["kernel_sha256"],
    "primary_raw_metrics": json.loads(
        summary[
            summary.variant == "raw"
        ].to_json(orient="records")
    ),
    "stress_metrics": json.loads(
        summary[
            summary.class_name == "All"
        ].to_json(orient="records")
    ),
    "paired_stress": json.loads(
        paired.to_json(orient="records")
    ),
    "timing": json.loads(
        ts.reset_index().to_json(
            orient="records"
        )
    ),
    "saved_yolo_inference_median_ms": float(
        frames.inference_ms.median()
    ),
    "test_tuning": False,
    "full_3d_detection": False,
    "true_reprojection_error": (
        "NOT_MEASURED_NO_PIXEL_CORRESPONDENCES"
    ),
    "scope": (
        "3D center estimates conditional on "
        "2D matched objects; stress tests "
        "do not change frozen policy"
    ),
    "details_csv": str(
        res / "test_localization_details.csv"
    ),
    "viewer_frame": fid,
    "viewer_html": str(
        res / "spatialsense_3d_viewer.html"
    ),
    "visual_review": "PENDING"
}
save_json(
    OUT / "stage06d_status.json",
    report
)
print(
    json.dumps(
        report,
        indent=2
    )
)
print(
    "\nSTAGE 06D CHECKS: PASS",
    flush=True
)

# Display saved results
for p in (
    "test_comparison.png",
    "test_scene_preview.png"
):
    with Image.open(res / p) as im:
        display(im.copy())

viewer.show()

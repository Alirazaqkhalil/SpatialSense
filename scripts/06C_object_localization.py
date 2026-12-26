# SpatialSense — Stage 06C
# 3D Object Localization
from google.colab import drive
from pathlib import Path
from io import BytesIO
from collections import Counter
import json, hashlib, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
OUT = ROOT / "outputs"


def read_json(p):
    return json.loads(Path(p).read_text())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def atomic(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_bytes(b)
    tmp.replace(p)


def save_json(p, obj):
    atomic(
        p,
        json.dumps(obj, indent=2, allow_nan=False).encode()
    )

# Check prerequisites
a, d, f, g = [
    read_json(OUT / f"stage{s}_status.json")
    for s in ("05a", "05d", "06a", "06b")
]
assert (
    a["stage_05A"]
    == d["stage_05D"]
    == f["stage_06A"]
    == "PASS"
)
assert g["stage_06B"] == "CHECKS_PASS"
assert g["split"] == "val"
assert not g["test_used"]
assert g["frames"] == 250
assert g["weights_sha256"] == d["weights_sha256"]
cfg = read_json(g["config"])
assert sha(
    json.dumps(cfg, sort_keys=True).encode()
) == g["identity"]
splits = read_json(a["split_manifest"])["splits"]
ids = sorted(splits["val"])
assert len(ids) == len(set(ids)) == 250
assert cfg["ids"] == ids
assert not set(ids) & set(
    splits["train"] + splits["test"]
)
names = a["classes"]
assert names == ["Car", "Pedestrian", "Cyclist"]
assert d["fixed_threshold"]["matching_iou"] == 0.5
cache = Path(g["frame_checkpoints"])
source = Path(a["cache"])
manifest = read_json(
    source / "download_manifest.json"
)
pred = pd.read_csv(
    g["associations_csv"],
    dtype={"frame_id": str}
)
frames = pd.read_csv(
    g["frames_csv"],
    dtype={"frame_id": str}
).set_index("frame_id")
assert frames.index.is_unique
assert set(frames.index) == set(ids)
assert (
    len(pred)
    == g["detections"]
    == int(frames.detection_count.sum())
)
assert not pred.duplicated([
    "frame_id",
    "detection_id"
]).any()
assert set(pred.frame_id) <= set(ids)
res = (
    OUT
    / "kitti/fusion_val250_test250_seed42"
    / "localization_val"
)
res.mkdir(parents=True, exist_ok=True)

# Experiment settings
PARAMS = {
    "min_points": 3,
    "center_fraction": 0.60,
    "depth_gap_m": 0.75,
    "cluster_min_fraction": 0.10
}
METHODS = [
    "median_all",
    "median_center",
    "depth_cluster"
]

# Frozen localization kernel
# Saved as a Python module for Stage 06D

KERNEL = '''import numpy as np

def estimate_position(method, xyz, uv, box, params):

    minimum = params["min_points"]

    points = xyz

    # Method 2 and Method 3:
    # Keep the central region of the bounding box

    if method in ("median_center", "depth_cluster"):

        center = (box[:2] + box[2:4]) / 2

        half = (
            (box[2:4] - box[:2])
            * params["center_fraction"]
            / 2
        )

        keep = np.all(
            (uv >= center-half)
            & (uv < center+half),
            axis=1
        )

        points = xyz[keep]

    # Reject insufficient LiDAR support

    if len(points) < minimum:

        return None, len(points)

    # Method 3: Depth clustering

    if method == "depth_cluster":

        points = points[
            np.argsort(points[:,2], kind="stable")
        ]

        breaks = np.flatnonzero(
            np.diff(points[:,2]) > params["depth_gap_m"]
        ) + 1

        clusters = np.split(points, breaks)

        support = max(
            minimum,
            int(np.ceil(
                params["cluster_min_fraction"] * len(points)
            ))
        )

        # Select nearest sufficiently supported cluster

        points = next(
            (c for c in clusters if len(c) >= support),
            None
        )

        if points is None:

            return None, 0

    elif method not in ("median_all", "median_center"):

        raise ValueError("Unknown estimator")

    # Estimate X, Y, Z using coordinate-wise median

    p = np.median(points, axis=0)

    return p, len(points)


def iou_xyxy(a, b):

    wh = np.maximum(
        0,
        np.minimum(a[2:4], b[2:4])
        - np.maximum(a[:2], b[:2])
    )

    inter = float(np.prod(wh))

    union = float(
        np.prod(a[2:4] - a[:2])
        + np.prod(b[2:4] - b[:2])
        - inter
    )

    return inter / union if union > 0 else 0.0


def greedy_match(boxes, gt, threshold=0.5):

    available = set(range(len(gt)))

    matches = {}

    for i in sorted(
        range(len(boxes)),
        key=lambda i: -boxes[i,4]
    ):

        candidates = [
            (
                iou_xyxy(boxes[i,:4], gt[j]["box"]),
                j
            )
            for j in sorted(available)
            if int(boxes[i,5]) == gt[j]["class_id"]
        ]

        score, j = max(
            candidates,
            default=(0., -1)
        )

        if j >= 0 and score >= threshold:

            available.remove(j)

            matches[i] = (j, score)

    return matches


def gt_center(bottom, height):

    return (
        np.asarray(bottom, dtype=float)
        - np.array([0., height/2, 0.])
    )
'''

# Preserve the exact reusable implementation
kernel_path = (
    ROOT
    / "src/perception/spatialsense_localization_v1.py"
)
if kernel_path.exists():
    assert kernel_path.read_text() == KERNEL, (
        "Existing version differs; preserve it "
        "and use a new version."
    )
else:
    atomic(kernel_path, KERNEL.encode())

exec(
    compile(
        KERNEL,
        str(kernel_path),
        "exec"
    )
)

# Numerical Unit Tests
z = np.array([
    10.0,
    10.1,
    10.2,
    30.0,
    30.1
])
xyz = np.column_stack((
    np.zeros(5),
    np.zeros(5),
    z
))
uv = np.array([
    [50, 50],
    [50, 51],
    [51, 50],
    [5, 5],
    [6, 6]
], dtype=float)
box = np.array([
    0, 0, 100, 100, 0.9, 0
])
for method in METHODS:
    pos, n = estimate_position(
        method,
        xyz,
        uv,
        box,
        PARAMS
    )
    assert np.isclose(
        pos[2],
        10.2 if method == "median_all" else 10.1
    )
    assert estimate_position(
        method,
        xyz[:2],
        uv[:2],
        box,
        PARAMS
    )[0] is None

gt = [{
    "class_id": 0,
    "box": box[:4]
}]
duplicate = np.array([
    box,
    box.copy(),
    box.copy()
])
duplicate[1, 4] = 0.8
duplicate[2, 4:] = [0.99, 1]
assert greedy_match(
    duplicate, gt
) == {0: (0, 1.)}
assert np.allclose(
    gt_center([2, 1.5, 10], 2),
    [2, 0.5, 10]
)
print(
    "Estimator / empty support / matching / "
    "GT center tests: PASS"
)

# Read labels for evaluation only


def read_gt(fid, w, h):
    p = (
        source
        / "training/label_2"
        / f"{fid}.txt"
    )
    raw = p.read_bytes()
    assert sha(raw) == (
        manifest["label_2"][fid]["sha256"]
    )
    gt = []
    for row, line in enumerate(
        raw.decode().splitlines()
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
        assert np.all(
            box[2:4] > box[:2]
        )
        dimensions = np.array(
            v[8:11],
            float
        )
        bottom = np.array(
            v[11:14],
            float
        )
        assert np.all(dimensions > 0)
        assert bottom[2] > 0
        gt.append({
            "gt_id": row,
            "class_id": names.index(v[0]),
            "box": box,
            "center": gt_center(
                bottom,
                dimensions[0]
            )
        })

    return gt

# Evaluate on validation data
# Estimate first, then evaluate against Ground Truth
rows = []
gt_rows = []
match_rows = []
gt_counts = Counter()
pred_groups = {
    fid: q.sort_values("detection_id")
    for fid, q in pred.groupby("frame_id")
}
for i, fid in enumerate(ids, 1):
    # Load previous point association results
    with np.load(
        cache / f"{fid}.npz",
        allow_pickle=False
    ) as z:
        assert str(
            z["identity"].item()
        ) == g["identity"]
        assert str(
            z["frame_id"].item()
        ) == fid
        w, h = map(int, z["size"])
        boxes, uv, xyz, o, m = [
            z[k]
            for k in (
                "boxes",
                "uv",
                "xyz_cam",
                "offsets",
                "members"
            )
        ]

    # Verify saved point associations
    assert len(boxes) == int(
        frames.loc[fid, "detection_count"]
    )
    assert uv.shape == (len(xyz), 2)
    assert xyz.shape[1] == 3
    assert np.isfinite(xyz).all()
    assert (xyz[:, 2] > 0).all()
    assert np.isfinite(uv).all()
    assert (
        (uv >= 0) & (uv < [w, h])
    ).all()
    assert len(o) == len(boxes) + 1
    assert o[0] == 0
    assert o[-1] == len(m)
    assert (np.diff(o) >= 0).all()
    assert m.dtype.kind in "iu"
    assert (
        (m >= 0) & (m < len(uv))
    ).all()
    q = pred_groups.get(
        fid,
        pred.iloc[:0]
    )
    assert q.detection_id.tolist() == list(
        range(len(boxes))
    )
    assert np.allclose(
        boxes,
        q[[
            "x1", "y1", "x2", "y2",
            "confidence", "class_id"
        ]].to_numpy()
    )
    assert np.array_equal(
        np.diff(o),
        q.candidate_count.to_numpy()
    )

    # A. Estimate object positions without Ground Truth
    estimates = {}
    for j, box in enumerate(boxes):
        ix = m[o[j]:o[j+1]]
        expected = np.flatnonzero(
            np.all(
                (uv >= box[:2])
                & (uv < box[2:4]),
                axis=1
            )
        )
        assert np.array_equal(
            ix, expected
        )
        for method in METHODS:
            t = time.perf_counter()
            position, n = estimate_position(
                method,
                xyz[ix],
                uv[ix],
                box,
                PARAMS
            )
            elapsed = (
                time.perf_counter() - t
            ) * 1000
            estimates[j, method] = (
                position,
                n,
                elapsed
            )

    # B. Read Ground Truth and match 2D detections
    gt = read_gt(fid, w, h)
    gt_counts.update(
        names[t["class_id"]]
        for t in gt
    )
    matches = greedy_match(
        boxes,
        gt,
        threshold=0.5
    )
    used = {
        j: i
        for i, (j, _) in matches.items()
    }
    for j, t in enumerate(gt):
        gt_rows.append([
            fid,
            t["gt_id"],
            names[t["class_id"]],
            *t["center"],
            used.get(j, -1)
        ])

    # C. Calculate localization errors
    for j, box in enumerate(boxes):
        item = (
            gt[matches[j][0]]
            if j in matches
            else None
        )
        ref = (
            item["center"]
            if item
            else np.full(3, np.nan)
        )
        if item:
            match_rows.append([
                fid,
                j,
                item["gt_id"],
                matches[j][1]
            ])

        for method in METHODS:
            position, n, elapsed = (
                estimates[j, method]
            )
            success = position is not None
            p = (
                position
                if success
                else np.full(3, np.nan)
            )
            err = p - ref
            depth_error = abs(err[2])
            distance_error = abs(
                np.linalg.norm(p)
                - np.linalg.norm(ref)
            )
            position_error = np.linalg.norm(
                err
            )
            rows.append([
                fid,
                j,
                names[int(box[5])],
                box[4],
                method,
                int(o[j+1] - o[j]),
                n,
                success,
                item is not None,
                item["gt_id"]
                if item else -1,
                matches[j][1]
                if item else np.nan,
                *p,
                *ref,
                err[2],
                depth_error,
                distance_error,
                position_error,
                elapsed
            ])

    if i % 25 == 0:
        print(
            f"Validation: {i}/250",
            flush=True
        )

# Save detail tables
assert dict(gt_counts) == (
    a["class_counts"]["val"]
)
assert len(rows) == (
    len(pred) * len(METHODS)
)
detail = pd.DataFrame(
    rows,
    columns=[
        "frame_id",
        "detection_id",
        "class_name",
        "confidence",
        "method",
        "candidate_count",
        "used_points",
        "success",
        "matched",
        "gt_id",
        "iou",
        "est_x",
        "est_y",
        "est_z",
        "gt_x",
        "gt_y",
        "gt_z",
        "depth_bias_m",
        "depth_abs_m",
        "distance_abs_m",
        "position_error_m",
        "estimate_ms"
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
match_df = pd.DataFrame(
    match_rows,
    columns=[
        "frame_id",
        "detection_id",
        "gt_id",
        "iou"
    ]
)
assert not match_df.duplicated([
    "frame_id",
    "detection_id"
]).any()
assert not match_df.duplicated([
    "frame_id",
    "gt_id"
]).any()
assert not detail.duplicated([
    "frame_id",
    "detection_id",
    "method"
]).any()
assert len(match_df) > 0, (
    "No 2D matches; cannot evaluate 3D."
)
detail.to_csv(
    res / "localization_details.csv",
    index=False
)
gt_df.to_csv(
    res / "ground_truth_centers.csv",
    index=False
)
match_df.to_csv(
    res / "matches.csv",
    index=False
)

# Compute metrics


def metrics(q, n_gt):
    n = len(q)
    matched = int(
        q.matched.sum()
    )

    # Errors only for matched detections
    # with a successful 3D estimate
    r = q[q.matched & q.success]
    return dict(
        detections=n,
        matched_2d=matched,
        gt_objects=n_gt,
        estimates=int(
            q.success.sum()
        ),
        matched_estimates=len(r),
        det_coverage_pct=(
            100 * q.success.mean()
            if n else None
        ),
        matched_coverage_pct=(
            100 * len(r) / matched
            if matched else None
        ),
        gt_localized_pct=(
            100 * len(r) / n_gt
            if n_gt else None
        ),
        depth_mae_m=(
            r.depth_abs_m.mean()
        ),
        depth_rmse_m=np.sqrt(
            (r.depth_abs_m ** 2).mean()
        ),
        depth_bias_m=(
            r.depth_bias_m.mean()
        ),
        distance_mae_m=(
            r.distance_abs_m.mean()
        ),
        position_mae_m=(
            r.position_error_m.mean()
        ),
        position_rmse_m=np.sqrt(
            (r.position_error_m ** 2).mean()
        ),
        position_p90_m=(
            r.position_error_m.quantile(.90)
        ),
        median_estimate_ms=(
            q.estimate_ms.median()
        )
    )

summary = []
for method in METHODS:
    for name in ["All"] + names:
        q = detail[
            detail.method == method
        ]
        if name != "All":
            q = q[
                q.class_name == name
            ]

        summary.append({
            "method": method,
            "class_name": name,
            **metrics(
                q,
                len(gt_df)
                if name == "All"
                else gt_counts[name]
            )
        })

summary = pd.DataFrame(summary)
summary.to_csv(
    res / "method_metrics.csv",
    index=False
)
overall = summary[
    summary.class_name == "All"
].set_index("method")
print("\nValidation comparison:")
print(overall.round(4).to_string())
print("\nPer-class 3D position error:")
print(
    summary[[
        "method",
        "class_name",
        "matched_estimates",
        "gt_localized_pct",
        "position_mae_m"
    ]].round(4).to_string(index=False)
)

# Select on matched validation examples
baseline = overall.loc["median_all"]
assert baseline.matched_estimates > 0

# Require at least 95% of baseline coverage counts
eligible = [
    k
    for k in METHODS
    if overall.loc[k, "matched_estimates"]
    >= .95 * baseline.matched_estimates
    and overall.loc[k, "estimates"]
    >= .95 * baseline.estimates
]

# Find the same successful matched objects
# across all eligible methods
sets = {
    k: set(
        map(
            tuple,
            detail[
                (detail.method == k)
                & detail.matched
                & detail.success
            ][[
                "frame_id",
                "detection_id"
            ]].to_numpy()
        )
    )
    for k in eligible
}
common = set.intersection(
    *sets.values()
)
assert common
paired = []
for method in eligible:
    q = detail[
        detail.method == method
    ]
    q = q[
        [
            key in common
            for key in zip(
                q.frame_id,
                q.detection_id
            )
        ]
    ]
    paired.append({
        "method": method,
        "common_matches": len(q),
        "depth_mae_m": (
            q.depth_abs_m.mean()
        ),
        "position_mae_m": (
            q.position_error_m.mean()
        )
    })

paired = pd.DataFrame(paired)
winner = min(
    eligible,
    key=lambda k: (
        float(
            paired.loc[
                paired.method == k,
                "position_mae_m"
            ].iloc[0]
        ),
        METHODS.index(k)
    )
)
paired.to_csv(
    res / "paired_comparison.csv",
    index=False
)
print("\nPaired comparison (eligible methods only):")
print(paired.round(4).to_string(index=False))
print(
    "Selected validation method:",
    winner
)

# Freeze selected policy
policy = {
    "revision": 1,
    "method": winner,
    "parameters": PARAMS,
    "kernel": str(kernel_path),
    "kernel_sha256": sha(
        KERNEL.encode()
    ),
    "association_identity": g["identity"],
    "weights_sha256": d["weights_sha256"],
    "matching_iou": 0.5,
    "selection_split": "val",
    "selection_rule": (
        "minimum common-match mean 3D error "
        "among methods with >=95% baseline "
        "matched and detection support"
    ),
    "eligible_methods": eligible,
    "common_matches": len(common),
    "test_used": False
}
policy_path = (
    ROOT
    / "configs/localization_frozen_v1.json"
)
if policy_path.exists():
    assert read_json(policy_path) == policy, (
        "Frozen configuration differs; "
        "review before overwriting."
    )
else:
    save_json(
        policy_path,
        policy
    )

# Plot estimator comparison
fig, ax = plt.subplots(
    1, 2,
    figsize=(13, 4.5)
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
    ylabel="Mean error (m)",
    title="Conditional errors: successful 2D matches"
)
overall[[
    "det_coverage_pct",
    "gt_localized_pct"
]].plot.bar(
    ax=ax[1],
    rot=15
)
ax[1].set(
    ylabel="Coverage (%)",
    ylim=(0, 105),
    title="Detection support vs GT localization"
)
fig.tight_layout()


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

save_fig(
    fig,
    res / "method_comparison.png"
)

# Compare predicted and reference depth
r = detail[
    (detail.method == winner)
    & detail.matched
    & detail.success
]
fig, ax = plt.subplots(
    1, 2,
    figsize=(12, 5)
)
for name in names:
    q = r[
        r.class_name == name
    ]
    ax[0].scatter(
        q.gt_z,
        q.est_z,
        s=12,
        alpha=.55,
        label=name
    )
    ax[1].scatter(
        q.gt_z,
        q.position_error_m,
        s=12,
        alpha=.55,
        label=name
    )

limit = max(
    r.gt_z.max(),
    r.est_z.max()
)
ax[0].plot(
    [0, limit],
    [0, limit],
    "k--",
    lw=1
)
ax[0].set(
    xlabel="GT depth (m)",
    ylabel="Estimated depth (m)",
    title=winner
)
ax[1].set(
    xlabel="GT depth (m)",
    ylabel="3D position error (m)",
    title="Error by depth"
)
for p in ax:
    p.grid(alpha=.2)
    p.legend()

fig.tight_layout()
save_fig(
    fig,
    res / "selected_method_errors.png"
)

# Save report
report = {
    "stage_06C": "CHECKS_PASS",
    "split": "val",
    "frames": len(ids),
    "detections": len(pred),
    "gt_objects": len(gt_df),
    "matched_2d": len(match_df),
    "unmatched_gt": (
        len(gt_df) - len(match_df)
    ),
    "unmatched_detections": (
        len(pred) - len(match_df)
    ),
    "summary": json.loads(
        summary.to_json(
            orient="records"
        )
    ),
    "common_comparison": json.loads(
        paired.to_json(
            orient="records"
        )
    ),
    "selected_method": winner,
    "frozen_config": str(
        policy_path
    ),
    "kernel": str(kernel_path),
    "details_csv": str(
        res / "localization_details.csv"
    ),
    "ground_truth_csv": str(
        res / "ground_truth_centers.csv"
    ),
    "test_used": False,
    "full_3d_detection": False,
    "visual_review": "PENDING"
}

save_json(
    OUT / "stage06c_status.json",
    report
)
print(
    json.dumps(
        report,
        indent=2
    )
)
print(
    "\nSTAGE 06C CHECKS: PASS",
    flush=True
)

# Display after saving the final report
for p in (
    "method_comparison.png",
    "selected_method_errors.png"
):
    with Image.open(res / p) as im:
        display(im.copy())

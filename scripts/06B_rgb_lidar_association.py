# SpatialSense — Stage 06B
# RGB-LiDAR Point Association
from google.colab import drive
from pathlib import Path
from io import BytesIO
import hashlib, json, time, sys, subprocess
import importlib.util, zipfile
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


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(p)


def save_json(p, obj):
    atomic(p, json.dumps(obj, indent=2).encode())

# Load verified data and model
a, b, d, f = [
    read_json(OUT / f"stage{s}_status.json")
    for s in ("05a", "05b", "05d", "06a")
]
assert (
    a["stage_05A"]
    == b["stage_05B"]
    == d["stage_05D"]
    == f["stage_06A"]
    == "PASS"
)
assert f["frames"] == 500
assert f["splits"] == {"val": 250, "test": 250}
split = read_json(a["split_manifest"])["splits"]
ids = sorted(split["val"])
assert len(ids) == len(set(ids)) == 250
assert not set(ids) & set(split["train"] + split["test"])
names = a["classes"]
assert names == ["Car", "Pedestrian", "Cyclist"]
weights = Path(d["weights"])
assert sha(weights.read_bytes()) == d["weights_sha256"]
CONF = d["fixed_threshold"]["confidence"]
NMS = d["fixed_threshold"]["nms_iou"]
assert (CONF, NMS) == (0.25, 0.7)
source = Path(f["raw_rgb_label_cache"])
fusion = Path(f["fusion_cache"])
sm = read_json(source / "download_manifest.json")
fm = read_json(f["manifest"])
assert set(fm["splits"]["val"]) == set(ids)
frames = pd.read_csv(
    f["matched_frames_csv"],
    dtype={"frame_id": str}
)
vf = frames[frames.split == "val"].set_index("frame_id")
assert vf.index.is_unique
assert set(vf.index) == set(ids)
res = (
    OUT
    / "kitti/fusion_val250_test250_seed42/association_val"
)
cache = res / "frames"
local = Path("/content/datasets/spatialsense_06b_val")
cache.mkdir(parents=True, exist_ok=True)
local.mkdir(parents=True, exist_ok=True)

# Per-frame checkpoints
cfg = {
    "revision": 1,
    "weights_sha256": d["weights_sha256"],
    "ultralytics": b["ultralytics"],
    "ids": ids,
    "classes": names,
    "confidence": CONF,
    "nms_iou": NMS,
    "imgsz": 640,
    "batch": 8,
    "max_det": 300,
    "input_hashes": {
        i: [
            sm["image_2"][i]["sha256"],
            fm["records"]["velodyne"][i]["sha256"],
            fm["records"]["calib"][i]["sha256"]
        ]
        for i in ids
    }
}
identity = sha(
    json.dumps(cfg, sort_keys=True).encode()
)
config_path = res / "association_config.json"
if config_path.exists():
    assert read_json(config_path) == cfg, (
        "Association configuration changed; "
        "archive old outputs first."
    )
else:
    assert not list(cache.glob("*.npz")), (
        "Existing cache has no identity."
    )
    save_json(config_path, cfg)

# LiDAR Projection


def project(raw, calib, w, h):
    c = {}
    for line in calib.decode().splitlines():
        k, sep, v = line.partition(":")
        if sep and k in (
            "P2",
            "R0_rect",
            "Tr_velo_to_cam"
        ):
            c[k] = np.array(
                v.split(),
                dtype=np.float64
            )

    P = c["P2"].reshape(3, 4)
    R = c["R0_rect"].reshape(3, 3)
    T = c["Tr_velo_to_cam"].reshape(3, 4)
    assert all(
        np.isfinite(x).all()
        for x in (P, R, T)
    )

    # Remove non-finite coordinates
    ix = np.flatnonzero(
        np.isfinite(raw[:, :3]).all(axis=1)
    )
    xyz = raw[ix, :3].astype(np.float64)

    # LiDAR coordinate frame -> Rectified camera frame
    rect = (
        xyz @ T[:, :3].T + T[:, 3]
    ) @ R.T

    # Camera coordinates -> Image plane
    q = rect @ P[:, :3].T + P[:, 3]

    # Keep only points in front of the camera
    ok = (
        (rect[:, 2] > 0)
        & (q[:, 2] > 1e-8)
        & np.isfinite(q).all(axis=1)
    )
    uv = q[ok, :2] / q[ok, 2:3]
    rect = rect[ok]
    ix = ix[ok]

    # Keep points inside image boundaries
    inside = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
    )
    return uv[inside], rect[inside], ix[inside]

# Associate projected points


def associate(uv, boxes):
    groups = []
    for x1, y1, x2, y2, *_ in boxes:
        keep = (
            (uv[:, 0] >= x1)
            & (uv[:, 0] < x2)
            & (uv[:, 1] >= y1)
            & (uv[:, 1] < y2)
        )
        groups.append(
            np.flatnonzero(keep)
        )

    offsets = np.r_[
        0,
        np.cumsum(
            [len(g) for g in groups],
            dtype=np.int64
        )
    ]
    members = (
        np.concatenate(groups)
        if groups
        else np.empty(0, dtype=np.int64)
    )
    return offsets, members

# Geometry and Association Unit Tests
cal = (
    b"P2: 100 0 50 -10 0 100 40 0 0 0 1 0\n"
    b"R0_rect: 1 0 0 0 1 0 0 0 1\n"
    b"Tr_velo_to_cam: 1 0 0 0.2 0 1 0 0 0 0 1 0\n"
)
uv, xyz, ix = project(
    np.array([
        [0, 0, 2, 0],
        [0, 0, -1, 0],
        [100, 0, 2, 0],
        [np.nan, 0, 2, 0]
    ]),
    cal,
    100,
    80
)
assert np.allclose(uv, [[55, 40]])
assert np.allclose(xyz, [[0.2, 0, 2]])
assert ix.tolist() == [0]
u = np.array([
    [0, 0],
    [5, 5],
    [10, 10],
    [20, 20]
])
boxes = np.array([
    [0, 0, 10, 10, .9, 0],
    [5, 5, 15, 15, .8, 1],
    [30, 30, 40, 40, .7, 2]
])
o, m = associate(u, boxes)
assert o.tolist() == [0, 2, 4, 4]
assert m.tolist() == [0, 1, 1, 2]
assert associate(
    u,
    np.empty((0, 6))
)[0].tolist() == [0]
print(
    "Projection / box boundaries / overlap / "
    "empty detection tests: PASS"
)

# Verify frame checkpoints


def verified(p, digest):
    data = p.read_bytes()
    assert sha(data) == digest, (
        f"Checksum mismatch: {p}"
    )
    return data


def check_frame(fid, data):
    assert str(data["identity"].item()) == identity
    assert str(data["frame_id"].item()) == fid
    w, h = map(int, data["size"])
    assert (w, h) == (
        int(vf.loc[fid, "width"]),
        int(vf.loc[fid, "height"])
    )
    uv, xyz, idx, boxes = [
        data[k]
        for k in (
            "uv",
            "xyz_cam",
            "lidar_idx",
            "boxes"
        )
    ]
    assert uv.shape == (len(idx), 2)
    assert xyz.shape == (len(idx), 3)
    assert boxes.ndim == 2 and boxes.shape[1] == 6
    assert all(
        np.isfinite(v).all()
        for v in (uv, xyz, boxes, data["times_ms"])
    )
    assert data["times_ms"].shape == (3,)
    assert (data["times_ms"] >= 0).all()
    assert (xyz[:, 2] > 0).all()
    assert ((uv >= 0) & (uv < [w, h])).all()
    assert idx.dtype.kind in "iu"
    assert (idx >= 0).all()
    assert (
        idx < int(vf.loc[fid, "lidar_points"])
    ).all()
    assert np.all(np.diff(idx) > 0)
    assert (
        (boxes[:, 0:2] >= 0)
        & (boxes[:, 2:4] <= [w, h])
    ).all()
    assert (
        boxes[:, 2:4] > boxes[:, 0:2]
    ).all()
    assert (
        (boxes[:, 4] >= CONF - 1e-6)
        & (boxes[:, 4] <= 1)
    ).all()
    assert np.isin(
        boxes[:, 5],
        range(len(names))
    ).all()
    o, m = associate(uv, boxes)
    assert np.array_equal(o, data["offsets"])
    assert np.array_equal(m, data["members"])


def load_frame(fid):
    with np.load(
        cache / f"{fid}.npz",
        allow_pickle=False
    ) as z:
        data = {
            k: z[k]
            for k in z.files
        }

    check_frame(fid, data)
    return data


def ready(fid):
    try:
        load_frame(fid)
        return True
    except (
        OSError, ValueError, KeyError,
        AssertionError, EOFError, zipfile.BadZipFile
    ):
        return False

done = {
    fid for fid in ids
    if ready(fid)
}
print(
    f"Recovered {len(done)}/{len(ids)} "
    "verified frame checkpoints."
)

# Run detection and association
if len(done) < len(ids):
    if importlib.util.find_spec("ultralytics") is None:
        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            f"ultralytics=={b['ultralytics']}"
        ])

    import torch
    import ultralytics
    from ultralytics import YOLO
    assert ultralytics.__version__ == b["ultralytics"], (
        "Use the original Ultralytics version."
    )
    assert torch.cuda.is_available(), (
        "Select a GPU runtime."
    )

    # Load best trained weights
    model = YOLO(str(weights))
    assert model.names == dict(enumerate(names))

    # Fixed batch groups across restarts
    for start in range(0, len(ids), 8):
        group = ids[start:start + 8]
        if all(fid in done for fid in group):
            continue

        # Restore and verify RGB images
        for fid in group:
            rgb = verified(
                source / "training/image_2" / f"{fid}.png",
                cfg["input_hashes"][fid][0]
            )
            atomic(local / f"{fid}.png", rgb)

        # Run inference, NOT training
        results = model.predict(
            source=[
                str(local / f"{fid}.png")
                for fid in group
            ],
            stream=True,
            batch=8,
            imgsz=640,
            device=0,
            conf=CONF,
            iou=NMS,
            max_det=300,
            verbose=False
        )
        seen = set()
        for r in results:
            fid = Path(r.path).stem
            assert fid in group
            assert fid not in seen
            seen.add(fid)
            if fid in done:
                continue

            h, w = r.orig_shape

            # Extract predicted bounding boxes
            boxes = np.column_stack((
                r.boxes.xyxy.cpu().numpy(),
                r.boxes.conf.cpu().numpy(),
                r.boxes.cls.cpu().numpy()
            )).astype(np.float64)
            boxes[:, 0:4] = np.clip(
                boxes[:, 0:4],
                0,
                [w, h, w, h]
            )

            # Load matching LiDAR scan
            raw = np.frombuffer(
                verified(
                    fusion
                    / "training/velodyne"
                    / f"{fid}.bin",
                    cfg["input_hashes"][fid][1]
                ),
                dtype="<f4"
            ).reshape(-1, 4)

            # Load matching calibration
            cal = verified(
                fusion
                / "training/calib"
                / f"{fid}.txt",
                cfg["input_hashes"][fid][2]
            )

            # Project LiDAR points
            t = time.perf_counter()
            uv, xyz, idx = project(
                raw, cal, w, h
            )
            projection_ms = (
                time.perf_counter() - t
            ) * 1000

            # Associate each detection with candidate points
            t = time.perf_counter()
            offsets, members = associate(
                uv, boxes
            )
            association_ms = (
                time.perf_counter() - t
            ) * 1000

            # Save complete per-frame results
            data = dict(
                identity=np.array(identity),
                frame_id=np.array(fid),
                size=np.array([w, h]),
                boxes=boxes,
                uv=uv,
                xyz_cam=xyz,
                lidar_idx=idx,
                offsets=offsets,
                members=members,
                times_ms=np.array([
                    r.speed["inference"],
                    projection_ms,
                    association_ms
                ])
            )
            check_frame(fid, data)
            buf = BytesIO()
            np.savez_compressed(
                buf,
                **data
            )
            atomic(
                cache / f"{fid}.npz",
                buf.getvalue()
            )
            load_frame(fid)
            done.add(fid)

        assert seen == set(group)
        print(
            f"Validation frames: {len(done)}/250",
            flush=True
        )

assert done == set(ids)

# Summarize association coverage
pred_rows = []
frame_rows = []
previews = []
for fid in ids:
    data = load_frame(fid)
    uv, xyz, boxes, o, m = [
        data[k]
        for k in (
            "uv",
            "xyz_cam",
            "boxes",
            "offsets",
            "members"
        )
    ]

    # Detect points shared by multiple bounding boxes
    multiplicity = np.bincount(
        m,
        minlength=len(uv)
    )
    frame_rows.append([
        fid,
        len(uv),
        len(boxes),
        int((multiplicity > 1).sum()),
        *data["times_ms"]
    ])
    if len(previews) < 2 and len(boxes) > 0:
        previews.append((fid, data))

    for j, box in enumerate(boxes):
        # Indices of candidate points for detection j
        ix = m[o[j]:o[j + 1]]
        z = xyz[ix, 2]

        # Depth spread, NOT ground-truth depth error
        span = (
            np.ptp(
                np.percentile(z, [10, 90])
            )
            if len(z)
            else np.nan
        )
        pred_rows.append([
            fid,
            j,
            int(box[5]),
            names[int(box[5])],
            box[4],
            *box[:4],
            len(ix),
            int((multiplicity[ix] > 1).sum()),
            span
        ])

pred = pd.DataFrame(
    pred_rows,
    columns=[
        "frame_id",
        "detection_id",
        "class_id",
        "class_name",
        "confidence",
        "x1", "y1", "x2", "y2",
        "candidate_count",
        "shared_candidate_count",
        "depth_p90_p10_m"
    ]
)
frame = pd.DataFrame(
    frame_rows,
    columns=[
        "frame_id",
        "visible_points",
        "detection_count",
        "shared_visible_points",
        "inference_ms",
        "projection_ms",
        "association_ms"
    ]
)
assert len(frame) == 250
assert len(pred) == int(frame.detection_count.sum())
assert not pred.duplicated([
    "frame_id",
    "detection_id"
]).any()
assert len(pred) > 0, (
    "No detections; review detector."
)
pred.to_csv(
    res / "val_associations.csv",
    index=False
)
frame.to_csv(
    res / "val_frames.csv",
    index=False
)

# Per-class metrics
stats = []
for name in ["All"] + names:
    p = (
        pred
        if name == "All"
        else pred[pred.class_name == name]
    )
    n = len(p)
    c = p.candidate_count
    stats.append({
        "class_name": name,
        "detections": n,
        "zero_points": int(
            (c == 0).sum()
        ),
        "coverage_ge1_pct": (
            100 * float((c >= 1).mean())
            if n else None
        ),
        "coverage_ge3_pct": (
            100 * float((c >= 3).mean())
            if n else None
        ),
        "median_points": (
            float(c.median())
            if n else None
        ),
        "shared_membership_pct": (
            100 * float(
                p.shared_candidate_count.sum()
                / c.sum()
            )
            if c.sum() else None
        )
    })

stats = pd.DataFrame(stats)
stats.to_csv(
    res / "association_summary.csv",
    index=False
)
print("\nValidation association summary:")
print(stats.round(3).to_string(index=False))
print("\nMedian processing time (ms):")
print(
    frame[[
        "inference_ms",
        "projection_ms",
        "association_ms"
    ]].median().round(3)
)

# Visualization


def save_figure(fig, path):
    buf = BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=140,
        bbox_inches="tight"
    )
    atomic(path, buf.getvalue())
    plt.close(fig)

fig, axes = plt.subplots(
    len(previews),
    1,
    figsize=(14, 4 * len(previews)),
    squeeze=False
)
for ax, (fid, data) in zip(
    axes.flat,
    previews
):
    rgb = verified(
        source
        / "training/image_2"
        / f"{fid}.png",
        cfg["input_hashes"][fid][0]
    )
    with Image.open(BytesIO(rgb)) as im:
        ax.imshow(im.copy())

    uv, xyz, boxes, o, m = [
        data[k]
        for k in (
            "uv",
            "xyz_cam",
            "boxes",
            "offsets",
            "members"
        )
    ]

    # All projected points
    ax.scatter(
        uv[:, 0],
        uv[:, 1],
        s=0.5,
        c="white",
        alpha=0.15
    )

    # Candidate points inside detected boxes
    selected = np.unique(m)
    ax.scatter(
        uv[selected, 0],
        uv[selected, 1],
        c=xyz[selected, 2],
        s=4,
        cmap="turbo_r",
        vmin=0,
        vmax=80
    )
    for j, (x1, y1, x2, y2, conf, cls) in enumerate(boxes):
        ax.add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                ec="lime",
                lw=1.5
            )
        )
        ax.text(
            x1,
            y1,
            f"{names[int(cls)]} | {o[j+1]-o[j]} pts",
            fontsize=8,
            color="lime",
            bbox={
                "fc": "black",
                "alpha": 0.7,
                "pad": 1
            }
        )

    ax.set_title(
        f"Validation {fid}: projected candidate "
        "points inside predicted boxes"
    )
    ax.axis("off")

save_figure(
    fig,
    res / "association_preview.png"
)

# Plot association coverage
fig, ax = plt.subplots(
    figsize=(9, 4)
)
stats.set_index("class_name")[
    ["coverage_ge1_pct", "coverage_ge3_pct"]
].plot.bar(
    ax=ax,
    rot=0
)
ax.set(
    ylabel="Detections with LiDAR support (%)",
    ylim=(0, 105)
)
ax.grid(
    axis="y",
    alpha=0.25
)
save_figure(
    fig,
    res / "association_coverage.png"
)

# Save results before displaying
report = {
    "stage_06B": "CHECKS_PASS",
    "split": "val",
    "frames": len(frame),
    "detections": len(pred),
    "identity": identity,
    "weights_sha256": d["weights_sha256"],
    "config": str(config_path),
    "frame_checkpoints": str(cache),
    "associations_csv": str(
        res / "val_associations.csv"
    ),
    "frames_csv": str(
        res / "val_frames.csv"
    ),
    "summary": json.loads(
        stats.to_json(orient="records")
    ),
    "median_ms": frame[[
        "inference_ms",
        "projection_ms",
        "association_ms"
    ]].median().to_dict(),
    "association": (
        "raw LiDAR projected into predicted 2D boxes; "
        "overlapping membership allowed"
    ),
    "ground_truth_used": False,
    "test_used": False,
    "depth_error": "NOT_MEASURED",
    "localization": "NOT_STARTED",
    "visual_review": "PENDING"
}
save_json(
    OUT / "stage06b_status.json",
    report
)
print(json.dumps(report, indent=2))
print(
    "\nSTAGE 06B CHECKS: PASS",
    flush=True
)

# Display only after results are safely saved
for name in (
    "association_preview.png",
    "association_coverage.png"
):
    with Image.open(res / name) as im:
        display(im.copy())

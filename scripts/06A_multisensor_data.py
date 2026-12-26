# SpatialSense — Stage 06A
# Multi-Sensor Data Preparation
from google.colab import drive
from pathlib import Path
from collections import Counter
from io import BytesIO
import json
import hashlib
import zipfile
import zlib
import getpass
import time
import sys
import subprocess
import importlib.util
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
from PIL import Image

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
OUT = ROOT / "outputs"

# Check prerequisites
a = json.loads(
    (OUT / "stage05a_status.json").read_text()
)
assert a["stage_05A"] == "PASS"
gate = OUT / "stage05d_status.json"
assert gate.is_file(), \
    "Finish 05D and confirm STAGE 05D CHECKS: PASS first."

d = json.loads(gate.read_text())
assert d["stage_05D"] == "PASS"
assert d["test_images"] == 250

# Match Validation and Test Frame IDs
info = json.loads(
    Path(a["split_manifest"]).read_text()
)
splits = {
    s: info["splits"][s]
    for s in ("val", "test")
}
assert all(
    len(ids) == 250 and len(set(ids)) == 250
    for ids in splits.values()
)
assert not set(splits["val"]) & set(splits["test"])
assert not set(
    splits["val"] + splits["test"]
) & set(info["splits"]["train"])
ids = sorted(
    splits["val"] + splits["test"]
)
frames = pd.read_csv(
    d["frames_csv"],
    dtype={"frame_id": str}
)
pred = pd.read_csv(
    d["predictions_csv"],
    dtype={"frame_id": str}
)
assert len(frames) == 250
assert frames.frame_id.is_unique
assert set(frames.frame_id) == set(splits["test"])
assert set(pred.frame_id) <= set(splits["test"])
assert len(pred) == d["prediction_count"]
assert not pred.duplicated(
    ["frame_id", "detection_id"]
).any()
counts = pred.groupby("frame_id").size()
assert all(
    int(row.detection_count) == int(
        counts.get(row.frame_id, 0)
    )
    for row in frames.itertuples()
)

# Dataset settings
SOURCE = Path(a["cache"])
source_manifest = json.loads(
    (SOURCE / "download_manifest.json").read_text()
)
TAG = "fusion_val250_test250_seed42"
CACHE = ROOT / "data_archives/kitti" / TAG
DATA = Path("/content/datasets/kitti") / TAG
RESULTS = OUT / "kitti" / TAG
for p in (CACHE, DATA, RESULTS):
    p.mkdir(parents=True, exist_ok=True)

MANIFEST = CACHE / "manifest.json"

# Atomic writes and integrity checks


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_json(path, obj):
    atomic(
        path,
        json.dumps(obj, indent=2).encode()
    )

m = (
    json.loads(MANIFEST.read_text())
    if MANIFEST.exists()
    else {
        "splits": splits,
        "records": {}
    }
)
assert m["splits"] == splits
save_json(MANIFEST, m)

# Download LiDAR and Calibration with Recovery


def acquire(kind, filename, ext):
    records = m["records"].setdefault(
        kind, {}
    )
    def dest(fid):
        return CACHE / "training" / kind / (fid + ext)

    # Reuse verified cached files
    if all(
        fid in records
        and dest(fid).is_file()
        and sha(dest(fid).read_bytes()) ==
            records[fid]["sha256"]

        for fid in ids
    ):
        print(kind, "already verified")
        return

    local = next(
        (
            p / filename
            for p in [
                Path("/content/kitti_zips"),
                ROOT / "data_archives/kitti/original_zips"
            ]
            if (p / filename).is_file()
        ),
        None
    )
    url = None
    if not local:
        if importlib.util.find_spec("remotezip") is None:
            subprocess.check_call([
                sys.executable,
                "-m",
                "pip",
                "install",
                "remotezip"
            ])

        from remotezip import RemoteZip
        url = getpass.getpass(
            f"Paste authorized direct ZIP URL for {filename}: "

        ).strip()
        assert url.startswith("https://")
    try:
        for attempt in range(3):
            try:
                if local:
                    archive = zipfile.ZipFile(local)
                else:
                    with requests.get(
                        url,
                        headers={
                            "Range": "bytes=0-0",
                            "Accept-Encoding": "identity"
                        },
                        stream=True,
                        timeout=30

                    ) as r:
                        if (
                            r.status_code != 206
                            or not r.headers.get("Content-Range")
                        ):
                            raise RuntimeError(
                                "HTTP range unavailable"
                            )

                    archive = RemoteZip(
                        url,
                        timeout=90,
                        initial_buffer_size=4 * 1024 * 1024
                    )

                with archive as z:
                    index = {
                        "/".join(n.split("/")[-3:]): n
                        for n in z.namelist()
                        if n.endswith(ext)
                    }
                    chosen = [
                        (
                            fid,
                            z.getinfo(
                                index[f"training/{kind}/{fid}{ext}"]
                            )
                        )
                        for fid in ids
                    ]
                    chosen.sort(
                        key=lambda item: item[1].header_offset
                    )
                    for i, (fid, entry) in enumerate(chosen, 1):
                        path = dest(fid)
                        payload = (
                            path.read_bytes()
                            if path.exists()
                            else b""
                        )
                        if (
                            not path.exists()
                            or len(payload) != entry.file_size
                            or zlib.crc32(payload) != entry.CRC
                        ):
                            payload = z.read(entry)
                            assert len(payload) == entry.file_size
                            assert zlib.crc32(payload) == entry.CRC
                            atomic(path, payload)

                        records[fid] = {
                            "bytes": len(payload),
                            "sha256": sha(payload)
                        }
                        if i % 25 == 0 or i == len(chosen):
                            save_json(MANIFEST, m)
                            print(
                                f"{kind}: {i}/{len(chosen)} checked",
                                flush=True
                            )

                return
            except Exception as e:
                save_json(MANIFEST, m)
                print(
                    f"{kind}: attempt {attempt+1}/3 failed "
                    f"({type(e).__name__})."
                )
                if local or attempt == 2:
                    raise RuntimeError(
                        "Rerun with a fresh official URL or local ZIP. "
                        "Cached data is retained."

                    ) from None

                time.sleep(3 * (attempt + 1))
    finally:
        del url

acquire(
    "velodyne",
    "data_object_velodyne.zip",
    ".bin"
)
acquire(
    "calib",
    "data_object_calib.zip",
    ".txt"
)

# Read Camera Calibration Matrices


def calibration(payload):
    c = {}
    for line in payload.decode().splitlines():
        key, sep, value = line.partition(":")
        if sep and key in (
            "P2",
            "R0_rect",
            "Tr_velo_to_cam"
        ):
            c[key] = np.array(
                [float(v) for v in value.split()],
                dtype=np.float64
            )

    P = c["P2"].reshape(3, 4)
    R = c["R0_rect"].reshape(3, 3)
    T = c["Tr_velo_to_cam"].reshape(3, 4)
    assert all(
        np.isfinite(x).all()
        for x in (P, R, T)
    )

    # Verify valid rotations
    for r in (R, T[:, :3]):
        assert np.allclose(
            r.T @ r,
            np.eye(3),
            atol=1e-3
        )
        assert abs(np.linalg.det(r) - 1) < 1e-3

    assert P[0, 0] > 0
    assert P[1, 1] > 0
    return P, R, T

# LiDAR-to-Camera Projection


def project(xyz, P, R, T, w, h):
    # LiDAR coordinates -> rectified camera coordinates
    rect = (
        xyz @ T[:, :3].T + T[:, 3]

    ) @ R.T

    # Camera coordinates -> homogeneous image coordinates
    q = rect @ P[:, :3].T + P[:, 3]

    # Remove points behind camera
    front = (
        (rect[:, 2] > 0)
        & (q[:, 2] > 1e-8)
        & np.isfinite(q).all(axis=1)
    )

    # Perspective division
    uv = q[front, :2] / q[front, 2:3]
    depth = rect[front, 2]

    # Keep points inside image boundaries
    keep = (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < w)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < h)
    )
    return uv[keep], depth[keep]

# Read sensor files


def source_file(kind, fid, ext):
    p = SOURCE / "training" / kind / (fid + ext)
    data = p.read_bytes()
    assert sha(data) == (
        source_manifest[kind][fid]["sha256"]
    )
    return data


def lidar_file(fid):
    return DATA / "training/velodyne" / (fid + ".bin")


def calib_file(fid):
    return DATA / "training/calib" / (fid + ".txt")

# Check synchronized inputs
rows = []
target_classes = set(a["classes"])
for s, frame_ids in splits.items():
    target_counts = Counter()
    for i, fid in enumerate(frame_ids, 1):
        rgb = source_file("image_2", fid, ".png")
        label = source_file("label_2", fid, ".txt")
        with Image.open(BytesIO(rgb)) as im:
            w, h = im.size
            im.verify()

        targets = 0
        valid_3d = 0

        # Verify the original 3D ground truth
        for line in label.decode().splitlines():
            p = line.split()
            if not p:
                continue

            assert len(p) == 15
            assert np.isfinite(
                [float(x) for x in p[1:]]
            ).all()
            if p[0] not in target_classes:
                continue

            targets += 1
            target_counts[p[0]] += 1
            dimensions = np.array(
                p[8:11],
                dtype=float
            )
            loc = np.array(
                p[11:14],
                dtype=float
            )
            valid_3d += int(
                np.all(dimensions > 0)
                and loc[2] > 0
            )

        # Restore LiDAR and calibration to local runtime
        for kind, ext in (
            ("velodyne", ".bin"),
            ("calib", ".txt")
        ):
            rel = Path("training") / kind / (fid + ext)
            data = (CACHE / rel).read_bytes()
            assert sha(data) == (
                m["records"][kind][fid]["sha256"]
            )
            dst = DATA / rel
            if (
                not dst.exists()
                or sha(dst.read_bytes()) != sha(data)
            ):
                atomic(dst, data)

        # Verify point cloud format: X, Y, Z, Reflectance
        raw = lidar_file(fid).read_bytes()
        assert len(raw) % 16 == 0
        assert len(raw) > 0
        pts = np.frombuffer(
            raw,
            dtype="<f4"

        ).reshape(-1, 4)
        finite = np.isfinite(
            pts[:, :3]
        ).all(axis=1)
        assert finite.any()
        P, R, T = calibration(
            calib_file(fid).read_bytes()
        )
        rows.append({
            "split": s,
            "frame_id": fid,
            "width": w,
            "height": h,
            "lidar_points": len(pts),
            "nonfinite_xyz": int((~finite).sum()),
            "target_labels": targets,
            "valid_3d_labels": valid_3d
        })
        if i % 50 == 0:
            print(
                f"{s}: {i}/{len(frame_ids)} aligned files verified"
            )

    assert dict(target_counts) == a["class_counts"][s], \
        "Raw/YOLO target count mismatch."

# Summarize sensor data
table = pd.DataFrame(rows)
assert len(table) == 500
assert table.frame_id.is_unique
table.to_csv(
    RESULTS / "matched_frames.csv",
    index=False
)
summary = table.groupby("split").agg(
    frames=("frame_id", "size"),
    mean_points=("lidar_points", "mean"),
    min_points=("lidar_points", "min"),
    nonfinite_xyz=("nonfinite_xyz", "sum"),
    target_labels=("target_labels", "sum"),
    valid_3d_labels=("valid_3d_labels", "sum")
)
print("\nMulti-Sensor Dataset Summary:")
print(summary.to_string())

# Inspect validation projection
fig, axes = plt.subplots(
    2,
    1,
    figsize=(14, 7),
    layout="constrained"
)
for ax, fid in zip(
    axes,
    sorted(splits["val"])[:2]
):
    im = Image.open(
        BytesIO(
            source_file("image_2", fid, ".png")
        )
    )
    w, h = im.size
    xyz = np.fromfile(
        lidar_file(fid),
        dtype="<f4"

    ).reshape(-1, 4)[:, :3]
    xyz = xyz[
        np.isfinite(xyz).all(axis=1)
    ]
    P, R, T = calibration(
        calib_file(fid).read_bytes()
    )
    uv, z = project(
        xyz,
        P,
        R,
        T,
        w,
        h
    )
    assert len(uv) > 0
    ax.imshow(im)
    scatter = ax.scatter(
        uv[:, 0],
        uv[:, 1],
        c=z,
        s=1,
        cmap="turbo_r",
        vmin=0,
        vmax=80
    )
    ax.set_title(
        f"Validation frame {fid} | {len(uv)} projected points"
    )
    ax.axis("off")

fig.colorbar(
    scatter,
    ax=axes.tolist(),
    label="Rectified camera depth Z (m)"
)
fig.savefig(
    RESULTS / "validation_projection_preview.png",
    dpi=140
)
plt.show()
plt.close(fig)

# Save status
report = {
    "stage_06A": "PASS",
    "dataset": "KITTI Object Detection local validation/test",
    "frames": 500,
    "splits": {
        "val": 250,
        "test": 250
    },
    "summary": summary.reset_index().to_dict("records"),
    "raw_rgb_label_cache": str(SOURCE),
    "fusion_cache": str(CACHE),
    "fusion_runtime": str(DATA),
    "manifest": str(MANIFEST),
    "matched_frames_csv": str(
        RESULTS / "matched_frames.csv"
    ),
    "test_predictions_csv": d["predictions_csv"],
    "test_frames_csv": d["frames_csv"],
    "cache_bytes": sum(
        m["records"][k][fid]["bytes"]
        for k in ("velodyne", "calib")
        for fid in ids
    ),
    "alignment_preview": "VALIDATION_ONLY_PENDING_USER_REVIEW",
    "localization": "NOT_STARTED",
    "true_depth_error": "NOT_MEASURED",
    "test_fusion_evaluated": False
}
save_json(
    OUT / "stage06a_status.json",
    report
)
print(json.dumps(report, indent=2))
print("STAGE 06A CHECKS: PASS")

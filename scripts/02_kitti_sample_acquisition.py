# Setup
from google.colab import drive
from pathlib import Path
from collections import Counter
import json, random, hashlib, zipfile, zlib, getpass, sys, subprocess
import importlib.util
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
assert json.loads(
    (ROOT/"outputs/stage01_status.json").read_text()
)["stage_01"] == "PASS"
N, SEED = 100, 42
SAMPLE = f"object_sample_{N}_seed{SEED}"
CACHE = ROOT/"data_archives/kitti"/SAMPLE
DATA = Path("/content/datasets/kitti")/SAMPLE
OUT = ROOT/"outputs/kitti"/SAMPLE
for folder in (CACHE, DATA, OUT):
    folder.mkdir(parents=True, exist_ok=True)

# Select matching frame IDs
ARCHIVES = {
    "image_2": ("data_object_image_2.zip", ".png"),
    "velodyne": ("data_object_velodyne.zip", ".bin"),
    "calib": ("data_object_calib.zip", ".txt"),
    "label_2": ("data_object_label_2.zip", ".txt"),
}
ids = [
    f"{i:06d}"
    for i in sorted(
        random.Random(SEED).sample(range(7481), N)
    )
]
manifest_path = CACHE/"manifest.json"


def safe_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_json(path, obj):
    safe_write(path, json.dumps(obj, indent=2).encode())


def sha(data):
    return hashlib.sha256(data).hexdigest()

manifest = (
    json.loads(manifest_path.read_text())
    if manifest_path.exists()
    else {
        "benchmark": "KITTI Object Detection training",
        "seed": SEED,
        "ids": ids,
        "records": {}
    }
)
assert manifest["ids"] == ids
assert manifest["benchmark"] == "KITTI Object Detection training"
save_json(manifest_path, manifest)

# Download selectively and restore cache
for kind, (zip_name, ext) in ARCHIVES.items():
    relative = [
        f"training/{kind}/{fid}{ext}"
        for fid in ids
    ]
    old = manifest["records"].get(kind, {})
    ready = all(
        fid in old and (CACHE/p).is_file() and
        sha((CACHE/p).read_bytes()) == old[fid]["sha256"]
        for fid, p in zip(ids, relative)
    )
    if not ready:
        local = next(
            (
                p/zip_name
                for p in [
                    Path("/content/kitti_zips"),
                    ROOT/"data_archives/kitti/original_zips"
                ]
                if (p/zip_name).is_file()
            ),
            None
        )
        url = None
        try:
            if local:
                archive = zipfile.ZipFile(local)
            else:
                if importlib.util.find_spec("remotezip") is None:
                    subprocess.check_call([
                        sys.executable, "-m", "pip",
                        "install", "remotezip"
                    ])

                from remotezip import RemoteZip
                import requests
                url = getpass.getpass(
                    f"Paste authorized direct ZIP URL for {zip_name}: "
                ).strip()
                if not url.startswith("https://"):
                    raise ValueError("Use an authorized HTTPS ZIP link")

                with requests.get(
                    url,
                    headers={"Range": "bytes=0-0"},
                    stream=True,
                    timeout=30
                ) as r:
                    if r.status_code != 206:
                        raise RuntimeError(
                            "Server does not support partial downloads"
                        )

                archive = RemoteZip(
                    url,
                    timeout=60,
                    initial_buffer_size=4*1024*1024
                )

            with archive as z:
                members = {
                    "/".join(name.split("/")[-3:]): name
                    for name in z.namelist()
                    if name.endswith(ext)
                    and "/training/" in "/"+name
                }
                records = {}
                for fid, p in zip(ids, relative):
                    info = z.getinfo(members[p])
                    dest = CACHE/p
                    data = (
                        dest.read_bytes()
                        if dest.exists()
                        else b""
                    )
                    if (
                        not dest.exists()
                        or len(data) != info.file_size
                        or zlib.crc32(data) != info.CRC
                    ):
                        data = z.read(info)
                        safe_write(dest, data)

                    records[fid] = {
                        "bytes": len(data),
                        "sha256": sha(data)
                    }

                manifest["records"][kind] = records
                save_json(manifest_path, manifest)
        except Exception as e:
            raise RuntimeError(
                f"Could not read {zip_name} ({type(e).__name__}). "
                "Verify the official direct URL or use the original local ZIP."
            ) from None
        finally:
            del url

    for fid, p in zip(ids, relative):
        data = (CACHE/p).read_bytes()
        assert sha(data) == manifest["records"][kind][fid]["sha256"]
        target = DATA/p
        if not target.exists() or sha(target.read_bytes()) != sha(data):
            safe_write(target, data)

    print(kind, "PASS:", len(relative), "files")

# Read and validate each frame
def load_frame(fid):
    with Image.open(DATA/f"training/image_2/{fid}.png") as im:
        rgb = np.array(im.convert("RGB"))

    p = DATA/f"training/velodyne/{fid}.bin"
    assert p.stat().st_size > 0 and p.stat().st_size % 16 == 0
    points = np.fromfile(
        p,
        dtype="<f4"
    ).reshape(-1, 4)
    assert np.isfinite(points).all()
    shapes = {
        "P2": (3, 4),
        "R0_rect": (3, 3),
        "Tr_velo_to_cam": (3, 4)
    }
    calib = {}
    for line in (DATA/f"training/calib/{fid}.txt").read_text().splitlines():
        if ":" in line:
            key, values = line.split(":", 1)
            if key in shapes:
                calib[key] = np.array(
                    values.split(),
                    dtype=float
                ).reshape(shapes[key])

    assert set(calib) == set(shapes)
    assert all(np.isfinite(m).all() for m in calib.values())
    for R in (calib["R0_rect"], calib["Tr_velo_to_cam"][:, :3]):
        assert np.allclose(
            R.T @ R,
            np.eye(3),
            atol=1e-4
        )
        assert np.isclose(np.linalg.det(R), 1, atol=1e-4)

    assert calib["P2"][0, 0] > 0
    assert calib["P2"][1, 1] > 0
    labels = []
    for line in (DATA/f"training/label_2/{fid}.txt").read_text().splitlines():
        if line.strip():
            p = line.split()
            assert len(p) == 15
            assert np.isfinite(np.array(p[1:], dtype=float)).all()
            labels.append(
                (p[0], list(map(float, p[4:8])))
            )

    return rgb, points, calib, labels

for kind, (_, ext) in ARCHIVES.items():
    assert {
        p.stem
        for p in (DATA/"training"/kind).glob("*"+ext)
    } == set(ids)

rows = []
counts = Counter()
for fid in ids:
    rgb, points, calib, labels = load_frame(fid)
    objects = [
        c for c, _ in labels
        if c != "DontCare"
    ]
    counts.update(objects)
    rows.append({
        "frame_id": fid,
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "points": len(points),
        "labeled_objects": len(objects)
    })

df = pd.DataFrame(rows)
df.to_csv(
    OUT/"frame_statistics.csv",
    index=False
)
pd.DataFrame(
    counts.most_common(),
    columns=["class", "count"]
).to_csv(
    OUT/"class_counts.csv",
    index=False
)

# Visualize image and raw LiDAR
rgb, points, calib, labels = load_frame(ids[0])
fig, ax = plt.subplots(
    2, 1,
    figsize=(12, 9),
    layout="constrained"
)
ax[0].imshow(rgb)
ax[0].set_title(f"KITTI {ids[0]} | Ground Truth")
ax[0].axis("off")
for cls, (x1, y1, x2, y2) in labels:
    if cls != "DontCare" and x2 > x1 and y2 > y1:
        ax[0].add_patch(
            Rectangle(
                (x1, y1),
                x2-x1,
                y2-y1,
                fill=False,
                ec="lime"
            )
        )
        ax[0].text(
            x1, y1, cls,
            color="white",
            fontsize=8,
            bbox={"fc": "black", "alpha": 0.5}
        )

sc = ax[1].scatter(
    points[:, 0],
    points[:, 1],
    c=points[:, 2],
    s=0.3,
    cmap="viridis",
    vmin=-3,
    vmax=3
)
ax[1].set(
    xlabel="X forward (m)",
    ylabel="Y left (m)",
    title="Raw LiDAR - BEV",
    aspect="equal",
    xlim=(-70, 70),
    ylim=(-40, 40)
)
fig.colorbar(sc, ax=ax[1], label="Z (m)")
fig.savefig(
    OUT/"frame_preview.png",
    dpi=140
)
plt.show()
print(df.describe().round(2))
print("Class counts:", dict(counts))

# Save stage results
report = {
    "stage_02": "PASS",
    "dataset": "KITTI Object Detection training subset",
    "frames": len(df),
    "seed": SEED,
    "sample_cache": str(CACHE),
    "runtime_root": str(DATA),
    "sample_bytes": sum(
        r["bytes"]
        for group in manifest["records"].values()
        for r in group.values()
    ),
    "frame_id_match": "PASS",
    "frame_integrity": "PASS",
    "class_counts": dict(counts),
    "min_points": int(df.points.min()),
    "max_points": int(df.points.max()),
    "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    "reprojection_error": "NOT_MEASURED",
    "depth_error": "NOT_MEASURED",
    "yolo_training": "NOT_STARTED",
    "euroc": "NOT_USED"
}
save_json(OUT/"stage02_status.json", report)
save_json(ROOT/"outputs/stage02_status.json", report)
print(json.dumps(report, indent=2))
print("STAGE 02 CHECKS: PASS")

# Stage 05A — YOLO Dataset Preparation
# Setup
from google.colab import drive
from pathlib import Path
from collections import defaultdict, Counter
from io import BytesIO
import json
import random
import re
import math
import hashlib
import zipfile
import zlib
import getpass
import sys
import subprocess
import importlib.util
import requests
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
stage2 = json.loads(
    (ROOT / "outputs/stage02_status.json").read_text()
)
stage4 = json.loads(
    (ROOT / "outputs/stage04_status.json").read_text()
)
assert stage2["stage_02"] == "PASS"
assert stage4["stage_04"] == "CHECKS_PASS"

# Experiment settings
SEED = 42
SIZES = {
    "train": 1000,
    "val": 250,
    "test": 250
}
NAMES = ["Car", "Pedestrian", "Cyclist"]
CLASS_ID = {
    name: i for i, name in enumerate(NAMES)
}
TAG = (
    f"yolo_{SIZES['train']}_{SIZES['val']}_"
    f"{SIZES['test']}_seed{SEED}"
)
CACHE = ROOT / "data_archives/kitti" / TAG
DATA = Path("/content/datasets") / TAG
OUT = ROOT / "outputs/kitti" / TAG
for path in [CACHE, DATA, OUT, ROOT / "configs"]:
    path.mkdir(parents=True, exist_ok=True)

local_dirs = [
    Path("/content/kitti_zips"),
    ROOT / "data_archives/kitti/original_zips"
]

# Persistent cache and recovery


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


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get_url(name):
    url = getpass.getpass(
        f"Paste authorized direct KITTI ZIP URL for {name}: "
    ).strip()
    if not url.startswith("https://"):
        raise ValueError(
            "Use an authorized HTTPS direct ZIP URL."
        )

    return url

# Read the KITTI development kit
pilot_manifest = json.loads(
    (Path(stage2["sample_cache"]) / "manifest.json").read_text()
)
pilot = set(pilot_manifest["ids"])
devkit = CACHE / "devkit_object.zip"
if not devkit.exists():
    found = next(
        (
            p / "devkit_object.zip"
            for p in local_dirs
            if (p / "devkit_object.zip").is_file()
        ),
        None
    )
    if found:
        payload = found.read_bytes()
    else:
        url = get_url("object development kit")
        try:
            with requests.get(
                url,
                stream=True,
                timeout=60
            ) as response:
                response.raise_for_status()
                chunks = []
                size = 0
                for chunk in response.iter_content(65536):
                    size += len(chunk)
                    if size > 25 * 1024 * 1024:
                        raise ValueError(
                            "Unexpectedly large development kit."
                        )

                    chunks.append(chunk)

                payload = b"".join(chunks)
        except Exception as e:
            raise RuntimeError(
                f"Devkit download failed ({type(e).__name__}). "
                "Obtain official ZIP again."
            ) from None
        finally:
            del url

    with zipfile.ZipFile(BytesIO(payload)) as z:
        assert any(
            n.split("/")[-1] == "train_mapping.txt"
            for n in z.namelist()
        )
        assert any(
            n.split("/")[-1] == "train_rand.txt"
            for n in z.namelist()
        )

    atomic(devkit, payload)

with zipfile.ZipFile(devkit) as z:
    def read_member(name):
        matches = [
            n for n in z.namelist()
            if n.split("/")[-1] == name
        ]
        assert len(matches) == 1, f"Expected one {name}"
        return z.read(matches[0]).decode()

    mapping = read_member(
        "train_mapping.txt"
    ).splitlines()
    order = [
        int(v)
        for v in re.findall(
            r"\d+",
            read_member("train_rand.txt")
        )
    ]

assert len(order) == 7481
assert len(set(order)) == 7481
assert min(order) >= 1
assert max(order) <= len(mapping)

# Identify original driving sequences
by_drive = defaultdict(list)
frame_drive = {}
unmapped = 0
for i, index in enumerate(order):
    fid = f"{i:06d}"
    parts = mapping[index - 1].split()
    if len(parts) < 3:
        unmapped += 1
        continue

    group = "/".join(parts[:2])
    frame_drive[fid] = group
    if fid not in pilot:
        by_drive[group].append(fid)

print("Eligible drives:", len(by_drive))
print("Unmapped frames:", unmapped)

# Drive-disjoint train / validation / test split


def group_split(by_drive, sizes, seed):
    rng = random.Random(seed)
    groups = sorted(by_drive)
    assert len(groups) >= 5
    n_hold = max(1, round(len(groups) * 0.2))
    for attempt in range(1000):
        shuffled = groups.copy()
        rng.shuffle(shuffled)
        assigned = {
            "val": shuffled[:n_hold],
            "test": shuffled[n_hold:2 * n_hold],
            "train": shuffled[2 * n_hold:]
        }
        pools = {
            split: sorted(
                fid
                for group in assigned[split]
                for fid in by_drive[group]
            )
            for split in sizes
        }
        if all(
            len(pools[s]) >= sizes[s]
            for s in sizes
        ):
            return {
                s: sorted(
                    rng.sample(pools[s], sizes[s])
                )
                for s in sizes
            }

    raise RuntimeError(
        "Could not find a valid drive-level split."
    )

split_path = CACHE / "split_manifest.json"
if split_path.exists():
    split_info = json.loads(
        split_path.read_text()
    )
    assert split_info["sizes"] == SIZES
    assert split_info["seed"] == SEED
    assert split_info["devkit_sha256"] == sha(
        devkit.read_bytes()
    )
    assert set(split_info["excluded_pilot_ids"]) == pilot
    splits = split_info["splits"]
else:
    splits = group_split(
        by_drive,
        SIZES,
        SEED
    )
    split_info = {
        "seed": SEED,
        "sizes": SIZES,
        "splits": splits,
        "devkit_sha256": sha(devkit.read_bytes()),
        "excluded_pilot_ids": sorted(pilot)
    }
    save_json(split_path, split_info)

# Check split independence
sets = [
    set(splits[s])
    for s in SIZES
]
all_ids = sorted(set.union(*sets))
assert len(all_ids) == sum(SIZES.values())
assert not (set(all_ids) & pilot)
assert all(
    len(splits[s]) == SIZES[s]
    for s in SIZES
)
groups = {
    s: set(frame_drive[f] for f in splits[s])
    for s in SIZES
}
assert not (groups["train"] & groups["val"])
assert not (groups["train"] & groups["test"])
assert not (groups["val"] & groups["test"])
print("\nDataset Split:")
for split, ids in splits.items():
    print(
        split,
        "| Images:", len(ids),
        "| Drives:", len(groups[split])
    )

print("ID and drive overlap: NONE")

# Download Images and Labels with Recovery
ARCHIVES = {
    "image_2": (
        "data_object_image_2.zip",
        ".png"
    ),
    "label_2": (
        "data_object_label_2.zip",
        ".txt"
    )
}
manifest_path = CACHE / "download_manifest.json"
manifest = (
    json.loads(manifest_path.read_text())
    if manifest_path.exists()
    else {}
)

for kind, (name, ext) in ARCHIVES.items():
    records = manifest.get(kind, {})
    def dest(fid):
        return CACHE / "training" / kind / (fid + ext)

    ready = all(
        f in records
        and dest(f).is_file()
        and sha(dest(f).read_bytes()) == records[f]["sha256"]
        for f in all_ids
    )
    if ready:
        print(kind, "already verified")
        continue

    local = next(
        (
            d / name
            for d in local_dirs
            if (d / name).is_file()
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
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "remotezip"
                ])

            from remotezip import RemoteZip
            url = get_url(name)
            with requests.get(
                url,
                headers={
                    "Range": "bytes=0-0",
                    "Accept-Encoding": "identity"
                },
                stream=True,
                timeout=30
            ) as response:
                if (
                    response.status_code != 206
                    or not response.headers.get("Content-Range")
                ):
                    raise RuntimeError(
                        "Partial downloads unsupported."
                    )

            archive = RemoteZip(
                url,
                timeout=60,
                initial_buffer_size=4 * 1024 * 1024
            )

        with archive as z:
            index = {
                "/".join(n.split("/")[-3:]): n
                for n in z.namelist()
                if n.endswith(ext)
            }
            selected = [
                (
                    fid,
                    z.getinfo(
                        index[f"training/{kind}/{fid}{ext}"]
                    )
                )
                for fid in all_ids
            ]
            selected.sort(
                key=lambda item: item[1].header_offset
            )
            for i, (fid, info) in enumerate(selected, 1):
                path = dest(fid)
                data = (
                    path.read_bytes()
                    if path.exists()
                    else b""
                )
                if (
                    not path.exists()
                    or len(data) != info.file_size
                    or zlib.crc32(data) != info.CRC
                ):
                    data = z.read(info)
                    assert len(data) == info.file_size
                    assert zlib.crc32(data) == info.CRC
                    atomic(path, data)

                records[fid] = {
                    "bytes": len(data),
                    "sha256": sha(data)
                }
                if i % 50 == 0 or i == len(selected):
                    manifest[kind] = records
                    save_json(
                        manifest_path,
                        manifest
                    )
                    print(
                        f"{kind}: {i}/{len(selected)} checked",
                        flush=True
                    )
    except Exception as e:
        raise RuntimeError(
            f"{name}: {type(e).__name__}. "
            "Rerun with fresh official link or a local ZIP. "
            "Saved files will be reused."
        ) from None
    finally:
        del url

    assert all(f in records for f in all_ids)

# Convert and validate labels


def convert_labels(text, w, h):
    boxes = []
    stats = Counter()
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue

        if len(p) != 15 or not all(
            math.isfinite(float(v))
            for v in p[1:]
        ):
            raise ValueError(
                "Invalid original KITTI annotation."
            )

        cls = p[0]

        # Keep only target classes
        if cls not in CLASS_ID:
            stats["excluded:" + cls] += 1
            continue

        # Original KITTI bounding box
        x1, y1, x2, y2 = map(float, p[4:8])

        # Remove invalid bounding boxes
        if x2 <= x1 or y2 <= y1:
            stats["invalid_target_box"] += 1
            continue

        old = (x1, y1, x2, y2)

        # Clip bounding boxes to image boundaries
        x1 = max(0, x1)
        x2 = min(w, x2)
        y1 = max(0, y1)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            stats["invalid_target_box"] += 1
            continue

        if old != (x1, y1, x2, y2):
            stats["clipped_target_box"] += 1

        # Convert XYXY to normalized YOLO XYWH
        x_center = (x1 + x2) / (2 * w)
        y_center = (y1 + y2) / (2 * h)
        box_width = (x2 - x1) / w
        box_height = (y2 - y1) / h
        row = (
            CLASS_ID[cls],
            x_center,
            y_center,
            box_width,
            box_height
        )
        assert all(
            0 <= v <= 1
            for v in row[1:]
        )
        assert box_width > 0
        assert box_height > 0
        boxes.append(row)
        stats[cls] += 1

    return boxes, stats

# Bounding Box Unit Tests
example = "Car 0 0 0 100 50 300 150 1 1 1 0 0 10 0"
box, _ = convert_labels(
    example,
    640,
    400
)
expected = (
    0,
    0.3125,
    0.25,
    0.3125,
    0.25
)
assert all(
    abs(a - b) < 1e-10
    for a, b in zip(box[0], expected)
)
clipped_example = example.replace(
    "100 50 300 150",
    "-10 50 300 150"
)
_, clipped_stats = convert_labels(
    clipped_example,
    640,
    400
)
assert clipped_stats["clipped_target_box"] == 1
print("\nLabel conversion tests: PASS")

# Build the YOLO dataset
rows = []
cleaning = {}
for split, ids in splits.items():
    stats = Counter()
    for i, fid in enumerate(ids, 1):
        image = (
            CACHE / "training/image_2" / (fid + ".png")
        ).read_bytes()
        label = (
            CACHE / "training/label_2" / (fid + ".txt")
        ).read_bytes()

        # Check file integrity
        assert sha(image) == (
            manifest["image_2"][fid]["sha256"]
        )
        assert sha(label) == (
            manifest["label_2"][fid]["sha256"]
        )

        # Verify image
        with Image.open(BytesIO(image)) as img:
            w, h = img.size
            img.verify()

        # Convert annotations
        boxes, counts = convert_labels(
            label.decode(),
            w,
            h
        )
        stats.update(counts)
        stats["empty_target_images"] += int(not boxes)

        # Save image
        target = (
            DATA / "images" / split / (fid + ".png")
        )
        if (
            not target.exists()
            or sha(target.read_bytes()) != sha(image)
        ):
            atomic(target, image)

        # Save YOLO labels
        txt = "".join(
            f"{c} {x:.8f} {y:.8f} {bw:.8f} {bh:.8f}\n"
            for c, x, y, bw, bh in boxes
        )
        atomic(
            DATA / "labels" / split / (fid + ".txt"),
            txt.encode()
        )
        rows.append({
            "split": split,
            "frame_id": fid,
            "drive": frame_drive[fid],
            "width": w,
            "height": h,
            "objects": len(boxes)
        })

    cleaning[split] = dict(stats)

    # Verify image / label matching
    image_ids = {
        p.stem
        for p in (DATA / "images" / split).glob("*.png")
    }
    label_ids = {
        p.stem
        for p in (DATA / "labels" / split).glob("*.txt")
    }
    assert image_ids == set(ids)
    assert label_ids == set(ids)
    print(
        split,
        "prepared",
        len(ids),
        "images"
    )

# Dataset YAML
dataset_yaml = ROOT / "configs" / (TAG + ".yaml")
dataset_config = {
    "path": str(DATA),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {
        i: name
        for i, name in enumerate(NAMES)
    }
}
atomic(
    dataset_yaml,
    yaml.safe_dump(
        dataset_config,
        sort_keys=False
    ).encode()
)
pd.DataFrame(rows).to_csv(
    OUT / "frame_split_manifest.csv",
    index=False
)
print("\nYOLO Dataset Configuration:")
print(dataset_yaml.read_text())

# Class counts
class_table = pd.DataFrame({
    s: {
        name: cleaning[s].get(name, 0)
        for name in NAMES
    }
    for s in SIZES
})
class_table.to_csv(
    OUT / "class_distribution.csv"
)
print("\nClass Distribution:")
print(class_table.to_string())

# Inspect labels
fig, axes = plt.subplots(
    2,
    2,
    figsize=(15, 8),
    layout="constrained"
)
for ax, fid in zip(
    axes.flat,
    splits["train"][:4]
):
    image_path = (
        DATA / "images/train" / (fid + ".png")
    )
    label_path = (
        DATA / "labels/train" / (fid + ".txt")
    )
    with Image.open(image_path) as img:
        w, h = img.size
        ax.imshow(img)

    for line in label_path.read_text().splitlines():
        c, x, y, bw, bh = map(
            float,
            line.split()
        )

        # Convert normalized YOLO labels back to pixels
        x1 = (x - bw / 2) * w
        y1 = (y - bh / 2) * h
        rect = Rectangle(
            (x1, y1),
            bw * w,
            bh * h,
            fill=False,
            edgecolor="lime",
            linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            y1,
            NAMES[int(c)],
            color="white",
            fontsize=8,
            bbox={
                "fc": "black",
                "alpha": 0.6
            }
        )

    ax.set_title(f"KITTI Frame: {fid}")
    ax.axis("off")

fig.savefig(
    OUT / "yolo_label_preview.png",
    dpi=140
)
plt.show()
plt.close(fig)

# Plot class counts
ax = class_table.plot.bar(
    figsize=(10, 5),
    rot=0,
    title="Target Instances by Dataset Split",
    color=["#2563eb", "#16a34a", "#ea580c"]
)
ax.set_xlabel("Object Class")
ax.set_ylabel("Number of Objects")
ax.grid(
    axis="y",
    alpha=0.25
)
ax.figure.tight_layout()
ax.figure.savefig(
    OUT / "class_distribution.png",
    dpi=140
)
plt.show()
plt.close(ax.figure)

# Save the dataset report
coverage = bool(
    (class_table > 0).all().all()
)
report = {
    "stage_05A": (
        "PASS"
        if coverage
        else "REVIEW_CLASS_COVERAGE"
    ),
    "sizes": SIZES,
    "classes": NAMES,
    "drive_counts": {
        s: len(v)
        for s, v in groups.items()
    },
    "frame_overlap": False,
    "drive_overlap": False,
    "pilot_ids_excluded": len(pilot),
    "class_counts": class_table.to_dict(),
    "cleaning": cleaning,
    "cache": str(CACHE),
    "dataset_root": str(DATA),
    "dataset_yaml": str(dataset_yaml),
    "split_manifest": str(split_path),
    "raw_cache_bytes": sum(
        manifest[k][f]["bytes"]
        for k in ARCHIVES
        for f in all_ids
    ),
    "evaluation_scope": (
        "Three target classes; DontCare and other classes "
        "omitted from YOLO labels; not official KITTI AP"
    ),
    "training": "NOT_STARTED"
}
save_json(
    OUT / "stage05a_status.json",
    report
)
save_json(
    ROOT / "outputs/stage05a_status.json",
    report
)
print("\n" + "=" * 60)
print("STAGE 05A — FINAL REPORT")
print("=" * 60)
print(json.dumps(report, indent=2))
print(
    "\nSTAGE 05A CHECKS: PASS"
    if coverage
    else "\nSTAGE 05A: REVIEW CLASS COVERAGE"
)
print("\nPersistent cache:", CACHE)
print("Dataset YAML:", dataset_yaml)
print("Results saved to:", OUT)

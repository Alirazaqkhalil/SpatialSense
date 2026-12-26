# SpatialSense — Stage 05D
# Final Test Evaluation & Prediction Export
from google.colab import drive
from pathlib import Path
from collections import Counter
import sys, subprocess, importlib.util
import json, hashlib, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from IPython.display import display, SVG

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")

# Check prerequisites
a = json.loads(
    (ROOT / "outputs/stage05a_status.json").read_text()
)
b = json.loads(
    (ROOT / "outputs/stage05b_status.json").read_text()
)
c = json.loads(
    (ROOT / "outputs/stage05c_status.json").read_text()
)
assert a["stage_05A"] == b["stage_05B"] == c["stage_05C"] == "PASS"
assert c["epochs_completed"] == 50
assert not c["test_used"]
DATA = Path(a["dataset_root"])
YAML = Path(a["dataset_yaml"])
WEIGHTS = Path(c["best_weights"])
NAMES = a["classes"]
OUT = (
    ROOT /
    "outputs/kitti/yolo_1000_250_250_seed42/test_evaluation"
)
OUT.mkdir(parents=True, exist_ok=True)

# Check the held-out dataset
ids = set(
    json.loads(
        Path(a["split_manifest"]).read_text()
    )["splits"]["test"]
)
assert len(ids) == a["sizes"]["test"] == 250
images = sorted(
    (DATA / "images/test").glob("*.png")
)
assert {
    p.stem for p in images
} == ids, "Rerun 05A to restore runtime data."
assert {
    p.stem
    for p in (DATA / "labels/test").glob("*.txt")
} == ids
assert YAML.is_file()
assert WEIGHTS.is_file()

# Load Trained Model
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

assert ultralytics.__version__ == b["ultralytics"]
assert torch.cuda.is_available(), "Select a GPU runtime."
model = YOLO(str(WEIGHTS))
assert model.names == dict(enumerate(NAMES))

# Evaluate the held-out test split
metrics = model.val(
    data=str(YAML),
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    workers=2,
    conf=0.001,
    iou=0.7,
    max_det=300,
    plots=True,
    project=str(OUT),
    name="ultralytics_test",
    exist_ok=True
)
box = metrics.box
overall = {
    "precision": float(box.mp),
    "recall": float(box.mr),
    "mAP50": float(box.map50),
    "mAP50_95": float(box.map)
}

# Per-class detection metrics
rows = []
for j, cls in enumerate(box.ap_class_index):
    cls = int(cls)
    p, r, ap50, ap = map(
        float,
        box.class_result(j)
    )
    rows.append({
        "class_id": cls,
        "class_name": NAMES[cls],
        "instances": a["class_counts"]["test"][NAMES[cls]],
        "precision": p,
        "recall": r,
        "AP50": ap50,
        "AP50_95": ap
    })

assert {
    row["class_id"] for row in rows
} == set(range(len(NAMES)))
assert all(
    math.isfinite(v) and 0 <= v <= 1
    for v in overall.values()
)
per_class = pd.DataFrame(rows).sort_values("class_id")
per_class.to_csv(
    OUT / "test_class_metrics.csv",
    index=False
)
print("\nHeld-out test metrics:", overall)
print(per_class.to_string(index=False))

# Intersection over Union (IoU)
CONF = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70


def iou_xyxy(a, b):
    ix = max(
        0.0,
        min(a[2], b[2]) - max(a[0], b[0])
    )
    iy = max(
        0.0,
        min(a[3], b[3]) - max(a[1], b[1])
    )
    intersection = ix * iy
    area_a = (
        max(0.0, a[2] - a[0]) *
        max(0.0, a[3] - a[1])
    )
    area_b = (
        max(0.0, b[2] - b[0]) *
        max(0.0, b[3] - b[1])
    )
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0

# Match detections to labels


def greedy_match(pred, gt, threshold=0.5):
    available = set(range(len(gt)))
    matched = []

    # Match higher-confidence detections first
    for k in sorted(
        range(len(pred)),
        key=lambda i: -pred[i]["confidence"]
    ):
        p = pred[k]
        candidates = [
            (iou_xyxy(p["box"], gt[j]["box"]), j)
            for j in sorted(available)
            if gt[j]["class_id"] == p["class_id"]
        ]
        score, j = max(
            candidates,
            default=(0.0, -1)
        )
        if j >= 0 and score >= threshold:
            available.remove(j)
            matched.append(
                (k, j, score)
            )

    return matched

# IoU and Matching Unit Tests
assert iou_xyxy(
    [0, 0, 10, 10],
    [0, 0, 10, 10]
) == 1.0
assert iou_xyxy(
    [0, 0, 10, 10],
    [10, 10, 20, 20]
) == 0.0
g = [
    {
        "class_id": 0,
        "box": [0, 0, 10, 10]
    }
]
p = [
    {**g[0], "confidence": 0.9},
    {**g[0], "confidence": 0.8},
    {
        "class_id": 1,
        "box": [0, 0, 10, 10],
        "confidence": 0.99
    }
]
assert greedy_match(p, g) == [(0, 0, 1.0)]
print("IoU and duplicate/wrong-class matching tests: PASS")

# Read ground-truth boxes


def read_gt(fid, w, h):
    gt = []
    for line in (
        DATA / "labels/test" / f"{fid}.txt"
    ).read_text().splitlines():
        cls, x, y, bw, bh = map(
            float,
            line.split()
        )
        gt.append({
            "class_id": int(cls),
            "box": [
                (x - bw / 2) * w,
                (y - bh / 2) * h,
                (x + bw / 2) * w,
                (y + bh / 2) * h
            ]
        })

    return gt

# Run inference
detections = []
frames = []
matches = []
counts = {
    i: Counter()
    for i in range(len(NAMES))
}
preview = {}
preview_ids = sorted(ids)[:4]
results = model.predict(
    source=str(DATA / "images/test"),
    stream=True,
    batch=8,
    imgsz=640,
    device=0,
    conf=CONF,
    iou=NMS_IOU,
    max_det=300,
    verbose=False
)
seen = set()

# Count matched and unmatched detections
for result in results:
    fid = Path(result.path).stem
    assert fid in ids and fid not in seen
    seen.add(fid)
    h, w = result.orig_shape
    gt = read_gt(fid, w, h)
    pred = [
        {
            "class_id": int(cls),
            "confidence": float(conf),
            "box": xyxy.tolist()
        }
        for cls, conf, xyxy in zip(
            result.boxes.cls.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.xyxy.cpu().numpy()
        )
    ]
    pairs = greedy_match(
        pred,
        gt,
        MATCH_IOU
    )
    tp = {
        k for k, _, _ in pairs
    }
    used_gt = {
        j for _, j, _ in pairs
    }
    for k, item in enumerate(pred):
        cls = item["class_id"]
        assert cls in counts
        assert all(
            math.isfinite(v)
            for v in item["box"]
        )
        counts[cls][
            "TP" if k in tp else "FP"
        ] += 1
        detections.append([
            fid,
            k,
            cls,
            NAMES[cls],
            item["confidence"],
            *item["box"]
        ])

    for j, item in enumerate(gt):
        counts[item["class_id"]]["FN"] += int(
            j not in used_gt
        )
        counts[item["class_id"]]["GT"] += 1

    for k, j, score in pairs:
        matches.append([
            fid,
            k,
            j,
            score
        ])

    frames.append([
        fid,
        w,
        h,
        len(gt),
        len(pred),
        result.speed["inference"]
    ])
    if fid in preview_ids:
        preview[fid] = (gt, pred)

assert seen == ids

# Export detections for fusion
pred_df = pd.DataFrame(
    detections,
    columns=[
        "frame_id",
        "detection_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2"
    ]
)
pred_df.to_csv(
    OUT / "test_detections_xyxy.csv",
    index=False
)
frame_df = pd.DataFrame(
    frames,
    columns=[
        "frame_id",
        "width",
        "height",
        "gt_count",
        "detection_count",
        "inference_ms"
    ]
)
frame_df.to_csv(
    OUT / "test_frame_manifest.csv",
    index=False
)
pd.DataFrame(
    matches,
    columns=[
        "frame_id",
        "detection_id",
        "gt_yolo_row",
        "iou"
    ]

).to_csv(
    OUT / "fixed_threshold_matches.csv",
    index=False
)

# Metrics at the fixed score threshold
fixed = []
for i in range(len(NAMES)):
    q = counts[i]
    assert q["TP"] + q["FN"] == q["GT"]
    assert q["GT"] == (
        a["class_counts"]["test"][NAMES[i]]
    )
    precision = q["TP"] / max(
        1,
        q["TP"] + q["FP"]
    )
    recall = q["TP"] / max(
        1,
        q["TP"] + q["FN"]
    )
    f1 = (
        2 * precision * recall /
        max(1e-12, precision + recall)
    )
    fixed.append({
        "class_name": NAMES[i],
        "TP": q["TP"],
        "FP": q["FP"],
        "FN": q["FN"],
        "precision": precision,
        "recall": recall,
        "F1": f1
    })

fixed_df = pd.DataFrame(fixed)
fixed_df.to_csv(
    OUT / "fixed_threshold_metrics.csv",
    index=False
)
print("\nFixed confidence=0.25, matching IoU=0.50:")
print(fixed_df.to_string(index=False))

# Compare labels and predictions
fig, axes = plt.subplots(
    4,
    2,
    figsize=(16, 11),
    layout="constrained"
)
for i, fid in enumerate(preview_ids):
    with Image.open(
        DATA / "images/test" / f"{fid}.png"
    ) as im:
        for ax, items, title, color in [
            (
                axes[i, 0],
                preview[fid][0],
                "Ground Truth",
                "lime"
            ),
            (
                axes[i, 1],
                preview[fid][1],
                "Prediction",
                "orange"
            )
        ]:
            ax.imshow(im)
            for item in items:
                x1, y1, x2, y2 = item["box"]
                ax.add_patch(
                    Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        fill=False,
                        ec=color,
                        lw=1.4
                    )
                )
                label = NAMES[item["class_id"]]
                if "confidence" in item:
                    label += f" {item['confidence']:.2f}"

                ax.text(
                    x1,
                    y1,
                    label,
                    color=color,
                    fontsize=7,
                    bbox={
                        "fc": "black",
                        "alpha": 0.6,
                        "pad": 1
                    }
                )

            ax.set_title(f"{fid} | {title}")
            ax.axis("off")

fig.savefig(
    OUT / "test_gt_vs_predictions.png",
    dpi=150
)
plt.show()
plt.close(fig)

# Plot per-class AP
ax = per_class.set_index("class_name")[
    ["AP50", "AP50_95"]
].plot.bar(
    figsize=(9, 4),
    rot=0,
    ylim=(0, 1),
    title="Held-out Test Average Precision"
)
ax.grid(
    axis="y",
    alpha=0.3
)
ax.figure.tight_layout()
ax.figure.savefig(
    OUT / "test_ap_per_class.png",
    dpi=150
)
plt.show()
plt.close(ax.figure)

# Confusion matrix
for p in sorted(
    (OUT / "ultralytics_test").glob(
        "confusion_matrix_normalized.*"
    )
):
    if p.suffix.lower() == ".png":
        with Image.open(p) as im:
            display(im.copy())
    elif p.suffix.lower() == ".svg":
        display(
            SVG(filename=str(p))
        )

# Save test report
report = {
    "stage_05D": "PASS",
    "dataset": "local held-out KITTI labeled training split",
    "test_images": len(seen),
    "gt_objects": int(frame_df.gt_count.sum()),
    "overall": overall,
    "per_class": per_class.to_dict("records"),
    "fixed_threshold": {
        "confidence": CONF,
        "matching_iou": MATCH_IOU,
        "nms_iou": NMS_IOU,
        "per_class": fixed
    },
    "val_mode_ms_per_image": {
        k: float(v)
        for k, v in metrics.speed.items()
    },
    "prediction_count": len(pred_df),
    "frames_with_no_predictions": int(
        (frame_df.detection_count == 0).sum()
    ),
    "predictions_csv": str(
        OUT / "test_detections_xyxy.csv"
    ),
    "frames_csv": str(
        OUT / "test_frame_manifest.csv"
    ),
    "weights": str(WEIGHTS),
    "weights_sha256": hashlib.sha256(
        WEIGHTS.read_bytes()
    ).hexdigest(),
    "scope": (
        "2D three-class evaluation; "
        "non-target and DontCare omitted; "
        "not official KITTI AP"
    ),
    "training_performed": False,
    "fusion": "NOT_STARTED"
}
path = ROOT / "outputs/stage05d_status.json"
tmp = path.with_suffix(".json.part")
tmp.write_text(
    json.dumps(report, indent=2)
)
tmp.replace(path)
print(json.dumps(report, indent=2))
print("STAGE 05D CHECKS: PASS")

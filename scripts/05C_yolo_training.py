# SpatialSense — Stage 05C
# Main YOLO Training, Validation & Checkpoint Recovery
from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import shutil
import sys
import subprocess
import importlib.util
import uuid
import math
import pandas as pd
import matplotlib.pyplot as plt

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
OUT = ROOT / "outputs"

# Check prerequisites
a = json.loads(
    (OUT / "stage05a_status.json").read_text()
)
b = json.loads(
    (OUT / "stage05b_status.json").read_text()
)
assert a["stage_05A"] == "PASS"
assert b["stage_05B"] == "PASS"
assert b["optimizer_restored"]
assert b["resumed_epochs"] == [2, 3]
cfg = json.loads(
    Path(b["main_config"]).read_text()
)
args = dict(cfg["train_kwargs"])
DATA = Path(a["dataset_root"])
WEIGHTS = Path(cfg["model_path"])
N = int(args["epochs"])
assert N == 50
assert WEIGHTS.is_file()
assert Path(args["data"]) == Path(a["dataset_yaml"])
split_info = json.loads(
    Path(a["split_manifest"]).read_text()
)

# Verify train and validation data only
for split in ("train", "val"):
    expected = set(
        split_info["splits"][split]
    )
    assert len(expected) == a["sizes"][split]
    assert {
        p.stem
        for p in (DATA / "images" / split).glob("*.png")
    } == expected, "Restore 05A runtime data."
    assert {
        p.stem
        for p in (DATA / "labels" / split).glob("*.txt")
    } == expected

# Check dependencies and GPU
if importlib.util.find_spec("ultralytics") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        f"ultralytics=={cfg['ultralytics']}"
    ])

import torch
import ultralytics
from ultralytics import YOLO

assert ultralytics.__version__ == cfg["ultralytics"], \
    "Use the same Ultralytics version as 05B."

assert torch.cuda.is_available(), \
    "Select a GPU runtime."

print("GPU:", torch.cuda.get_device_name(0))

# Experiment settings
NAME = "yolo11n_kitti_baseline_seed42"
RUN = Path(args["project"]) / NAME
SNAP = RUN / "recovery"
CSV = RUN / "results.csv"
LAST = RUN / "weights/last.pt"
BEST = RUN / "weights/best.pt"
FILES = (
    "last.pt",
    "best.pt",
    "results.csv"
)

# Atomic file writes


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(
        json.dumps(obj, indent=2)
    )
    tmp.replace(path)


def atomic_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    assert digest(src) == digest(tmp)
    tmp.replace(dst)

# Guard run configuration
lock = ROOT / "configs" / (NAME + "_lock.json")
identity = {
    "config": cfg,
    "split_sha": digest(
        Path(a["split_manifest"])
    ),
    "yaml_sha": digest(
        Path(args["data"])
    ),
    "weights_sha": digest(WEIGHTS)
}
if lock.exists():
    assert json.loads(lock.read_text()) == identity, \
        "Experiment configuration changed."
else:
    assert not RUN.exists(), \
        "Existing unregistered run; do not overwrite."

    atomic_json(lock, identity)

# Check prior training state


def history(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    epoch = pd.to_numeric(df["epoch"])
    assert (epoch == epoch.astype(int)).all()
    assert epoch.tolist() == list(
        range(1, len(df) + 1)
    )
    return df


def valid_snapshot(folder):
    try:
        m = json.loads(
            (folder / "manifest.json").read_text()
        )
        e = int(m["epoch"])
        assert folder.name == f"epoch_{e:03d}"
        assert 1 <= e <= N
        assert all(
            digest(folder / name) == m["sha256"][name]
            for name in FILES
        )
        assert len(
            history(folder / "results.csv")
        ) == e
        return e
    except Exception:
        return None

# Checkpoint snapshots


def backup_epoch(trainer):
    e = int(trainer.epoch) + 1
    assert Path(trainer.save_dir).resolve() == RUN.resolve()
    assert len(history(CSV)) == e
    SNAP.mkdir(
        parents=True,
        exist_ok=True
    )
    dest = SNAP / f"epoch_{e:03d}"
    assert not dest.exists()
    temp = SNAP / (
        f".partial_{e:03d}_" + uuid.uuid4().hex
    )
    temp.mkdir()
    for src, name in zip(
        (LAST, BEST, CSV),
        FILES
    ):
        atomic_copy(
            src,
            temp / name
        )

    atomic_json(
        temp / "manifest.json",
        {
            "epoch": e,
            "sha256": {
                name: digest(temp / name)
                for name in FILES
            }
        }
    )
    temp.rename(dest)
    assert valid_snapshot(dest) == e

    # Keep two newest verified snapshots
    good = sorted(
        (
            p
            for p in SNAP.glob("epoch_*")
            if valid_snapshot(p) is not None
        ),
        key=lambda p: int(p.name.split("_")[1])
    )
    for older in good[:-2]:
        shutil.rmtree(older)

    print(
        f"RECOVERY SNAPSHOT: epoch {e}/{N} saved and verified",
        flush=True
    )

# Restore the latest valid snapshot
valid = [
    (valid_snapshot(p), p)
    for p in SNAP.glob("epoch_*")
]
valid = sorted(
    [
        (e, p)
        for e, p in valid
        if e is not None
    ],
    reverse=True
)
start = 0
if valid:
    start, selected = valid[0]
    archive = RUN / (
        "before_restore_" +
        datetime.now(timezone.utc).strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )
    archive.mkdir()
    for name, target in zip(
        FILES,
        (LAST, BEST, CSV)
    ):
        if target.exists():
            atomic_copy(
                target,
                archive / name
            )

        atomic_copy(
            selected / name,
            target
        )

    # Preserve corrupted snapshots for diagnosis
    for folder in SNAP.glob("epoch_*"):
        if valid_snapshot(folder) is None:
            folder.rename(
                SNAP / (
                    ".invalid_" +
                    folder.name +
                    "_" +
                    uuid.uuid4().hex
                )
            )

    print(f"RECOVERY: restored epoch {start}/{N}")
elif RUN.exists():
    raise RuntimeError(
        "Existing run but no valid recovery snapshot. "
        "Do not delete it; report this error."
    )

# Check training initialization


def check_start(trainer):
    assert Path(trainer.save_dir).resolve() == RUN.resolve()
    assert len(
        trainer.train_loader.dataset
    ) == a["sizes"]["train"]
    assert len(
        trainer.test_loader.dataset
    ) == a["sizes"]["val"]
    assert int(trainer.start_epoch) == start
    if start:
        assert bool(trainer.optimizer.state), \
            "Optimizer not restored."

    print("TRAIN/VAL SIZE CHECK: PASS")

# Run training and validation
run_args = dict(args)
run_args.update(
    name=NAME,
    exist_ok=True
)
if start < N:
    # Resume Interrupted Training
    if start:
        model = YOLO(str(LAST))
        assert int(
            model.ckpt.get("epoch", -1)
        ) == start - 1
        assert model.ckpt.get("optimizer")
        assert model.ckpt["optimizer"].get("state")
        model.add_callback(
            "on_train_start",
            check_start
        )
        model.add_callback(
            "on_model_save",
            backup_epoch
        )
        model.train(resume=True)

    # Start New Training
    else:
        model = YOLO(str(WEIGHTS))
        model.add_callback(
            "on_train_start",
            check_start
        )
        model.add_callback(
            "on_model_save",
            backup_epoch
        )
        model.train(**run_args)
else:
    print(
        "All 50 epochs already saved. "
        "No additional training."
    )

# Check training completion
assert valid_snapshot(
    SNAP / f"epoch_{N:03d}"
) == N
df = history(CSV)
assert len(df) == N
assert BEST.is_file()
best = YOLO(str(BEST))
assert best.names == dict(
    enumerate(a["classes"])
), "Unexpected class names."
metrics = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)"
]
losses = [
    "box_loss",
    "cls_loss",
    "dfl_loss"
]
required = metrics + [
    f"{s}/{loss}"
    for s in ("train", "val")
    for loss in losses
]
assert all(
    c in df.columns
    for c in required
)
assert all(
    math.isfinite(float(v))
    for c in required
    for v in df[c]
)

# Plot training and validation loss
fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 4)
)
for ax, loss in zip(axes, losses):
    for s in ("train", "val"):
        ax.plot(
            df["epoch"],
            df[f"{s}/{loss}"],
            label=s
        )

    ax.set(
        title=loss,
        xlabel="Epoch",
        ylabel="Loss"
    )
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()
fig.savefig(
    RUN / "loss_curves.png",
    dpi=150
)
plt.show()
plt.close(fig)

# Plot validation metrics
fig, ax = plt.subplots(
    figsize=(10, 5)
)
for col in metrics:
    ax.plot(
        df["epoch"],
        df[col],
        label=col.split("/")[1]
    )

ax.set(
    xlabel="Epoch",
    ylabel="Validation metric",
    ylim=(0, 1.03)
)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(
    RUN / "validation_metrics.png",
    dpi=150
)
plt.show()
plt.close(fig)

# Save training report
peak = df.loc[
    df["metrics/mAP50-95(B)"].idxmax()
]
report = {
    "stage_05C": "PASS",
    "epochs_completed": len(df),
    "resumed_from_saved_epoch": start,
    "run": str(RUN),
    "best_weights": str(BEST),
    "last_weights": str(LAST),
    "peak_val_mAP50_95_epoch": int(peak["epoch"]),
    "peak_val_metrics": {
        c: float(peak[c])
        for c in metrics
    },
    "last_val_metrics": {
        c: float(df.iloc[-1][c])
        for c in metrics
    },
    "test_used": False,
    "recovery_snapshots": 2
}
atomic_json(
    OUT / "stage05c_status.json",
    report
)
print(json.dumps(report, indent=2))
print("STAGE 05C CHECKS: PASS")

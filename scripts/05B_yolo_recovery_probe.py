# SpatialSense — Stage 05B
# YOLO Configuration & Checkpoint Recovery Test
from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone
import sys, subprocess, importlib.util
import json, random, shutil, gc
import yaml

drive.mount("/content/drive")
ROOT = Path("/content/drive/MyDrive/SpatialSense")
OUT = ROOT / "outputs"

# Check prerequisites
stage = json.loads(
    (OUT / "stage05a_status.json").read_text()
)
assert stage["stage_05A"] == "PASS", "Complete Stage 05A first."
DATA = Path(stage["dataset_root"])
DATA_YAML = Path(stage["dataset_yaml"])
NAMES = stage["classes"]
for split in ("train", "val"):
    images = sorted(
        (DATA / "images" / split).glob("*.png")
    )
    labels = {
        p.stem
        for p in (DATA / "labels" / split).glob("*.txt")
    }
    assert len(images) == stage["sizes"][split], \
        "Rerun 05A to restore runtime data."

    assert {p.stem for p in images} == labels

assert DATA_YAML.is_file()

# Check dependencies and GPU
if importlib.util.find_spec("ultralytics") is None:
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "ultralytics==8.4.253"
    ])

import torch
import ultralytics
from ultralytics import YOLO

assert torch.cuda.is_available(), \
    "Select a GPU runtime in Colab."

print("GPU:", torch.cuda.get_device_name(0))
print("Ultralytics:", ultralytics.__version__)

# Atomic file writes


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def atomic_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copy2(src, tmp)
    assert tmp.stat().st_size == src.stat().st_size
    tmp.replace(dst)

# Load Pretrained Model
WEIGHTS = ROOT / "weights" / "yolo11n.pt"
if not WEIGHTS.is_file():
    base = YOLO("yolo11n.pt")
    atomic_copy(Path(base.ckpt_path), WEIGHTS)
    del base

model = YOLO(str(WEIGHTS))
model.info()

# Training settings
# Main training will NOT start in this stage.
RUN_ROOT = ROOT / "runs" / "module_a"
RUN_ROOT.mkdir(parents=True, exist_ok=True)
main_args = {
    "data": str(DATA_YAML),
    "epochs": 50,
    "batch": 8,
    "imgsz": 640,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "seed": 42,
    "deterministic": True,
    "device": 0,
    "amp": True,
    "workers": 2,
    "patience": 0,
    "save": True,
    "save_period": 5,
    "plots": True,
    "project": str(RUN_ROOT)
}

# Prepare the checkpoint probe
probe_name = "recovery_probe_" + datetime.now(
    timezone.utc
).strftime("%Y%m%d_%H%M%S_%f")
probe_run = RUN_ROOT / probe_name
assert not probe_run.exists()
probe_cfg = ROOT / "configs" / probe_name
probe_cfg.mkdir(parents=True, exist_ok=False)


def choose_images(split, n):
    rng = random.Random(42)
    pool = sorted(
        (DATA / "images" / split).glob("*.png")
    )
    by_class = {
        i: []
        for i in range(len(NAMES))
    }

    # Ensure that all target classes are represented
    for img in pool:
        label = (
            DATA / "labels" / split / (img.stem + ".txt")
        )
        classes = {
            int(line.split()[0])
            for line in label.read_text().splitlines()
            if line.strip()
        }
        for cls in classes:
            by_class[cls].append(img)

    selected = {
        rng.choice(by_class[c])
        for c in by_class
    }
    selected.update(
        rng.sample(
            [p for p in pool if p not in selected],
            n - len(selected)
        )
    )
    return sorted(selected)

for split, n in [("train", 32), ("val", 16)]:
    imgs = choose_images(split, n)
    (probe_cfg / f"{split}.txt").write_text(
        "\n".join(str(p) for p in imgs) + "\n"
    )

probe_yaml = probe_cfg / "probe.yaml"
probe_yaml.write_text(
    yaml.safe_dump({
        "path": str(DATA),
        "train": str(probe_cfg / "train.txt"),
        "val": str(probe_cfg / "val.txt"),
        "names": dict(enumerate(NAMES))

    }, sort_keys=False)
)

# Run the short interrupted training probe


class PlannedStop(Exception):
    pass


def stop_after_first_save(trainer):
    if int(trainer.epoch) == 0:
        assert Path(trainer.last).is_file()
        raise PlannedStop(
            "Intentional interruption after epoch 1 checkpoint."
        )

model.add_callback(
    "on_model_save",
    stop_after_first_save
)
probe_args = dict(main_args)
probe_args.update(
    data=str(probe_yaml),
    epochs=3,
    name=probe_name,
    batch=8,
    workers=0,
    nbs=8,
    warmup_epochs=0,
    close_mosaic=0,
    save_period=1,
    plots=False,
    exist_ok=False
)
try:
    model.train(**probe_args)
except PlannedStop:
    print("PLANNED INTERRUPTION: PASS")
else:
    raise RuntimeError(
        "Interruption callback did not run."
    )

# Check the saved checkpoint
last = probe_run / "weights" / "last.pt"
assert last.is_file(), "Checkpoint not found."
backup = (
    probe_run / "weights" / "probe_epoch1_backup.pt"
)
atomic_copy(last, backup)
del model
gc.collect()
torch.cuda.empty_cache()

# Resume the checkpoint
resumed = YOLO(str(last))
assert int(resumed.ckpt.get("epoch", -1)) == 0
optimizer_state = resumed.ckpt.get("optimizer")
assert optimizer_state and optimizer_state.get("state"), \
    "Optimizer state missing."

print("Checkpoint epoch: 1")
print("Optimizer state saved: PASS")
trace = {
    "start_epoch": None,
    "optimizer_restored": False,
    "epochs": []
}


def check_resume(trainer):
    trace["start_epoch"] = int(trainer.start_epoch)
    trace["optimizer_restored"] = bool(
        trainer.optimizer.state
    )
    assert trace["start_epoch"] == 1, \
        "Resume did not start at epoch 2."

    assert trace["optimizer_restored"], \
        "Optimizer was not restored."


def record_epoch(trainer):
    trace["epochs"].append(
        int(trainer.epoch) + 1
    )

resumed.add_callback(
    "on_train_start",
    check_resume
)
resumed.add_callback(
    "on_train_epoch_start",
    record_epoch
)
resumed.train(resume=True)

# Check restored state
assert trace["epochs"] == [2, 3], \
    f"Unexpected epoch trace: {trace}"

assert Path(resumed.trainer.save_dir).resolve() == \
    probe_run.resolve(), "Resume created a different run."

assert (
    probe_run / "weights" / "best.pt"
).is_file()

# Save training settings
cfg = ROOT / "configs" / "yolo_main_training.json"
atomic_json(cfg, {
    "model_path": str(WEIGHTS),
    "ultralytics": ultralytics.__version__,
    "train_kwargs": main_args
})

# Save report
report = {
    "stage_05B": "PASS",
    "gpu": torch.cuda.get_device_name(0),
    "ultralytics": ultralytics.__version__,
    "torch": torch.__version__,
    "checkpoint_epoch": 1,
    "resumed_from_epoch": trace["start_epoch"] + 1,
    "optimizer_restored": trace["optimizer_restored"],
    "resumed_epochs": trace["epochs"],
    "probe_run": str(probe_run),
    "probe_backup": str(backup),
    "main_config": str(cfg),
    "probe_train_images": 32,
    "probe_val_images": 16,
    "test_used": False,
    "main_training": "NOT_STARTED"
}
atomic_json(
    OUT / "stage05b_status.json",
    report
)
print(json.dumps(report, indent=2))
print("STAGE 05B CHECKS: PASS")

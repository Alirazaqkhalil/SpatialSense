"""Stage 01: recovery-ready YOLO helpers. Training is not executed on import."""
from pathlib import Path
import re

def _load_yolo(weights):
    from ultralytics import YOLO
    return YOLO(str(weights))

def run_directory(root, run_name):
    if not isinstance(run_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("Use a unique simple experiment name, e.g. experiment_01")
    return Path(root).resolve() / "runs" / "module_a" / run_name

def _data_path(data_yaml):
    data = Path(data_yaml).resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML missing: {data}. Restore dataset first.")
    return data

def start_training(root, run_name, data_yaml, weights="yolo11n.pt", epochs=100,
                   imgsz=640, save_period=5, device=None):
    """Create a NEW run only. Persistent root must be a mounted Drive path in Colab."""
    run = run_directory(root, run_name)
    if run.exists():
        raise FileExistsError(f"{run} already exists. Resume explicitly or use a new name.")
    data = _data_path(data_yaml)
    if not isinstance(save_period, int) or save_period < 1:
        raise ValueError("save_period must be a positive integer")
    args = dict(data=str(data), epochs=epochs, imgsz=imgsz,
                project=str(run.parent), name=run.name,
                exist_ok=False, save=True, save_period=save_period)
    if device is not None:
        args["device"] = device
    return _load_yolo(weights).train(**args)

def list_checkpoints(root, run_name):
    """List nonempty files, last first, numbered backups newest epoch first.
    File presence does NOT prove checkpoint integrity or resumability.
    """
    folder = run_directory(root, run_name) / "weights"
    numbered = []
    last = folder / "last.pt"
    result = [last] if last.is_file() and last.stat().st_size else []
    if folder.is_dir():
        for p in folder.iterdir():
            m = re.fullmatch(r"epoch(\d+)\.pt", p.name)
            if m and p.is_file() and p.stat().st_size:
                numbered.append((int(m.group(1)), p))
    return result + [p for _, p in sorted(numbered, reverse=True)]

def resume_training(root, run_name, data_yaml, checkpoint="last.pt", device=None):
    """Explicit resume only, never silently retrain. Use trusted saved checkpoints.
    Restore the same dataset and compatible software first. A completed run is
    not an interrupted run. If a numbered backup is chosen, back up run logs first.
    """
    if not isinstance(checkpoint, str) or not (
        checkpoint == "last.pt" or re.fullmatch(r"epoch\d+\.pt", checkpoint)
    ):
        raise ValueError("Choose last.pt or an explicit numbered epoch checkpoint")
    path = run_directory(root, run_name) / "weights" / checkpoint
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Checkpoint missing or empty: {path}")
    data = _data_path(data_yaml)
    args = dict(resume=True, data=str(data))
    if device is not None:
        args["device"] = device
    return _load_yolo(path).train(**args)

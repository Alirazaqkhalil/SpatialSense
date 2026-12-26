"""New source-bootstrap for the repository. Does not replace prior experiment outputs."""
from pathlib import Path
import hashlib, importlib, importlib.metadata, json, os, shutil, subprocess, sys
from datetime import datetime, timezone

def setup(repo=None, root=Path("/content/drive/MyDrive/SpatialSense")):
    from google.colab import drive
    drive.mount("/content/drive")
    repo=Path(repo) if repo else Path(__file__).resolve().parent.parent
    root=Path(root)
    manifest_path=repo/"docs/export_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Run the bootstrap from the complete extracted repository, not a detached script.")
    manifest=json.loads(manifest_path.read_text())
    for item in manifest["files"]:
        rel=Path(item["path"])
        if rel.parts[0] not in {"scripts","spatialsense","tests"} or rel.suffix!=".py":
            continue
        source=repo/rel
        data=source.read_bytes()
        if hashlib.sha256(data).hexdigest()!=item["sha256"]:
            raise RuntimeError(f"Repository source checksum differs: {rel}")
        dest=root/rel
        if dest.exists():
            if dest.read_bytes()!=data:
                raise RuntimeError(f"Existing Drive file differs: {rel}. Use separate backup/root; do not overwrite.")
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_name(dest.name+".part")
            tmp.write_bytes(data);tmp.replace(dest)
    for folder in ("data_archives","configs","outputs","weights","runs","notebooks"):
        (root/folder).mkdir(parents=True,exist_ok=True)
    imports=["numpy","scipy","pandas","matplotlib","yaml","cv2","torch","torchvision","open3d","ultralytics","plotly","PIL","requests"]
    versions={}
    for name in imports:
        try:
            m=importlib.import_module(name)
            versions[name]=str(getattr(m,"__version__","available"))
        except Exception as e:
            raise RuntimeError(f"Dependency check failed: {name}. Install missing/compatible packages, preserving Colab torch/CUDA.") from e
    if versions["ultralytics"]!="8.4.253":
        raise RuntimeError("Original recorded Ultralytics version was 8.4.253; resolve version before running frozen stages.")
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(root))
    subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],cwd=root,env=env,check=True,timeout=120)
    probe=root/"outputs/.stage01_write_probe"
    probe.write_text("SpatialSense"); assert probe.read_text()=="SpatialSense";probe.unlink()
    status=root/"outputs/stage01_status.json"
    if status.exists():
        if json.loads(status.read_text()).get("stage_01")!="PASS":
            raise RuntimeError("Existing Stage 01 report is not PASS; review without overwriting.")
        print("Existing Stage 01 report preserved. Source/dependency/unit tests passed.")
    else:
        import torch
        report=dict(stage_01="PASS",bootstrap="packaged repository; not original historical setup cell",versions=versions,
            python=sys.version.split()[0],device="cuda" if torch.cuda.is_available() else "cpu",
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            geometry_tests="PASS",recovery_unit_tests="PASS",drive_read_write="PASS",
            real_checkpoint_resume_test="PENDING_STAGE_05B",
            project_root=str(root),verified_at_utc=datetime.now(timezone.utc).isoformat())
        tmp=status.with_suffix(".json.part");tmp.write_text(json.dumps(report,indent=2));tmp.replace(status)
        print("New Stage 01 bootstrap: PASS (real training recovery probe still pending).")
if __name__=="__main__": setup()

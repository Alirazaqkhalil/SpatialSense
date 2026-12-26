# Running SpatialSense in Colab

## Scope and two workflows

The source files from the executed notebook were recovered for stages 02–06D and lightly restyled without executable-token or AST changes; the original and reviewed file digests are recorded in source_provenance.json. The source review does not constitute a fresh full pipeline test. For stages 07A–09D the original Drive files are verified against the SHA-256 values in the notebook launchers. Stage 01 is a new bootstrap for the packaged layout, not a copy of the original setup cell. Existing saved artifacts remain separate and are not included here.

**Resume the existing recorded experiment:** use the existing Google Drive project and run only a missing or desired stage, after verifying its prerequisites. This is the workflow actually exercised.

**Independent new experiment:** the source and recorded configurations are supplied for study and controlled reproduction. Some original TUM VI and replay scripts lock specific archive/measurement/checkpoint digests, and require the same frozen artifacts. Fresh computation can produce different bytes or a different tracking outcome. If a guard fails, preserve the old run; do not bypass the guard or fabricate a report. Creating a separately configured fresh-run version is further engineering work, not an automatically supported arbitrary-data pipeline.

## Environment and data

1. In Colab, clone or extract the repository to `/content/SpatialSense`. The actual experiment root remains `/content/drive/MyDrive/SpatialSense`; do not overwrite a different project.
2. Install missing dependencies using `requirements-colab.txt` as a guide. Keep the Colab CUDA-compatible PyTorch/torchvision pair. Use GPU for Stage 05B/05C/05D/06B/09B. Historical versions are in `configs/recorded_environment.json`; current runtime availability may differ. The original Ultralytics version was 8.4.253. Some stages install missing packages themselves. The video encoder requires FFmpeg/ffprobe in the runtime.
3. Open `notebooks/SpatialSense_workflow.ipynb` or run `scripts/01_colab_setup.py` in a Colab cell using `runpy.run_path(path, run_name="__main__")`. The bootstrap copies only source files into Drive, refuses conflicting files, checks imports and runs unit tests. A pre-existing Stage 01 PASS is preserved. It does not install packages or run training.
4. Obtain authorized KITTI data through the official site and the TUM VI archive from the official dataset page. The data and pretrained/trained weights are not bundled. The stage scripts request authorized local ZIP paths or download links where appropriate. Never paste private links or access tokens into notebook source or Git history.
5. Only run a stage after its required preceding artifacts pass. Do not select "Run all" on a completed Drive project.

## Stage order and purpose

| Stage | File | Purpose |
|---|---|---|
| 01 | 01_colab_setup.py | Source restore, dependency checks, tests |
| 02 | 02_kitti_sample_acquisition.py | 100-frame pilot |
| 03 | 03_kitti_calibration_projection.py | Projection and calibration checks |
| 04 | 04_kitti_point_cloud.py | Voxel sweep |
| 05A | 05A_yolo_dataset_preparation.py | Drive-disjoint split and label conversion |
| 05B | 05B_yolo_recovery_probe.py | Actual interruption/resume probe, then training config |
| 05C | 05C_yolo_training.py | Main training / validation |
| 05D | 05D_yolo_test_evaluation.py | Frozen best weights held-out evaluation |
| 06A | 06A_multisensor_data.py | Validation/test LiDAR and calibration |
| 06B | 06B_rgb_lidar_association.py | Validation association |
| 06C | 06C_object_localization.py | Validation-only estimator selection and kernel freeze |
| 06D | 06D_fusion_evaluation.py | Test localization, stress tests, 3D viewer |
| 07A | 07A_tum_vi_acquisition.py | TUM VI room4_512_16 acquisition |
| 07B | 07B_tum_vi_synchronization.py | Stereo rectification and IMU windows |
| 07C | 07C_tum_vi_stereo_vo.py | Stereo VO |
| 07C recovery | 07C_tum_vi_relocalization.py | Conservative bridge attempt; no bridge accepted in original experiment |
| 08A | 08A_tum_vi_inertial_initialization.py | Visual-aided initialization; IMU drift diagnostics |
| 08B | 08B_tum_vi_eskf.py | Relative visual pose and inertial ESKF; reference-only assessment |
| 09A | 09A_kitti_sequence_preparation.py | Independent synced Raw recording |
| 09B | 09B_kitti_dynamic_inference.py | Sequence predictions and per-frame checkpoints |
| 09C | 09C_tum_vi_trajectory_replay.py | Frozen trajectory replay |
| 09D | 09D_spatialsense_interactive_dashboard.py | Standalone, private interactive replay |

All script names above are under `scripts/`. The reviewed early cells 02–06D remain top-level Colab code and are intentionally not imported as ordinary modules. The Stage 07C original result is REVIEW_REQUIRED because of tracking loss; Stage 07C recovery was also REVIEW_REQUIRED, with zero passing bridge pairs. The later ESKF experiment retains this genuine failure and its reference masks. Do not change these statuses to PASS.

## Persistence and recovery

Keep training `last.pt`, `best.pt`, interval snapshots, configurations, manifests and per-frame checkpoints on Drive. Resume unfinished training from `last.pt` and use `best.pt` for evaluation. Stage 05B exercised real optimizer restoration in a short probe; Stage 05C ran 50 epochs. The repository excludes all weight files, so an external authorized copy or a separately configured training run is required for inference.

Colab runtime folders such as `/content/datasets` disappear when the session ends. Restore from the verified Drive cache using the intact preparation stages (e.g., 05A before 05B if runtime images are missing). Do not restart qualified training or download original ZIPs unnecessarily.

For Stage 09A, the recorded Raw drive archive is about 4.12 GiB and selected cached frames about 0.62 GiB. An earlier Drive-quota failure was resolved by downloading the full archive into `/content/kitti_zips`, and freeing Drive space only for selected frames. One can invoke the original script's verified `downloaded_file(ROOT, Path("/content/kitti_zips"), drive_name + "_sync.zip")` helper in a separate cell using `runpy.run_path` without executing `main`; then run Stage 09A, select the same drive and provide date calibration. The original verified run was `2011_09_30_drive_0027`, synced+rectified, frames 0–249. Refer to the source for quota checks. Do not modify the original script hash.

## Open the dashboard

Stage 09D consumes existing verified 09A/09B/09C outputs and saves:

`/content/drive/MyDrive/SpatialSense/outputs/deployment/interactive_dashboard_v1/SpatialSense_Interactive.html`

Download the generated file from Drive and open it locally. It contains synchronized image excerpts, sampled point clouds and saved trajectories. It is not a video-upload or online inference server. Training, YOLO, ESKF and the reference alignment are not rerun by the HTML.

## Public repository boundaries

The package deliberately omits source datasets, annotated frames, individual point clouds and trajectories, notebooks with outputs, model weights and generated replays. The aggregate report/plot documents the experiment without redistributing the underlying material. A public dashboard using separately authorized data or clearly labeled synthetic data would be a separate deliverable. Review dataset and model/library terms before sharing other files. Code licensing is left to the repository owner.

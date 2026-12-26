# SpatialSense — 3D Robotic Perception & Multi-Sensor Fusion

A hands-on robotics perception research prototype that combines geometric camera–LiDAR fusion, 2D object detection, stereo visual odometry, inertial state estimation, and an interactive offline visualization.

The two experiments are **independent recordings**: KITTI for scene perception and TUM VI for motion estimation. They are not synchronized or fused with each other. TUM VI replaces the originally planned EuRoC MAV dataset; EuRoC is not used in the reported results.

![Aggregate detection, fusion and trajectory results](docs/aggregate_results.png)

## Architecture

```mermaid
flowchart LR
    subgraph A["Module A — KITTI"]
        R[RGB frames] --> Y[YOLO11n 2D detection]
        L[Raw LiDAR] --> P[Calibration and projection]
        Y --> F[Point association]
        P --> F
        F --> M[Median XYZ estimation]
        M --> S[3D position and range]
    end
    subgraph B["Module B — TUM VI"]
        C[Stereo images] --> V[Features, triangulation and PnP]
        I[IMU measurements] --> E[15-state ESKF prediction]
        V --> E
        E --> T[Estimated trajectory]
        T --> Q[Reference-only evaluation]
    end
    S --> D[Offline interactive dashboard]
    T --> D
    Q --> D
```

**Module A — 3D scene perception.** Parse calibration matrices, transform raw Velodyne points into rectified camera coordinates, project them into image pixels, and associate them with YOLO detections. Compare three position estimators on validation data before freezing the selected `median_all` policy. Use raw clouds for final localization; display thinning does not alter predictions.

**Module B — visual–inertial state estimation.** Synchronize stereo camera frames and IMU intervals, rectify fisheye images, triangulate stereo features, estimate relative camera motion with robust PnP, and use relative visual poses in a 15-state error-state Kalman filter (ESKF) with pose clones. The reference trajectory is used only for evaluation; no fictitious visual bridge is inserted at tracking loss.

## Data and evaluation protocol

| Experiment | Data |
|---|---|
| Pilot geometry and downsampling | 100 KITTI Object Detection training frames, random seed 42 |
| YOLO detection | 1,000 training / 250 validation / 250 held-out test images from the annotated KITTI training set; 3 classes |
| RGB–LiDAR localization | The same 250 validation and 250 test frames, with calibration and LiDAR |
| Dynamic scene replay | 250 consecutive synchronized KITTI Raw frames from drive `2011_09_30_drive_0027` |
| Visual–inertial estimation | TUM VI `room4_512_16`, 2,227 camera timestamps and 2,226 IMU windows |

The object splits are disjoint by mapped drive and by frame ID (67/23/17 drives); the 100 pilot frames were excluded. The Raw demonstration drive also had no exact mapped-drive overlap with those experiments. This does not guarantee geographic independence.

The held-out test split is a local three-class experiment, not an official KITTI leaderboard score. DontCare and other classes were omitted from YOLO labels. Ground truth 3D locations are used for evaluation, not inference. Localization averages are conditional on successful same-class 2D matches and valid depth; coverage includes missed ground-truth instances.

## Recorded results

### 1. YOLO11n object detection

Fine-tuned for 50 epochs on a Colab Tesla T4, with checkpoint recovery tested in a separate short probe.

| Metric | Held-out test |
|---|---:|
| Precision | 67.67% |
| Recall | 48.91% |
| mAP@0.50 | 54.21% |
| mAP@0.50:0.95 | 34.65% |

| Class | Ground-truth instances | AP50 | AP50:95 |
|---|---:|---:|---:|
| Car | 671 | 0.890 | 0.623 |
| Pedestrian | 79 | 0.455 | 0.309 |
| Cyclist | 129 | 0.281 | 0.108 |

The class imbalance and particularly low cyclist recall are substantial limitations. No test-set tuning is claimed.

### 2. Sensor fusion and object localization

Raw LiDAR, frozen median-all estimator, and held-out test detections:

| Metric | Value |
|---|---:|
| Depth MAE | 1.833 m |
| 3D position mean Euclidean error | 1.998 m |
| 3D position RMSE | 3.226 m |
| Ground-truth objects localized | 74.74% |
| Ground-truth objects localized within 1 m | 22.64% |
| Ground-truth objects localized within 2 m | 58.93% |

The position error is computed on 657 successfully matched estimates; the coverage denominators include all 879 target objects. The method estimates a point position/range, not a complete 3D bounding box. The raw baseline outperformed the tested voxel variants on mean 3D position error. A separate 10 cm calibration perturbation illustrates sensitivity.

### 3. Visual–inertial state estimation

| Metric | Visual-only | ESKF |
|---|---:|---:|
| Common-time ATE RMSE (1,012 reference timestamps) | 0.649 m | 0.720 m |
| Common-time 1-second relative translation RMSE | 0.110 m | 0.115 m |
| Common-time 1-second relative rotation RMSE | 2.507° | 1.290° |

The ESKF maintained numerical state output across the 10-frame visual gap, while primary visual-only coverage after initialization was 48.97%. Full ESKF ATE RMSE was 0.847 m on 2,091 available reference timestamps. Common-time position ATE **increased by 11.01%**; the fusion experiment improved the reported relative rotation error but did not improve common-time position accuracy. The disconnected second visual segment was not artificially joined. The reference-dependent alignment is SE(3), unit scale, and evaluation only.

### 4. Recorded sequence replay and interactive dashboard

The independent KITTI Raw clip contains 250 frames, 1,597 frame-level detections, and 1,597 supported position estimates. These are not unique tracked objects or a measure of accuracy; there is no object reference evaluation on this raw clip. Median allocated local pipeline time was 60.46 ms per image (p95 257.77 ms), excluding storage restoration, display, encoding and checkpoint I/O. This does not establish real-time performance.

The TUM VI replay contains 2,147 saved states including the initialization state. Its visual gaps and reference-availability masks are retained.

The browser dashboard generated by Stage 09D provides RGB detections, a rotatable point cloud, bird's-eye view, object details, independent trajectory playback and error curves. **It is a local playback artifact, not live perception, a video-upload service, or an autonomous control system.** The actual HTML contains data excerpts and is intentionally not in the repository.

## Repository guide

```text
SpatialSense/
  scripts/        Setup + original stages 02–09 (Colab)
  spatialsense/   Geometry, training recovery and localization kernel
  notebooks/      Clean, output-free stage launcher notebook
  configs/        Recorded environment and experimental settings
  tests/          Geometry and checkpoint recovery unit tests
  results/        Aggregate metrics and recorded stage status
  docs/           Reproduction instructions, results plot and provenance
```

Start with [the reproduction guide](docs/REPRODUCE.md). The [workflow notebook](notebooks/SpatialSense_workflow.ipynb) is an output-free orchestrator. The Stage 01 bootstrap is newly supplied. Cells 02–06D were recovered and lightly restyled (whitespace and comments only); executable tokens and syntax trees were checked against the original notebook. Later scripts remain byte-identical and are verified against the launch checksums. Existing run-specific hashes and guards are preserved. The original and reviewed file digests are in [source provenance](docs/source_provenance.json); [style review](docs/style_review.json) records the checks. An independent fresh end-to-end run is not claimed.

For unit tests in an environment with the required Python packages:

```bash
python -m unittest discover -s tests -v
```

The complete aggregated values are available in [results/metrics.json](results/metrics.json). See [experiment notes](docs/EXPERIMENTS.md) for error interpretation and [project state](docs/PROJECT_STATE.md) for remaining work.

## Known limitations

- Small, imbalanced local object-detection subset; no official benchmark claim or generalization guarantee.
- Projection consistency is a numerical implementation comparison, not measured physical reprojection accuracy.
- Candidate LiDAR points inside a bounding box can include ground, foreground and background; visible surfaces need not coincide with the annotated 3D object center.
- The visual-inertial experiment uses one TUM VI sequence. It has a genuine tracking break, no loop closure, and heuristic visual measurement noise. Numerical coverage is not accuracy.
- The saved original run depends on specific files, hashes, camera models, and a recorded Colab environment. An arbitrary video or fresh dataset sequence is not a drop-in replacement.
- No safety validation, real-time certification, navigation policy, or autonomous vehicle controller is included.
- The repository contains code and aggregated metrics only. Acquire datasets and model files separately under their respective terms. No new redistribution license is assigned by the exporter.

## Data sources and acknowledgments

- [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) — Geiger and colleagues; Object Detection and Raw recordings.
- [TUM Visual-Inertial Dataset](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) — Schubert and colleagues, IROS 2018; the `room4_512_16` sequence.
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), NumPy, SciPy, OpenCV, Open3D, Matplotlib and PyTorch.

Consult the original dataset, library and model terms before distributing derived artifacts or choosing a repository license.

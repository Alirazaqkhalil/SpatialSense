# Project state — recorded research prototype

- Original goal: 3D scene perception and visual-inertial state estimation.
- Module A: KITTI calibration/projection, voxel sweep, YOLO training/recovery, held-out 2D metrics, validation-only RGB–LiDAR localization selection, held-out position/stress evaluation, independent Raw replay — completed in the recorded experiment.
- Module B: TUM VI room4_512_16 (substituted for EuRoC), synchronization, stereo VO, conservative failed gap-recovery attempt, IMU initialization, ESKF, and reference-only evaluation — completed experimentally, with genuine VO tracking loss and no demonstrated common-time ATE improvement.
- Stage 09D: offline HTML interactive replay generated and checked on the original Drive; user supplied a screenshot of the trajectory view. The HTML is intentionally excluded from this source export.
- Stage 10A: source and report inventory completed.
- Stage 10B: prepare a source-only repository with lightly reviewed notebook source cells and byte-identical, checksummed later scripts, aggregate evaluations, and unit tests. Review the resulting export report before publication.
- Next: owner reviews source package, selects repository visibility/license, publishes code and aggregate results, and decides how to present demo material consistent with dataset/model terms. Public hosting and live inference are not part of the recorded experiment.

Known limitations: local imbalanced KITTI subset; conditional localization errors; no full 3D boxes or object tracking; no true reprojection error reference; one TUM VI sequence; disconnected VO segment; ESKF numerical continuity but common ATE worse; no live robot or control.

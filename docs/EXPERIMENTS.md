# Experiment interpretation

## Geometry and point clouds

The pilot projected an average of 19,039 camera-visible points (15.93% of the full scan). Comparing two equivalent implementations gave a maximum numerical residual near 1.14e-12 pixels. This is consistency, not independent calibration accuracy. An artificial +10 cm perturbation produced a mean shift of about 6.36 pixels on common points.

The raw scans contained about 119,566 points on average. A 0.10 m voxel reduced the count by 51.70%; a 0.20 m voxel reduced it by 73.34%. More aggressive thinning preserved fewer camera-visible points. These nearest-neighbor statistics are not ground-truth depth errors.

## Detection and localization

The object split is based on mapped recording drives, not only random frame identifiers. Three class AP values are very unequal. At confidence 0.25 and matching IoU 0.50, the recall for cyclists was about 20.93%; the threshold-fixed operating point differs from the validation metric summarization. This limits the number of ground-truth objects for which a 3D position can be estimated.

For validation, the candidate estimators had all-class mean position errors of about 1.43 m (median-all), 1.53 m (median-center), and 2.10 m (depth-cluster), conditional on matches; median-all was frozen. Final test variants below were diagnostic stress tests, not a test-set method-selection procedure.

| Variant | Depth MAE (m) | Position mean error (m) | GT within 2 m |
|---|---:|---:|---:|
| Raw | 1.833 | 1.998 | 58.93% |
| Voxel 0.10 m | 2.094 | 2.304 | 55.06% |
| Voxel 0.20 m | 2.619 | 2.903 | 52.22% |
| X calibration +0.10 m | 1.858 | 2.044 | 58.36% |

A detection-level depth support rate does not imply ground-truth accuracy. In the independent raw clip all detections had depth estimates; ground-truth labels were not used or scored in that experiment.

## Motion experiment

The stereo baseline is about 0.1011 m. For the rectification sample, p90 absolute vertical match residual was 1 pixel and 97.08% of mutual descriptor matches were within 2 pixels vertically. This is an epipolar match consistency diagnostic, not a physical reprojection measurement against known 3D points.

Visual odometry had two connected segments separated by ten lost frames. Expanded local matching produced 121 attempted cross-gap pairs with zero cycle-passing pairs. No visual bridge was accepted. The IMU prediction spans the gap without a fabricated external reset. The second VO segment's independent origin is not displayed as a continuous global VO path.

On the 1,012 common reference timestamps after initialization, position ATE worsened by 11.01% for ESKF relative to VO even though 1-second relative rotation RMSE improved. The ESKF's 100% numerical coverage means a state was produced, not that each state was accurate. Full trajectory position ATE was 0.847 m over the 2,091 reference-eligible timestamps. No claim is made of general performance on other sequences or of safety.

Raw scene and motion replays are separate experiments. The dashboard combines presentation, not sensor measurements across recordings.

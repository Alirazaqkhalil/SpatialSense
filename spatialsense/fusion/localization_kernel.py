import numpy as np

def estimate_position(method, xyz, uv, box, params):

    minimum = params["min_points"]

    points = xyz

    # Method 2 and Method 3:
    # Keep the central region of the bounding box

    if method in ("median_center", "depth_cluster"):

        center = (box[:2] + box[2:4]) / 2

        half = (
            (box[2:4] - box[:2])
            * params["center_fraction"]
            / 2
        )

        keep = np.all(
            (uv >= center-half)
            & (uv < center+half),
            axis=1
        )

        points = xyz[keep]

    # Reject insufficient LiDAR support

    if len(points) < minimum:

        return None, len(points)

    # Method 3: Depth clustering

    if method == "depth_cluster":

        points = points[
            np.argsort(points[:,2], kind="stable")
        ]

        breaks = np.flatnonzero(
            np.diff(points[:,2]) > params["depth_gap_m"]
        ) + 1

        clusters = np.split(points, breaks)

        support = max(
            minimum,
            int(np.ceil(
                params["cluster_min_fraction"] * len(points)
            ))
        )

        # Select nearest sufficiently supported cluster

        points = next(
            (c for c in clusters if len(c) >= support),
            None
        )

        if points is None:

            return None, 0

    elif method not in ("median_all", "median_center"):

        raise ValueError("Unknown estimator")

    # Estimate X, Y, Z using coordinate-wise median

    p = np.median(points, axis=0)

    return p, len(points)


def iou_xyxy(a, b):

    wh = np.maximum(
        0,
        np.minimum(a[2:4], b[2:4])
        - np.maximum(a[:2], b[:2])
    )

    inter = float(np.prod(wh))

    union = float(
        np.prod(a[2:4] - a[:2])
        + np.prod(b[2:4] - b[:2])
        - inter
    )

    return inter / union if union > 0 else 0.0


def greedy_match(boxes, gt, threshold=0.5):

    available = set(range(len(gt)))

    matches = {}

    for i in sorted(
        range(len(boxes)),
        key=lambda i: -boxes[i,4]
    ):

        candidates = [
            (
                iou_xyxy(boxes[i,:4], gt[j]["box"]),
                j
            )
            for j in sorted(available)
            if int(boxes[i,5]) == gt[j]["class_id"]
        ]

        score, j = max(
            candidates,
            default=(0., -1)
        )

        if j >= 0 and score >= threshold:

            available.remove(j)

            matches[i] = (j, score)

    return matches


def gt_center(bottom, height):

    return (
        np.asarray(bottom, dtype=float)
        - np.array([0., height/2, 0.])
    )

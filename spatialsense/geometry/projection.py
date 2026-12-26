"""Ideal pinhole projection, for rectified camera-frame points, not raw distorted images."""
import numpy as np

def project_camera_points(points, K, image_size=None):
    """Return (uv[N,2], depth[N], mask[N]); depth is camera Z in meters.
    image_size: (width, height) in pixels. Invalid projections are NaN.
    """
    points, K = np.asarray(points, dtype=float), np.asarray(K, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or K.shape != (3, 3):
        raise ValueError("Expected points (N,3), K (3,3)")
    if not np.isfinite(K).all() or not np.allclose(K[2], [0, 0, 1]) or K[0,0] <= 0 or K[1,1] <= 0:
        raise ValueError("Expected valid pinhole intrinsics")
    depth = points[:, 2].copy()
    mask = np.isfinite(points).all(axis=1) & (depth > 0)
    uv = np.full((len(points), 2), np.nan)
    h = points[mask] @ K.T
    uv[mask] = h[:, :2] / h[:, 2:3]
    mask &= np.isfinite(uv).all(axis=1)
    if image_size is not None:
        w, h = image_size
        if w <= 0 or h <= 0:
            raise ValueError("Image size must be positive")
        mask &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    uv[~mask] = np.nan
    return uv, depth, mask

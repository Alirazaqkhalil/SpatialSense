"""Rigid transforms: T_dst_src maps source coordinates into destination coordinates."""
import numpy as np

def rigid_transform(R, t):
    """Build a 4x4 rigid transform; t is in meters."""
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    if R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("Expected R (3,3) and t (3,)")
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError("Transform must be finite")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1, atol=1e-6):
        raise ValueError("R must be a proper rotation")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T

def inverse_transform(T):
    T = np.asarray(T, dtype=float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Expected a homogeneous 4x4 transform")
    R, t = T[:3, :3], T[:3, 3]
    return rigid_transform(R.T, -R.T @ t)

def transform_points(points, T):
    """Transform N x 3 row-wise points using column-vector transform convention."""
    points, T = np.asarray(points, dtype=float), np.asarray(T, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or T.shape != (4, 4):
        raise ValueError("Expected points (N,3) and T (4,4)")
    return points @ T[:3, :3].T + T[:3, 3]

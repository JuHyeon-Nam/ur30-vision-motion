"""Small offline equivalents of measurement fusion and board selection."""

import numpy as np

from .vision_core import unit


def fuse(frames, target_id, count=12):
    """Fuse one stationary burst of valid camera observations in metres."""
    if count < 2:
        raise ValueError("Need more than one observation")
    valid = [o for o in frames if o["board_id"] == target_id and o["valid"]][-count:]
    if len(valid) < count:
        raise ValueError("Insufficient observations of the selected board")
    centers = np.asarray([o["center"] for o in valid], float)
    if centers.shape != (count, 3) or not np.isfinite(centers).all() or np.any(centers[:, 2] <= 0):
        raise ValueError("Invalid 3D measurement")
    spread = float(centers.std(axis=0).max() * 1000)
    if spread > 2.0:
        raise ValueError("Unstable target")
    normals = np.array([unit(o["normal"]) for o in valid])
    if np.any(np.sum(normals * centers, axis=1) >= 0):
        raise ValueError("Expected a camera-facing normal")
    normal = unit(normals.mean(axis=0))
    axes = np.array([unit(o["board_x"]) for o in valid])
    axes[axes @ axes[0] < 0] *= -1
    x = axes.mean(axis=0)
    return dict(center=centers.mean(axis=0), normal=normal,
                board_x=unit(x - normal * (x @ normal)), center_std_mm=spread)

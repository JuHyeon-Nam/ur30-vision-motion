"""Geometric Jacobian and damped IK, adapted from cart_move. SI units.

The example uses an illustrative 6R arm with a spherical wrist. Its link
offsets are synthetic. No factory calibration or UR mesh is distributed.
"""

import math

import numpy as np

from .vision_core import exp_rot


def rot_log(R):
    """Principal rotation vector, including the half-turn case."""
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    s = np.linalg.norm(w)
    angle = math.atan2(s, c)
    if c < 0 and s < 1e-7:
        # On a half turn the antisymmetric part vanishes. The axis is
        # the eigenvector of the symmetric part with eigenvalue one.
        axis = np.linalg.eigh((R + R.T) / 2)[1][:, -1]
        return axis * math.copysign(angle, float(axis @ w))
    return w if s < 1e-10 else w * (angle / s)


class Chain:
    """Synthetic arm. Each offset is expressed in the preceding joint frame."""

    axes = np.eye(3)[[2, 1, 1, 2, 1, 2]]
    offsets = np.array([
        [0, 0, 0.18], [0, 0.10, 0.12], [0.53, 0, 0],
        [0.42, 0, 0], [0, 0, 0], [0, 0, 0.09],
    ])
    limits = np.radians([[-175, 175], [-160, 150], [-160, 160],
                         [-270, 270], [-165, 165], [-270, 270]])

    def fk(self, q, jacobian=False, links=False):
        """Base-to-tool transform, optionally with the 6×6 Jacobian or link points."""
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite joint angles")
        T = np.eye(4)
        origins, axes = [], []
        for offset, axis, angle in zip(self.offsets, self.axes, q):
            T[:3, 3] += T[:3, :3] @ offset
            origins.append(T[:3, 3].copy())
            axes.append(T[:3, :3] @ axis)
            T[:3, :3] = T[:3, :3] @ exp_rot(axis * angle)
        if links:
            return T, np.vstack([np.zeros(3), origins])
        if jacobian:
            linear = np.cross(axes, T[:3, 3] - np.array(origins))
            return T, np.vstack([linear.T, np.array(axes).T])
        return T

    def ik(self, q0, p_target, R_target, iters=100):
        """Damped least squares. The caller separately checks joint constraints."""
        q = np.array(q0, dtype=float)
        for _ in range(iters):
            T, J = self.fk(q, jacobian=True)
            e = np.concatenate([p_target - T[:3, 3], rot_log(R_target @ T[:3, :3].T)])
            if np.linalg.norm(e[:3]) < 1e-7 and np.linalg.norm(e[3:]) < 1e-7:
                return q, True
            q += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        return q, False

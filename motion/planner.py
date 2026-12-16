"""Select an approach posture and check the remaining straight segment offline."""

import math

import numpy as np

from .kinematics import rot_log
from .vision_core import unit


def quintic(tau):
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def ik_candidates(chain, q0, p1, R1, limits):
    """Rank solutions by the largest individual joint change from q0.

    Try both wrist branches and perturb J5 to leave singular starting poses.
    """
    q0 = np.asarray(q0, float)
    limits = np.asarray(limits, float)
    if q0.shape != (6,) or not np.isfinite(q0).all():
        raise ValueError("Expected six finite joint angles")
    if limits.shape != (6, 2) or not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Expected six finite joint ranges")
    flip = q0 + np.array([0.0, 0.0, 0.0, math.pi, -2.0 * q0[4], math.pi])
    for j in (3, 5):   # 한계 안으로
        lo, hi = limits[j]
        if not lo + 0.01 <= flip[j] <= hi - 0.01:
            flip[j] = (flip[j] - lo - 0.01) % math.tau + lo + 0.01
    seeds = []
    for base in (q0, flip):
        for d in (0.0, 0.35, -0.35):
            sd = base.copy()
            sd[4] += d
            seeds.append(sd)
    sols = []
    for q in seeds:
        for _ in range(400):
            T, J = chain.fk(q, jacobian=True)
            e = np.concatenate([p1 - T[:3, 3], rot_log(R1 @ T[:3, :3].T)])
            if np.linalg.norm(e[:3]) < 1e-5 and np.linalg.norm(e[3:]) < 1e-5:
                break
            e = e * min(1.0, 0.05 / max(np.linalg.norm(e[:3]), 1e-12), 0.1 / max(np.linalg.norm(e[3:]), 1e-12))
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q, ok = chain.ik(q, p1, R1, iters=60)
        if not ok or not all(lo + 0.01 <= qi <= hi - 0.01 for qi, (lo, hi) in zip(q, limits)):
            continue
        if any(np.max(np.abs(q - x)) < 1e-3 for x, _ in sols):
            continue
        sols.append((q, float(np.degrees(np.max(np.abs(q - q0))))))
    return sorted(sols, key=lambda x: x[1])


def line_reach(chain, start, direction, length, step=0.005):
    """Probe a straight approach at fixed orientation. Report the first rejection."""
    if not np.isfinite([length, step]).all() or length <= 0 or step <= 0:
        raise ValueError("Expected a positive length and step")
    direction = unit(direction)
    q = np.array(start, float)
    pose = chain.fk(q)
    reached = 0.0
    for i in range(1, math.ceil(length / step) + 1):
        d = min(i * step, length)
        p = pose[:3, 3] + direction * d
        candidate, ok = chain.ik(q, p, pose[:3, :3], iters=60)
        if not ok or np.max(np.abs(candidate - q)) > math.radians(4):
            return reached, "IK discontinuity"
        if not within_limits(chain, candidate):
            return reached, "joint limit"
        J = chain.fk(candidate, jacobian=True)[1]
        if np.linalg.svd(J, compute_uv=False)[-1] < 0.03:
            return reached, "near singularity"
        if abs(math.degrees(candidate[2])) < 8:
            return reached, "elbow extension"
        reached, q = d, candidate
    return reached, None


def within_limits(chain, q):
    lo, hi = chain.limits.T
    return bool(np.all((lo + 0.01 <= q) & (q <= hi - 0.01)))


def sample_path(chain, q0, q1, box, tcp, frames=101):
    """Simplified point checks for visualisation only. No mesh collision test."""
    if frames < 2:
        raise ValueError("Expected at least two frames")
    s = quintic(np.linspace(0, 1, frames))[:, None]
    path = q0 + (q1 - q0) * s
    for q in path:
        if not within_limits(chain, q):
            raise ValueError("joint limit")
        T, points = chain.fk(q, links=True)
        tip = T[:3, 3] + T[:3, :3] @ tcp
        if min(points[1:, 2].min(), tip[2]) < 0.03:
            raise ValueError("base plane")
        if (tip - box["center"]) @ box["normal"] < 0.05:
            raise ValueError("target plane")
    return path


def plan(chain, q0, goal, tcp, probe_length):
    """Return the first viable candidate and diagnostics for the candidates tried."""
    options = ik_candidates(chain, q0, goal["p"], goal["R"], chain.limits)
    report = []
    for q1, delta in options:
        box = goal["box"]
        distance, reason = line_reach(chain, q1, -box["normal"], probe_length)
        if not reason:
            try:
                path = sample_path(chain, q0, q1, box, tcp)
            except ValueError as exc:
                reason = str(exc)
        report.append(dict(max_joint_deg=delta, reach_mm=distance * 1000, rejection=reason))
        if not reason:
            return path, report
    raise ValueError(f"No feasible approach. Candidates tried: {report}")

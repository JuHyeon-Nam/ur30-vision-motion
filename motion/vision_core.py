"""카메라-툴 보정과 박스 정렬 목표 계산 (numpy만 사용, 로봇/카메라 접근 없음).

좌표 표기: R_ab, t_ab 는 b 좌표를 a 좌표로 바꾸는 회전/이동 (x_a = R_ab x_b + t_ab).
  b = base_link, t = tool0, c = 카메라 컬러 광학 좌표 (x 오른쪽, y 아래, z 앞)
"""
import math

import numpy as np


def exp_rot(w):
    w = np.asarray(w, float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def rot_angle_deg(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def angle_deg(u, v):
    c = float(unit(u) @ unit(v))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def orthonormal(R):
    U, _, Vt = np.linalg.svd(np.asarray(R, float))
    R = U @ Vt
    return R if np.linalg.det(R) > 0 else U @ np.diag([1, 1, -1]) @ Vt


# ---------------- 보정 ----------------
def solve_rotation(base_moves, cam_shifts):
    """툴이 회전 없이 base 기준 Δ만큼 평행 이동하면 고정점의 카메라 좌표는 -R_cb·Δ 만큼 변한다.
    반환: R_cb (base→camera 회전), 각 이동의 잔차(mm)."""
    A = np.asarray(base_moves, float)
    B = -np.asarray(cam_shifts, float)
    if A.ndim != 2 or A.shape[1] != 3 or A.shape != B.shape or not (
        np.isfinite(A).all() and np.isfinite(B).all()
    ):
        raise ValueError("Expected matching finite N × 3 displacement arrays")
    if len(A) < 2 or np.linalg.matrix_rank(A.T @ B) < 2:
        raise ValueError("Independent displacement directions required")
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R_cb = Vt.T @ D @ U.T
    resid = [float(np.linalg.norm(R_cb @ a - b) * 1000) for a, b in zip(A, B)]
    return R_cb, resid


def solve_translation(R_tc, samples):
    """고정된 보드 원점 b 에 대해 각 측정 i 는  R_bt_i (R_tc p_i + t_tc) + t_t_i = b.
    미지수 b(3), t_tc(3)를 선형 최소제곱으로 푼다. samples: [(R_bt, t_t, p_cam)].
    반환: t_tc, b, 각 측정 잔차(mm)."""
    rows, rhs = [], []
    for R_bt, t_t, p in samples:
        R_bt, t_t, p = np.asarray(R_bt, float), np.asarray(t_t, float), np.asarray(p, float)
        rows.append(np.hstack([R_bt, -np.eye(3)]))           # R_bt t_tc - b = -(R_bt R_tc p + t_t)
        rhs.append(-(R_bt @ R_tc @ p + t_t))
    A, y = np.vstack(rows), np.concatenate(rhs)
    x, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < 6:
        raise ValueError("Need independent tool rotations to resolve translation")
    t_tc, b = x[:3], x[3:]
    resid = [float(np.linalg.norm(R_bt @ (R_tc @ p + t_tc) + t_t - b) * 1000)
             for R_bt, t_t, p in ((np.asarray(a, float), np.asarray(c, float), np.asarray(d, float))
                                  for a, c, d in samples)]
    cond = float(np.linalg.cond(A))
    return t_tc, b, resid, cond


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def refine_handeye(R_tc, samples, iters=8):
    """R_tc 와 t_tc, 보드점 b 를 함께 다듬는다 (가우스-뉴턴).
    잔차_i = R_bt_i (R_tc p_i + t_tc) + t_t_i - b. 반환: R_tc, t_tc, b, 잔차(mm), 조건수."""
    R = np.asarray(R_tc, float)
    S = [(np.asarray(a, float), np.asarray(c, float), np.asarray(d, float)) for a, c, d in samples]
    if len(S) < 3 or iters < 1:
        raise ValueError("Need diverse poses and at least one refinement step")
    for _ in range(iters):
        rows, rhs = [], []
        for R_bt, t_t, p in S:
            rp = R @ p
            rows.append(np.hstack([-R_bt @ skew(rp), R_bt, -np.eye(3)]))
            rhs.append(-(R_bt @ rp + t_t))
        A, y = np.vstack(rows), np.concatenate(rhs)
        # 현재 t_tc, b 는 매 반복 다시 푼다 (dθ 만 누적)
        x, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
        if rank < 9:
            raise ValueError("Camera offset is not observable from these poses")
        R = orthonormal(exp_rot(x[:3]) @ R)
        if np.linalg.norm(x[:3]) < 1e-10:
            break
    t_tc, b, resid, _ = solve_translation(R, S)
    return R, t_tc, b, resid, float(np.linalg.cond(A))


# ---------------- 정렬 목표 ----------------
def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if v.shape != (3,) or not np.isfinite(n) or n < 1e-9:
        raise ValueError("Expected a finite, non-zero 3D direction")
    return v / n


def box_in_base(R_bt, t_t, R_tc, t_tc, meas):
    """측정값(카메라 좌표)을 base 좌표로. 반환 dict: center, normal(박스→카메라 쪽), board_x."""
    R_bc = R_bt @ R_tc
    t_c = t_t + R_bt @ t_tc
    n = R_bc @ np.asarray(meas["normal"], float)
    bx = R_bc @ np.asarray(meas["board_x"], float)
    pos = np.asarray(meas["center"], float)
    if pos.shape != (3,) or not np.isfinite(pos).all() or pos[2] <= 0:
        raise ValueError("A visible target must have finite coordinates and positive depth")
    n = unit(n)
    return {"center": t_c + R_bc @ pos, "normal": n,
            "board_x": unit(bx - (n @ bx) * n), "cam_pos": t_c, "R_bc": R_bc}


def aligned_rotation(R_bt, R_tc, normal, board_x):
    """툴 Z를 -normal(박스 면에 수직으로 들어가는 방향)에 맞추고,
    카메라 x축이 보드 x축과 나란하도록(±) 툴 축을 기준으로 굴린 회전. 최소 회전 쪽을 고른다."""
    z_d = -unit(normal)
    z0 = R_bt[:, 2]
    v = np.cross(z0, z_d)
    s, c = float(np.linalg.norm(v)), float(z0 @ z_d)
    if s < 1e-9:
        R_a = exp_rot(math.pi * R_bt[:, 0]) @ R_bt if c < 0 else R_bt
    else:
        R_a = exp_rot(v / s * math.atan2(s, c)) @ R_bt
    cx = R_a @ R_tc[:, 0]
    cx = cx - z_d * (cx @ z_d)
    bx = np.asarray(board_x, float) - z_d * (np.asarray(board_x, float) @ z_d)
    cx, bx = unit(cx), unit(bx)
    phi = math.atan2(float(np.cross(cx, bx) @ z_d), float(cx @ bx))
    if phi > math.pi / 2:          # 보드 x의 부호는 자유: 회전이 작은 쪽
        phi -= math.pi
    elif phi < -math.pi / 2:
        phi += math.pi
    R_d = exp_rot(z_d * phi) @ R_a
    return orthonormal(R_d), math.degrees(math.atan2(s, c)), math.degrees(phi)


def approach_pose(R_bt, t_t, R_tc, t_tc, meas, tcp, standoff):
    """청진기 끝(TCP)이 박스 중심의 법선 위, standoff 거리에서 박스 면을 수직으로 보는 tool0 목표."""
    if not math.isfinite(standoff) or standoff <= 0:
        raise ValueError("A positive standoff is required for this offline preview")
    box = box_in_base(R_bt, t_t, R_tc, t_tc, meas)
    R_d, tilt, roll = aligned_rotation(R_bt, R_tc, box["normal"], box["board_x"])
    tcp_target = box["center"] + standoff * box["normal"]
    p_d = tcp_target - R_d @ np.asarray(tcp, float)
    return {"R": R_d, "p": p_d, "tilt_deg": tilt, "roll_deg": roll, "box": box, "tcp_target": tcp_target}


def evaluate(R_bt, t_t, R_tc, t_tc, meas, tcp):
    """현재 자세에서 청진기 축과 박스의 관계: 수직 오차, 비스듬함, 거리, 축에서 벗어난 거리."""
    return evaluate_box(R_bt, t_t, R_tc, box_in_base(R_bt, t_t, R_tc, t_tc, meas), tcp)


def evaluate_box(R_bt, t_t, R_tc, box, tcp):
    """base 좌표의 박스(center, normal, board_x)와 현재 툴 자세로 평가 (카메라 측정 없이도 가능)."""
    center, normal, board_x = (np.asarray(box[k], float) for k in ("center", "normal", "board_x"))
    z = R_bt[:, 2]
    tcp_pos = t_t + R_bt @ np.asarray(tcp, float)
    rel = tcp_pos - center
    along = float(rel @ normal)
    lateral = float(np.linalg.norm(rel - along * normal))
    denom = float(z @ -normal)   # 청진기 축이 박스 면과 만나는 점과 박스 중심의 거리
    hit = None if abs(denom) < 1e-6 else float(np.linalg.norm(tcp_pos + z * (along / denom) - center))
    _, _, roll = aligned_rotation(R_bt, R_tc, -z, board_x)
    return {"tilt_deg": angle_deg(z, -normal), "roll_deg": roll, "tcp_to_surface_mm": along * 1000,
            "tcp_lateral_mm": lateral * 1000, "axis_hit_offset_mm": None if hit is None else hit * 1000,
            "box_center_m": center.tolist(), "normal_b": normal.tolist(), "board_x_b": board_x.tolist()}


def image_roll_deg(board_x_cam):
    """카메라 영상에서 보드 가로축이 화면 가로축과 이루는 각 (−90~90°)."""
    a = math.degrees(math.atan2(board_x_cam[1], board_x_cam[0]))
    while a > 90:
        a -= 180
    while a < -90:
        a += 180
    return a

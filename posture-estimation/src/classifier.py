import math
from typing import Dict, Optional, Tuple
import numpy as np

CLASSES = [
    "Standing",
    "Sitting",
    "Lying down",
    "Bending",
    "Squatting / Crouching",
    "Unknown",
]

NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16


def _valid(kpts: np.ndarray, idx: int, thresh: float = 0.3) -> bool:
    return float(kpts[idx, 2]) >= thresh


def _midpoint(
    kpts: np.ndarray, idx_a: int, idx_b: int, thresh: float = 0.3
) -> Optional[Tuple[np.ndarray, float]]:
    va, vb = _valid(kpts, idx_a, thresh), _valid(kpts, idx_b, thresh)
    if va and vb:
        pt = 0.5 * (kpts[idx_a, :2] + kpts[idx_b, :2])
        conf = 0.5 * (float(kpts[idx_a, 2]) + float(kpts[idx_b, 2]))
        return pt, conf
    if va:
        return kpts[idx_a, :2].copy(), float(kpts[idx_a, 2])
    if vb:
        return kpts[idx_b, :2].copy(), float(kpts[idx_b, 2])
    return None


def _angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    na = float(np.linalg.norm(ba))
    nc = float(np.linalg.norm(bc))
    if na < 1e-6 or nc < 1e-6:
        return 180.0
    cos_val = float(np.dot(ba, bc)) / (na * nc)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _torso_angle_from_vertical(shoulder: np.ndarray, hip: np.ndarray) -> float:
    dx = float(shoulder[0] - hip[0])
    dy = float(shoulder[1] - hip[1])
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(abs(dx), -dy))


def _best_knee_angle(kpts: np.ndarray, thresh: float = 0.3) -> Optional[Tuple[float, float]]:
    angles = []
    for h, k, a in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        if _valid(kpts, h, thresh) and _valid(kpts, k, thresh) and _valid(kpts, a, thresh):
            ang = _angle_3pts(kpts[h, :2], kpts[k, :2], kpts[a, :2])
            conf = min(float(kpts[h, 2]), float(kpts[k, 2]), float(kpts[a, 2]))
            angles.append((ang, conf))
    if not angles:
        return None
    if len(angles) == 2:
        return 0.5 * (angles[0][0] + angles[1][0]), 0.5 * (angles[0][1] + angles[1][1])
    return angles[0]


def classify_posture(
    kpts: np.ndarray,
    bbox: np.ndarray,
    det_conf: float = 1.0,
    kpt_thresh: float = 0.3,
) -> Tuple[str, float, Dict[str, float]]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    aspect = box_w / box_h

    visible_count = int(np.sum(kpts[:, 2] >= kpt_thresh))
    if box_h < 80.0 and box_w < 80.0:
        return "Unknown", round(min(0.95, det_conf), 3), {"reason": 1.0}
    if visible_count < 6:
        return "Unknown", round(min(0.9, det_conf), 3), {"reason": 2.0}

    shoulder_res = _midpoint(kpts, L_SHOULDER, R_SHOULDER, kpt_thresh)
    hip_res = _midpoint(kpts, L_HIP, R_HIP, kpt_thresh)
    if shoulder_res is None or hip_res is None:
        return "Unknown", round(0.55 * det_conf, 3), {"reason": 3.0}

    shoulder, s_conf = shoulder_res
    hip, h_conf = hip_res
    knee_res = _midpoint(kpts, L_KNEE, R_KNEE, kpt_thresh)
    ankle_res = _midpoint(kpts, L_ANKLE, R_ANKLE, kpt_thresh)
    knee_ang_res = _best_knee_angle(kpts, kpt_thresh)

    torso_ang = _torso_angle_from_vertical(shoulder, hip)
    base_conf = 0.5 * (s_conf + h_conf) * det_conf

    debug: Dict[str, float] = {
        "torso_ang": round(torso_ang, 1),
        "aspect": round(aspect, 2),
    }
    if knee_ang_res is not None:
        debug["knee_ang"] = round(knee_ang_res[0], 1)

    if torso_ang >= 55.0 and (aspect >= 1.1 or torso_ang >= 65.0):
        margin = min(1.0, 0.55 + (torso_ang - 55.0) / 50.0)
        return "Lying down", round(min(0.99, base_conf * margin), 3), debug

    if knee_res is not None and ankle_res is not None and knee_ang_res is not None:
        knee, k_conf = knee_res
        ankle, a_conf = ankle_res
        knee_ang, _ = knee_ang_res
        full_conf = 0.25 * (s_conf + h_conf + k_conf + a_conf) * det_conf

        hip_knee_dy = (float(knee[1]) - float(hip[1])) / box_h
        knee_ankle_dy = (float(ankle[1]) - float(knee[1])) / box_h
        hip_ankle_dy = (float(ankle[1]) - float(hip[1])) / box_h

        if torso_ang >= 42.0 and knee_ang >= 130.0:
            margin = min(1.0, 0.6 + (torso_ang - 42.0) / 45.0)
            return "Bending", round(min(0.99, full_conf * margin), 3), debug

        if knee_ang < 125.0 or hip_knee_dy < 0.16:
            feet_below_knees = knee_ankle_dy > 0.08 and hip_ankle_dy > 0.15
            if feet_below_knees and torso_ang < 55.0 and aspect < 1.25:
                margin = min(1.0, 0.6 + max(0.0, 125.0 - knee_ang) / 60.0)
                return "Squatting / Crouching", round(min(0.99, full_conf * margin), 3), debug
            margin = min(1.0, 0.6 + max(0.0, 0.25 - abs(hip_ankle_dy)) / 0.35)
            return "Sitting", round(min(0.99, full_conf * margin), 3), debug

        if torso_ang < 38.0 and knee_ang >= 135.0:
            margin = min(1.0, 0.65 + (38.0 - torso_ang) / 45.0)
            return "Standing", round(min(0.99, full_conf * margin), 3), debug

        if torso_ang >= 38.0:
            return "Bending", round(min(0.95, full_conf * 0.72), 3), debug
        return "Standing", round(min(0.95, full_conf * 0.7), 3), debug

    if torso_ang >= 40.0:
        margin = min(1.0, 0.55 + (torso_ang - 40.0) / 50.0)
        return "Bending", round(min(0.92, base_conf * margin * 0.85), 3), debug

    if aspect >= 0.85:
        return "Sitting", round(min(0.88, base_conf * 0.72), 3), debug

    margin = min(1.0, 0.6 + (40.0 - torso_ang) / 50.0)
    return "Standing", round(min(0.92, base_conf * margin * 0.85), 3), debug

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _center(box: np.ndarray) -> Tuple[float, float]:
    return 0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3])


@dataclass
class TrackState:
    track_id: int
    box: np.ndarray
    cls_name: str
    conf: float
    last_t: float
    first_t: float
    vx_px: float = 0.0
    vy_px: float = 0.0
    hits: int = 1
    world_history: Deque[Tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=25)
    )
    speed_history: List[float] = field(default_factory=list)
    current_speed_kmh: Optional[float] = None
    cls_votes: Dict[str, int] = field(default_factory=dict)

    def predicted_box(self, t_sec: float) -> np.ndarray:
        dt = max(0.0, min(t_sec - self.last_t, 1.0))
        dx = self.vx_px * dt
        dy = self.vy_px * dt
        return np.array(
            [self.box[0] + dx, self.box[1] + dy, self.box[2] + dx, self.box[3] + dy],
            dtype=np.float32,
        )

    def dominant_class(self) -> str:
        if not self.cls_votes:
            return self.cls_name
        return max(self.cls_votes.items(), key=lambda kv: kv[1])[0]


class TimeAwareTracker:
    def __init__(
        self,
        max_lost_sec: float = 1.0,
        iou_thresh: float = 0.15,
        max_center_dist_ratio: float = 2.2,
    ) -> None:
        self.max_lost_sec = max_lost_sec
        self.iou_thresh = iou_thresh
        self.max_center_dist_ratio = max_center_dist_ratio
        self.next_id = 1
        self.active: Dict[int, TrackState] = {}
        self.finished: Dict[int, TrackState] = {}

    def update(
        self,
        boxes: np.ndarray,
        classes: List[str],
        confs: List[float],
        t_sec: float,
    ) -> List[TrackState]:
        expired = [
            tid for tid, tr in self.active.items() if (t_sec - tr.last_t) > self.max_lost_sec
        ]
        for tid in expired:
            self.finished[tid] = self.active.pop(tid)

        if len(boxes) == 0:
            return []

        track_ids = list(self.active.keys())
        matched_tracks: List[Optional[TrackState]] = [None] * len(boxes)

        if track_ids:
            cost = np.full((len(track_ids), len(boxes)), 1e6, dtype=np.float64)
            for r, tid in enumerate(track_ids):
                tr = self.active[tid]
                pbox = tr.predicted_box(t_sec)
                pcx, pcy = _center(pbox)
                diag = max(
                    20.0,
                    float(np.hypot(pbox[2] - pbox[0], pbox[3] - pbox[1])),
                )
                for c, det_box in enumerate(boxes):
                    iou = _iou(pbox, det_box)
                    dcx, dcy = _center(det_box)
                    dist_ratio = float(np.hypot(dcx - pcx, dcy - pcy)) / diag
                    if iou >= self.iou_thresh or dist_ratio <= self.max_center_dist_ratio:
                        cost[r, c] = (1.0 - iou) + 0.35 * dist_ratio

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] >= 1e5:
                    continue
                tid = track_ids[r]
                tr = self.active[tid]
                dt = t_sec - tr.last_t
                if dt > 1e-3:
                    ocx, ocy = _center(tr.box)
                    ncx, ncy = _center(boxes[c])
                    inst_vx = (ncx - ocx) / dt
                    inst_vy = (ncy - ocy) / dt
                    alpha = 0.5
                    tr.vx_px = alpha * inst_vx + (1.0 - alpha) * tr.vx_px
                    tr.vy_px = alpha * inst_vy + (1.0 - alpha) * tr.vy_px

                tr.box = boxes[c].copy()
                tr.cls_name = classes[c]
                tr.cls_votes[classes[c]] = tr.cls_votes.get(classes[c], 0) + 1
                tr.conf = confs[c]
                tr.last_t = t_sec
                tr.hits += 1
                matched_tracks[c] = tr

        for c, tr in enumerate(matched_tracks):
            if tr is None:
                tid = self.next_id
                self.next_id += 1
                new_tr = TrackState(
                    track_id=tid,
                    box=boxes[c].copy(),
                    cls_name=classes[c],
                    conf=confs[c],
                    last_t=t_sec,
                    first_t=t_sec,
                    cls_votes={classes[c]: 1},
                )
                self.active[tid] = new_tr
                matched_tracks[c] = new_tr

        return [tr for tr in matched_tracks if tr is not None]

    def all_tracks(self) -> List[TrackState]:
        combined = {**self.finished, **self.active}
        return [combined[k] for k in sorted(combined.keys())]


import argparse
import csv
import gc
import os
import platform
import time
from collections import Counter, defaultdict, deque
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.classifier import classify_posture

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

LABEL_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Standing": (46, 204, 113),
    "Sitting": (52, 152, 219),
    "Lying down": (155, 89, 182),
    "Bending": (230, 126, 34),
    "Squatting / Crouching": (241, 196, 15),
    "Unknown": (149, 165, 166),
}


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


class SimpleTracker:
    def __init__(self, iou_thresh: float = 0.3, max_age: int = 15) -> None:
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, Tuple[np.ndarray, int]] = {}

    def update(self, boxes: np.ndarray, frame_idx: int) -> List[int]:
        self.tracks = {
            tid: (b, f) for tid, (b, f) in self.tracks.items() if frame_idx - f <= self.max_age
        }
        assigned = [-1] * len(boxes)
        used_tids = set()

        for i, box in enumerate(boxes):
            best_iou = self.iou_thresh
            best_tid = -1
            for tid, (tbox, _) in self.tracks.items():
                if tid in used_tids:
                    continue
                score = _iou(box, tbox)
                if score > best_iou:
                    best_iou = score
                    best_tid = tid
            if best_tid == -1:
                best_tid = self.next_id
                self.next_id += 1
            assigned[i] = best_tid
            used_tids.add(best_tid)
            self.tracks[best_tid] = (box.copy(), frame_idx)

        return assigned


def draw_person(
    frame: np.ndarray,
    bbox: np.ndarray,
    kpts: np.ndarray,
    label: str,
    conf: float,
    track_id: int,
    kpt_thresh: float = 0.3,
) -> None:
    color = LABEL_COLORS.get(label, (255, 255, 255))
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    for i, j in SKELETON_EDGES:
        if kpts[i, 2] >= kpt_thresh and kpts[j, 2] >= kpt_thresh:
            p1 = (int(round(kpts[i, 0])), int(round(kpts[i, 1])))
            p2 = (int(round(kpts[j, 0])), int(round(kpts[j, 1])))
            cv2.line(frame, p1, p2, color, 2)

    for idx in range(kpts.shape[0]):
        if kpts[idx, 2] >= kpt_thresh:
            pt = (int(round(kpts[idx, 0])), int(round(kpts[idx, 1])))
            cv2.circle(frame, pt, 3, (255, 255, 255), -1)

    prefix = f"ID {track_id} | " if track_id >= 0 else ""
    text = f"{prefix}{label} ({conf:.2f})"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(th + 8, y1)
    cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 4, ty - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
    )


def run_pipeline(
    input_path: str,
    output_video: str,
    output_csv: str,
    model_name: str = "yolov8n-pose.pt",
    conf_thresh: float = 0.35,
    smooth_window: int = 5,
) -> None:
    torch.set_num_threads(4)
    os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    model = YOLO(model_name)
    tracker = SimpleTracker()
    history: Dict[int, Deque[str]] = defaultdict(lambda: deque(maxlen=smooth_window))

    rows = []
    frame_idx = 0
    t_start = time.perf_counter()

    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.predict(frame, conf=conf_thresh, verbose=False)
            res = results[0]

            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                det_confs = res.boxes.conf.cpu().numpy()
                kpts_all = res.keypoints.data.cpu().numpy()
                ids = tracker.update(boxes_xyxy, frame_idx)

                for box, d_conf, kpts, tid in zip(boxes_xyxy, det_confs, kpts_all, ids):
                    raw_label, p_conf, _ = classify_posture(kpts, box, float(d_conf))
                    if smooth_window > 1:
                        history[tid].append(raw_label)
                        label = Counter(history[tid]).most_common(1)[0][0]
                    else:
                        label = raw_label

                    draw_person(frame, box, kpts, label, p_conf, tid)
                    rows.append([
                        frame_idx,
                        round(frame_idx / fps, 3),
                        tid,
                        round(float(box[0]), 1),
                        round(float(box[1]), 1),
                        round(float(box[2]), 1),
                        round(float(box[3]), 1),
                        label,
                        p_conf,
                    ])

            del results, res
            writer.write(frame)
            frame_idx += 1
            if frame_idx % 100 == 0:
                gc.collect()
                elapsed = time.perf_counter() - t_start
                print(f"Processed {frame_idx}/{total_frames} frames ({frame_idx / elapsed:.2f} FPS)")

    elapsed = time.perf_counter() - t_start
    cap.release()
    writer.release()

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "timestamp_s", "track_id", "x1", "y1", "x2", "y2", "label", "confidence"])
        w.writerows(rows)

    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor() or os.cpu_count()} cores)"
    print(f"Done: {frame_idx} frames in {elapsed:.2f}s ({frame_idx / max(elapsed, 1e-6):.2f} FPS) on {device}")
    print(f"Output video: {output_video}")
    print(f"Predictions CSV: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Posture estimation video pipeline")
    parser.add_argument("--input", default="data/input.mp4")
    parser.add_argument("--output", default="output/output.mp4")
    parser.add_argument("--csv", default="output/predictions.csv")
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--smooth", type=int, default=5)
    args = parser.parse_args()

    run_pipeline(
        input_path=args.input,
        output_video=args.output,
        output_csv=args.csv,
        model_name=args.model,
        conf_thresh=args.conf,
        smooth_window=args.smooth,
    )


if __name__ == "__main__":
    main()

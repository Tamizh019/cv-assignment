import argparse
import csv
import gc
import os
import re
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENCV_FFMPEG_THREADS", "2")

import cv2
import numpy as np

from src.calibration import GroundProjector
from src.detector import ONNXVehicleDetector, VEHICLE_CLASS_IDS
from src.tracker import TimeAwareTracker, TrackState

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (46, 204, 113),
    "motorcycle": (241, 196, 15),
    "bicycle": (26, 188, 156),
    "bus": (52, 152, 219),
    "truck": (230, 126, 34),
}


def infer_profile_name(video_path: str) -> str:
    stem = os.path.splitext(os.path.basename(video_path))[0].lower()
    m = re.search(r"video_\d+", stem)
    return m.group(0) if m else "video_1"


def update_track_speed(
    track: TrackState,
    projector: GroundProjector,
    t_sec: float,
    frame_w: int,
    frame_h: int,
    min_window_sec: float = 0.35,
    max_window_sec: float = 0.90,
) -> Optional[float]:
    x1, y1, x2, y2 = [float(v) for v in track.box]
    if x1 <= 4 or y1 <= 4 or x2 >= frame_w - 4 or y2 >= frame_h - 4:
        return track.current_speed_kmh

    cx = 0.5 * (x1 + x2)
    cy = y1 + 0.92 * (y2 - y1)
    if not projector.in_roi(cx, cy):
        return track.current_speed_kmh

    wx, wy = projector.pixel_to_meters(cx, cy)
    track.world_history.append((t_sec, wx, wy))

    if len(track.world_history) < 3:
        return track.current_speed_kmh

    ref_entry = None
    for entry in track.world_history:
        dt = t_sec - entry[0]
        if min_window_sec <= dt <= max_window_sec:
            ref_entry = entry
            break

    if ref_entry is None:
        oldest = track.world_history[0]
        if (t_sec - oldest[0]) >= min_window_sec and (t_sec - oldest[0]) <= 3.5:
            ref_entry = oldest

    if ref_entry is None:
        return track.current_speed_kmh

    dt = t_sec - ref_entry[0]
    if dt <= 1e-3:
        return track.current_speed_kmh

    dist_m = float(np.hypot(wx - ref_entry[1], wy - ref_entry[2]))
    raw_kmh = (dist_m / dt) * 3.6
    if raw_kmh > 180.0:
        return track.current_speed_kmh
    if raw_kmh < 2.0:
        raw_kmh = 0.0

    if track.current_speed_kmh is None:
        track.current_speed_kmh = raw_kmh
    else:
        track.current_speed_kmh = 0.35 * raw_kmh + 0.65 * track.current_speed_kmh

    track.speed_history.append(track.current_speed_kmh)
    return track.current_speed_kmh


def draw_annotation(frame: np.ndarray, track: TrackState) -> None:
    cls_name = track.dominant_class()
    color = CLASS_COLORS.get(cls_name, (255, 255, 255))
    x1, y1, x2, y2 = [int(round(v)) for v in track.box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    speed_str = f"{track.current_speed_kmh:.1f} km/h" if track.current_speed_kmh is not None else "..."
    label = f"ID {track.track_id} {cls_name} | {speed_str}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(th + 8, y1)
    cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), color, -1)
    cv2.putText(frame, label, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)


def process_video(
    input_path: str,
    output_video: str,
    summary_csv: str,
    model_name: str = "yolov8n.onnx",
    conf_thresh: float = 0.3,
    profile_key: Optional[str] = None,
) -> None:
    os.makedirs(os.path.dirname(output_video) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(summary_csv) or ".", exist_ok=True)

    use_onnx = model_name.lower().endswith(".onnx")
    if use_onnx:
        detector = ONNXVehicleDetector(model_name, conf_thresh=conf_thresh)
        pt_model = None
    else:
        from ultralytics import YOLO
        detector = None
        pt_model = YOLO(model_name)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    reported_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    profile = profile_key or infer_profile_name(input_path)
    projector = GroundProjector(profile)
    tracker = TimeAwareTracker(max_lost_sec=1.2)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, reported_fps, (width, height))

    frame_idx = 0
    prev_t_sec = 0.0
    dts: List[float] = []
    t_wall_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        if frame_idx == 0:
            t_sec = pos_msec / 1000.0 if pos_msec > 0 else 0.0
        else:
            t_sec = (
                pos_msec / 1000.0
                if pos_msec > prev_t_sec * 1000.0
                else prev_t_sec + (1.0 / reported_fps)
            )

        if frame_idx > 0:
            dts.append(t_sec - prev_t_sec)
        dt_ms = (t_sec - prev_t_sec) * 1000.0 if frame_idx > 0 else 0.0
        prev_t_sec = t_sec

        if use_onnx and detector is not None:
            boxes, cls_names, confs = detector.predict(frame)
        else:
            res = pt_model.predict(
                frame,
                conf=conf_thresh,
                classes=list(VEHICLE_CLASS_IDS.keys()),
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy()
                cls_ids = res.boxes.cls.int().cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                cls_names = [VEHICLE_CLASS_IDS[c] for c in cls_ids]
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                cls_names, confs = [], []

        if len(boxes) > 0:
                tracks = tracker.update(boxes, cls_names, confs, t_sec)
                for tr in tracks:
                    update_track_speed(tr, projector, t_sec, width, height)
                    if tr.hits >= 2:
                        draw_annotation(frame, tr)

        hud = f"t={t_sec:.2f}s | dt={dt_ms:.1f}ms | active={len(tracker.active)}"
        cv2.putText(frame, hud, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)

        writer.write(frame)
        frame_idx += 1
        if frame_idx % 200 == 0:
            gc.collect()
            elapsed = time.perf_counter() - t_wall_start
            print(
                f"[{os.path.basename(input_path)}] {frame_idx}/{total_frames} frames "
                f"({frame_idx / elapsed:.1f} FPS)"
            )

    elapsed = time.perf_counter() - t_wall_start
    cap.release()
    writer.release()

    tracks_all = [tr for tr in tracker.all_tracks() if tr.hits >= 3]
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "track_id",
            "vehicle_class",
            "first_seen_s",
            "last_seen_s",
            "duration_s",
            "frames_seen",
            "avg_speed_kmh",
            "median_speed_kmh",
            "max_speed_kmh",
        ])
        for tr in tracks_all:
            if tr.speed_history:
                avg_s = round(float(np.mean(tr.speed_history)), 2)
                med_s = round(float(np.median(tr.speed_history)), 2)
                max_s = round(float(np.max(tr.speed_history)), 2)
            else:
                avg_s = med_s = max_s = ""
            w.writerow([
                tr.track_id,
                tr.dominant_class(),
                round(tr.first_t, 2),
                round(tr.last_t, 2),
                round(tr.last_t - tr.first_t, 2),
                tr.hits,
                avg_s,
                med_s,
                max_s,
            ])

    med_dt_ms = float(np.median(dts) * 1000.0) if dts else 0.0
    max_dt_ms = float(np.max(dts) * 1000.0) if dts else 0.0
    print(
        f"Finished {os.path.basename(input_path)}: {frame_idx} frames in {elapsed:.1f}s "
        f"({frame_idx / max(elapsed, 1e-6):.2f} proc FPS), "
        f"median_dt={med_dt_ms:.1f}ms, max_dt={max_dt_ms:.1f}ms, tracked_vehicles={len(tracks_all)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vehicle tracking and speed estimation")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output", required=True, help="Annotated output video path")
    parser.add_argument("--summary", required=True, help="Per-vehicle summary CSV path")
    parser.add_argument("--model", default="yolov8n.onnx")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--profile", default=None, help="Calibration profile (video_1, video_2, video_3)")
    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_video=args.output,
        summary_csv=args.summary,
        model_name=args.model,
        conf_thresh=args.conf,
        profile_key=args.profile,
    )


if __name__ == "__main__":
    main()

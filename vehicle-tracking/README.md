# Vehicle Tracking and Speed Estimation

Pipeline that detects vehicles (`car`, `motorcycle`, `bicycle`, `bus`, `truck`), tracks them with persistent IDs across frames, and estimates ground speed in km/h from fixed-camera traffic video.

GitHub Repository: https://github.com/Tamizh019/cv-assignment/tree/main/vehicle-tracking

## Setup and Usage

```bash
cd vehicle-tracking
pip install -r requirements.txt
```

Run on all three test videos (`data/video_1.mp4`, `data/video_2.mp4`, `data/video_3.mp4`):

```bash
python -m src.run_all --videos-dir data --out-dir output
```

Or run on a single video:

```bash
python -m src.pipeline --input data/video_3.mp4 --output output/video_3_out.mp4 --summary output/video_3_summary.csv
```

Note on output videos: `video_1_out.mp4` (129.7 MB) and `video_3_out.mp4` (99.7 MB) are excluded from git due to GitHub's 100 MB file limit. Per-vehicle summary CSVs are tracked in `output/`, and the annotated `.mp4` outputs are generated in `output/` when running the script (or shared via Drive link).

## Approach

1. **Detection (`src/detector.py`)**: Uses `yolov8n.onnx` via `onnxruntime` on CPU, keeping memory usage low enough to decode 1080p H.264 streams without hitting paging limits. Filters detections to COCO vehicle classes (`bicycle`, `car`, `motorcycle`, `bus`, `truck`).
2. **Perspective Calibration (`src/calibration.py`)**: Each camera view uses a 4-point homography (`cv2.getPerspectiveTransform`) mapping road-plane pixel coordinates (bottom-center of each bounding box) to meters, calibrated against standard highway/arterial lane widths (3.5 m - 3.65 m per lane) and dashed lane-marking cycles.
3. **Time-Aware Tracking (`src/tracker.py`)**: Uses Hungarian assignment (`scipy.optimize.linear_sum_assignment`) on predicted bounding boxes. Before matching, each active track's box is projected forward using its pixel velocity multiplied by the actual elapsed frame time `dt`, rather than assuming a constant frame gap.
4. **Speed Estimation (`src/pipeline.py`)**: Computes displacement in world meters over a sliding time window (0.35s - 0.90s, or up to 3.5s across dropped frames), converts m/s to km/h, and applies exponential smoothing. Vehicles touching the frame border are skipped during speed updates so partial entry/exit clipping does not cause fake speed spikes.

## Handling Different Frame Rates and Missing Frames

Checking `CAP_PROP_POS_MSEC` across the three input videos showed:

- `video_1.mp4`: 1920x1080, 30.00 fps, uniform `dt = 33.3 ms`, 0 dropped-frame gaps.
- `video_2.mp4`: 1920x1080, 10.00 fps, uniform `dt = 100.0 ms`, 0 dropped-frame gaps.
- `video_3.mp4`: 1280x720, header reports `20.147 fps`, actual base rate is 25 fps (`median dt = 40.0 ms`) with **373 missing-frame gaps** up to `3080.0 ms` (3.08 seconds).

Instead of dividing by `1 / CAP_PROP_FPS`, the pipeline reads per-frame presentation timestamps (`CAP_PROP_POS_MSEC`). Both the tracker's constant-velocity motion prediction and the sliding-window world speed calculation use actual elapsed seconds `t_now - t_prev`, so `video_2.mp4` at 10 fps and `video_3.mp4` across 80 ms - 3080 ms gaps yield consistent km/h estimates without speed spikes.

## Results

| Video | Resolution | Effective Timing | Tracked Vehicles | Median Speed (km/h) | Speed IQR (P25 - P75) | Proc Speed (CPU) |
| --- | --- | --- | --- | --- | --- | --- |
| `video_1.mp4` | 1920x1080 | 30.0 fps (`dt=33.3 ms`) | 104 | 32.6 | 23.1 - 49.3 | 10.14 FPS |
| `video_2.mp4` | 1920x1080 | 10.0 fps (`dt=100.0 ms`) | 93 | 17.4 | 11.2 - 34.0 | 8.77 FPS |
| `video_3.mp4` | 1280x720 | 25.0 fps + 373 gaps (`max dt=3080 ms`) | 319 | 50.8 | 32.7 - 63.4 | 11.69 FPS |

- On `video_3.mp4`, free-flowing traffic on the right carriageway typically reads 65 - 100 km/h while the congested left carriageway reads 0 - 47 km/h.
- On `video_2.mp4`, moving city vehicles read 14 - 48 km/h and parked vehicles along the upper-right service road stay near 0 - 3 km/h.

## Limitations and Next Steps

- Pretrained COCO weights do not include an `auto-rickshaw` class, so auto-rickshaws in `video_2.mp4` are labeled as `car` or `truck`. Fine-tuning on an Indian traffic dataset (e.g. IDD) would separate three-wheelers cleanly.
- Homography assumes a flat planar road; on curved stretches (such as the far top bend of `video_2.mp4`) or near the horizon, perspective compression increases speed variance.
- Adding a short multi-frame track retention buffer across >1.2s drops and a custom ANPR stage (plate detector + OCR) are the next planned extensions.

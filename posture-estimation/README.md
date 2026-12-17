# Posture Estimation Pipeline

End-to-end pipeline that detects people in a video, estimates 17 COCO keypoints using `yolov8n-pose`, tracks them across frames, and classifies each person's posture into one of five classes (`Standing`, `Sitting`, `Lying down`, `Bending`, `Squatting / Crouching`) or `Unknown`.

GitHub Repository: https://github.com/Tamizh019/cv-assignment/tree/main/posture-estimation

## Input Video and Sources

`data/input.mp4` (53.03 seconds, 1280x720, 30 fps) was assembled by trimming and joining three free-to-use clips from Wikimedia Commons:

1. Sunrise Yoga B-Roll (0s - 16s): https://commons.wikimedia.org/wiki/File:Sunrise_Yoga_B-Roll_(1022214).webm (License: Public domain)
2. MWR Offers Power Yoga Classes on NSA Souda Bay (15s - 45s): https://commons.wikimedia.org/wiki/File:MWR_Offers_Power_Yoga_Classes_on_NSA_Souda_Bay_(1031034).webm (License: Public domain)
3. Squat - exercise demonstration video (0s - 7.1s): https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm (License: CC BY 3.0)

## Setup and Usage

```bash
pip install -r requirements.txt
```

Run the pipeline to reproduce `output/output.mp4` and `output/predictions.csv`:

```bash
python -m src.pipeline --input data/input.mp4 --output output/output.mp4 --csv output/predictions.csv
```

Run evaluation against the hand-labeled ground truth:

```bash
python -m src.evaluate --gt eval/ground_truth.csv --pred output/predictions.csv --out eval/metrics.json
```

## Approach and Design Choices

- **Detector and Pose Estimator**: I used `yolov8n-pose` because it detects multiple people and predicts 17 keypoints in a single pass and runs comfortably on a laptop CPU without needing a GPU.
- **Posture Classifier (`src/classifier.py`)**: Instead of training a black-box classifier on limited data, I wrote geometric rules on the shoulder, hip, knee, and ankle keypoints:
  - Torso angle from vertical separates upright postures from `Bending` (>= 42 deg) and `Lying down` (>= 55 deg with horizontal box aspect).
  - Interior knee angle (< 125 deg) and hip-to-knee vertical drop separate upright `Standing` from `Sitting` and `Squatting / Crouching`.
- **Confusing Pairs**:
  - *Bending vs. Squatting*: Checked knee angle. Straight or slightly bent legs (>= 130 deg) with a tilted torso map to `Bending`; deeply bent knees map to `Squatting` or `Sitting`.
  - *Sitting vs. Squatting*: Checked whether ankles sit clearly below the knees (`knee_ankle_dy > 0.08 * box_h` and `hip_ankle_dy > 0.15 * box_h`). Floor-seated postures have hips and ankles near the same vertical level and map to `Sitting`.
  - *Sitting vs. Lying down*: Separated by torso angle from vertical and bounding-box aspect ratio.
- **Confidence Score**: Computed as the product of the mean detection/keypoint visibility score and a normalized margin from the decision boundary, clamped between 0 and 1.
- **Tracking and Smoothing**: A lightweight IoU tracker (`SimpleTracker`) assigns persistent IDs and applies a 5-frame majority vote to reduce single-frame label flicker.

## Evaluation Results

- **Hardware and Speed**: 22.13 FPS (1591 frames in 71.90s) on CPU (AMD64, 16 logical cores, 4 PyTorch threads, no GPU).
- **Ground Truth**: 246 person-instances hand-labeled across 80 sampled frames (every 20th frame).
- **Detection Recall**: 240 / 246 detected (6 missed detections, 97.56% recall).
- **Posture Accuracy**: 68.75% on detected instances (75 wrong posture labels), 67.07% end-to-end.
- **Unknown Usage**: 657 / 4783 total predictions across the video (13.74%), triggered when bounding boxes are under 80 px or fewer than 6 keypoints are visible.

Per-class metrics (on detected instances):

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Standing | 0.69 | 0.78 | 0.73 | 59 |
| Sitting | 0.91 | 0.52 | 0.66 | 99 |
| Lying down | 0.90 | 0.76 | 0.82 | 46 |
| Bending | 0.50 | 0.50 | 0.50 | 4 |
| Squatting / Crouching | 0.10 | 0.80 | 0.18 | 5 |
| Unknown | 0.77 | 1.00 | 0.87 | 27 |

## Failure Cases

1. **00:04.0 (frame 120, background instructor)**: A person in a wide standing lunge is labeled `Squatting / Crouching` because the bent front knee lowers the average knee angle below 125 degrees.
2. **00:18.7 (frame 560, right person)**: During a side-stretch in a wide stance, the bent front knee causes a false `Squatting / Crouching` prediction instead of `Standing`.
3. **00:32.0 (frame 960, far-left person)**: A person lying on their back with knees raised toward a head-on camera is misclassified as `Squatting / Crouching` because the torso foreshortens in 2D.
4. **00:37.3 (frame 1120, background)**: Two people lying on mats behind the foreground person are missed by the detector due to heavy foreground occlusion.
5. **00:41.3 (frame 1240, foreground)**: A close-up from the waist up lacks hip and knee keypoints, so the classifier outputs `Unknown` instead of `Sitting`.

## What I Would Improve Next

1. Train a lightweight MLP or gradient-boosted classifier on normalized 2D keypoint distances and angles (plus bounding-box aspect ratio) to handle foreshortened camera angles better than fixed thresholds.
2. Separate wide-stance lunges from true squats by checking the horizontal spread between left and right ankles relative to hip width.
3. Add a brief transition window or velocity check on hip height so fast transitions (such as sit-to-stand) are smoothed without lagging.

## AI Tools Used

- Used an AI coding assistant to help search for public-domain/CC-licensed clips, scaffold the pipeline and evaluation scripts, and format the metrics output.

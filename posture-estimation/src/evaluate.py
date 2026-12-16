import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.classifier import CLASSES


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def evaluate(
    gt_path: str,
    pred_path: str,
    out_json: str,
    iou_thresh: float = 0.3,
) -> Dict:
    gt_df = pd.read_csv(gt_path)
    pred_df = pd.read_csv(pred_path)

    y_true_matched: List[str] = []
    y_pred_matched: List[str] = []
    missed_count = 0
    matched_rows = []

    for frame_id, gt_group in gt_df.groupby("frame"):
        preds = pred_df[pred_df["frame"] == frame_id].reset_index(drop=True)
        used_preds = set()

        for _, gt_row in gt_group.iterrows():
            gt_box = [gt_row["x1"], gt_row["y1"], gt_row["x2"], gt_row["y2"]]
            best_iou = 0.0
            best_idx = -1

            for pidx, p_row in preds.iterrows():
                if pidx in used_preds:
                    continue
                p_box = [p_row["x1"], p_row["y1"], p_row["x2"], p_row["y2"]]
                iou = compute_iou(gt_box, p_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = pidx

            if best_idx >= 0 and best_iou >= iou_thresh:
                used_preds.add(best_idx)
                pred_label = str(preds.loc[best_idx, "label"])
                true_label = str(gt_row["true_label"])
                y_true_matched.append(true_label)
                y_pred_matched.append(pred_label)
                matched_rows.append((int(frame_id), true_label, pred_label, round(best_iou, 3)))
            else:
                missed_count += 1

    total_gt = len(gt_df)
    detected_gt = len(y_true_matched)
    wrong_labels = sum(1 for t, p in zip(y_true_matched, y_pred_matched) if t != p)
    det_accuracy = accuracy_score(y_true_matched, y_pred_matched) if detected_gt > 0 else 0.0
    end_to_end_acc = (detected_gt - wrong_labels) / total_gt if total_gt > 0 else 0.0

    present_labels = [c for c in CLASSES if c in set(y_true_matched) | set(y_pred_matched)]
    report = classification_report(
        y_true_matched,
        y_pred_matched,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_matched, y_pred_matched, labels=present_labels)

    total_preds = len(pred_df)
    unknown_preds = int((pred_df["label"] == "Unknown").sum()) if total_preds > 0 else 0

    metrics = {
        "total_ground_truth_instances": total_gt,
        "detected_instances": detected_gt,
        "missed_detections": missed_count,
        "detection_recall": round(detected_gt / total_gt, 4) if total_gt > 0 else 0.0,
        "wrong_posture_labels_on_detected": wrong_labels,
        "posture_accuracy_on_detected": round(float(det_accuracy), 4),
        "end_to_end_accuracy": round(float(end_to_end_acc), 4),
        "unknown_predictions_total_video": unknown_preds,
        "unknown_rate_total_video": round(unknown_preds / total_preds, 4) if total_preds > 0 else 0.0,
        "labels": present_labels,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Total GT instances: {total_gt}")
    print(f"Detected: {detected_gt} | Missed detections: {missed_count} (Det Recall: {metrics['detection_recall']:.2%})")
    print(f"Wrong posture labels (among detected): {wrong_labels}")
    print(f"Accuracy (on detected): {det_accuracy:.2%}")
    print(f"Accuracy (end-to-end):  {end_to_end_acc:.2%}")
    print(f"Unknown predictions across full video: {unknown_preds}/{total_preds} ({metrics['unknown_rate_total_video']:.2%})")
    print("\nPer-class metrics (on detected instances):")
    print(classification_report(y_true_matched, y_pred_matched, labels=present_labels, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    cm_df = pd.DataFrame(cm, index=present_labels, columns=present_labels)
    print(cm_df.to_string())

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate posture predictions against ground truth")
    parser.add_argument("--gt", default="eval/ground_truth.csv")
    parser.add_argument("--pred", default="output/predictions.csv")
    parser.add_argument("--out", default="eval/metrics.json")
    parser.add_argument("--iou", type=float, default=0.3)
    args = parser.parse_args()
    evaluate(args.gt, args.pred, args.out, args.iou)


if __name__ == "__main__":
    main()

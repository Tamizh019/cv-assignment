import argparse
import os
from src.pipeline import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vehicle tracking pipeline on all videos in a folder")
    parser.add_argument("--videos-dir", default="data", help="Folder containing video_1.mp4, video_2.mp4, video_3.mp4")
    parser.add_argument("--out-dir", default="output", help="Output directory")
    parser.add_argument("--model", default="yolov8n.onnx")
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    for name in ("video_1.mp4", "video_2.mp4", "video_3.mp4"):
        in_path = os.path.join(args.videos_dir, name)
        if not os.path.exists(in_path):
            print(f"Skipping missing file: {in_path}")
            continue
        stem = os.path.splitext(name)[0]
        out_vid = os.path.join(args.out_dir, f"{stem}_out.mp4")
        out_csv = os.path.join(args.out_dir, f"{stem}_summary.csv")
        process_video(in_path, out_vid, out_csv, model_name=args.model, conf_thresh=args.conf)


if __name__ == "__main__":
    main()

from typing import Dict, Tuple
import cv2
import numpy as np


VIDEO_CALIBRATIONS: Dict[str, Dict] = {
    "video_1": {
        "src_pts": [
            [140.0, 350.0],
            [440.0, 290.0],
            [1520.0, 635.0],
            [320.0, 1020.0],
        ],
        "dst_pts": [
            [0.0, 0.0],
            [12.5, 0.0],
            [12.5, 45.0],
            [0.0, 45.0],
        ],
        "roi_y_min": 220,
        "roi_y_max": 1070,
    },
    "video_2": {
        "src_pts": [
            [340.0, 340.0],
            [1280.0, 310.0],
            [1920.0, 880.0],
            [450.0, 950.0],
        ],
        "dst_pts": [
            [0.0, 0.0],
            [12.0, 0.0],
            [12.0, 28.0],
            [0.0, 28.0],
        ],
        "roi_y_min": 260,
        "roi_y_max": 1060,
    },
    "video_3": {
        "src_pts": [
            [733.0, 390.0],
            [915.0, 390.0],
            [1225.0, 720.0],
            [800.0, 720.0],
        ],
        "dst_pts": [
            [0.0, 0.0],
            [10.95, 0.0],
            [10.95, 32.0],
            [0.0, 32.0],
        ],
        "roi_y_min": 300,
        "roi_y_max": 715,
    },
}


class GroundProjector:
    def __init__(self, profile_key: str) -> None:
        cfg = VIDEO_CALIBRATIONS.get(profile_key, VIDEO_CALIBRATIONS["video_1"])
        src = np.array(cfg["src_pts"], dtype=np.float32)
        dst = np.array(cfg["dst_pts"], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.roi_y_min = int(cfg["roi_y_min"])
        self.roi_y_max = int(cfg["roi_y_max"])

    def in_roi(self, x: float, y: float) -> bool:
        return self.roi_y_min <= y <= self.roi_y_max

    def pixel_to_meters(self, x: float, y: float) -> Tuple[float, float]:
        pt = np.array([[[x, y]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H)[0, 0]
        return float(mapped[0]), float(mapped[1])


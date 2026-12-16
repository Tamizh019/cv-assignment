from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

VEHICLE_CLASS_IDS: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class ONNXVehicleDetector:
    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 640,
        conf_thresh: float = 0.3,
        iou_thresh: float = 0.45,
        threads: int = 4,
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.target_ids = sorted(VEHICLE_CLASS_IDS.keys())

    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        h, w = img.shape[:2]
        scale = min(self.imgsz / w, self.imgsz / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        pad_w = (self.imgsz - nw) / 2.0
        pad_h = (self.imgsz - nh) / 2.0
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return canvas, scale, (pad_w, pad_h)

    def predict(self, frame: np.ndarray) -> Tuple[np.ndarray, List[str], List[float]]:
        h, w = frame.shape[:2]
        canvas, scale, (pad_w, pad_h) = self._letterbox(frame)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        preds = self.session.run(None, {self.input_name: blob})[0][0].T
        boxes_cxcywh = preds[:, :4]
        cls_scores = preds[:, 4:]

        target_scores = cls_scores[:, self.target_ids]
        best_local = np.argmax(target_scores, axis=1)
        best_confs = target_scores[np.arange(len(target_scores)), best_local]

        mask = best_confs >= self.conf_thresh
        if not np.any(mask):
            return np.empty((0, 4), dtype=np.float32), [], []

        boxes_sel = boxes_cxcywh[mask]
        confs_sel = best_confs[mask]
        cls_sel = [VEHICLE_CLASS_IDS[self.target_ids[i]] for i in best_local[mask]]

        x1 = (boxes_sel[:, 0] - 0.5 * boxes_sel[:, 2] - pad_w) / scale
        y1 = (boxes_sel[:, 1] - 0.5 * boxes_sel[:, 3] - pad_h) / scale
        x2 = (boxes_sel[:, 0] + 0.5 * boxes_sel[:, 2] - pad_w) / scale
        y2 = (boxes_sel[:, 1] + 0.5 * boxes_sel[:, 3] - pad_h) / scale

        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes, confs_sel.tolist(), self.conf_thresh, self.iou_thresh
        )
        if len(indices) == 0:
            return np.empty((0, 4), dtype=np.float32), [], []

        keep = np.array(indices).flatten().tolist()
        final_boxes = np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], axis=1).astype(np.float32)
        final_cls = [cls_sel[i] for i in keep]
        final_confs = [float(confs_sel[i]) for i in keep]
        return final_boxes, final_cls, final_confs

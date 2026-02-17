from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from app.yolo_inference.backends.base import AbstractModelBackend

DEFAULT_INPUT_SIZE = 640


def _letterbox(img: np.ndarray, size: int):
    h, w = img.shape[:2]
    scale = min(size / w, size / h)

    nw = int(w * scale)
    nh = int(h * scale)

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad_w = size - nw
    pad_h = size - nh

    pad_left = pad_w // 2
    pad_top = pad_h // 2

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_h - pad_top,
        pad_left,
        pad_w - pad_left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )

    return padded, scale, pad_left, pad_top


class ONNXBackend(AbstractModelBackend):

    def __init__(self) -> None:
        self._session: Optional[Any] = None
        self._input_name: Optional[str] = None
        self._input_size: int = DEFAULT_INPUT_SIZE
        self._ready: bool = False
        self._lock = threading.Lock()

    # -------------------------
    # Public API
    # -------------------------

    def load(self, weights_path: Path) -> None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(path)

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3

        available = ort.get_available_providers()

        with self._lock:
            self._ready = False
            self._session = None

            # 1️⃣ Пробуем CUDA
            if "CUDAExecutionProvider" in available:
                try:
                    self._session = ort.InferenceSession(
                        str(path),
                        sess_options=sess_options,
                        providers=["CUDAExecutionProvider"],
                    )
                    print("ONNX loaded with CUDA")
                except Exception as e:
                    print("CUDA failed:", e)
                    self._session = None

            # 2️⃣ Fallback на CPU
            if self._session is None:
                self._session = ort.InferenceSession(
                    str(path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
                print("ONNX loaded with CPU")

            self._input_name = self._session.get_inputs()[0].name
            shape = self._session.get_inputs()[0].shape

            if len(shape) >= 4 and isinstance(shape[2], int):
                self._input_size = shape[2]

            self._ready = True

        self._prewarm()

    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.45,
        iou: float = 0.45,
    ) -> Tuple[np.ndarray, List[Any]]:

        if not self._ready:
            return frame, []

        padded, scale, pad_left, pad_top = _letterbox(frame, self._input_size)

        blob = cv2.dnn.blobFromImage(
            padded,
            1.0 / 255.0,
            (self._input_size, self._input_size),
            swapRB=True,
            crop=False,
        )

        with self._lock:
            outputs = self._session.run(None, {self._input_name: blob})

        output = outputs[0]

        # YOLOv8: (1, 84, N)
        if len(output.shape) == 3:
            output = np.transpose(output, (0, 2, 1))[0]

        boxes = []
        scores = []
        class_ids = []

        for row in output:
            cx, cy, w, h = row[:4]
            class_scores = row[4:]

            score = np.max(class_scores)
            if score < conf:
                continue

            class_id = int(np.argmax(class_scores))

            x1 = (cx - w / 2 - pad_left) / scale
            y1 = (cy - h / 2 - pad_top) / scale
            x2 = (cx + w / 2 - pad_left) / scale
            y2 = (cy + h / 2 - pad_top) / scale

            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(float(score))
            class_ids.append(class_id)

        if not boxes:
            return frame, []

        indices = cv2.dnn.NMSBoxes(boxes, scores, conf, iou)

        if indices is None or len(indices) == 0:
            return frame, []

        indices = np.array(indices).flatten()

        annotated = frame.copy()

        final_boxes = []
        final_scores = []
        final_class_ids = []

        for i in indices:
            x, y, w, h = boxes[i]

            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(frame.shape[1], int(x + w))
            y2 = min(frame.shape[0], int(y + h))

            if x2 <= x1 or y2 <= y1:
                continue

            final_boxes.append([x1, y1, x2, y2])
            final_scores.append(scores[i])
            final_class_ids.append(class_ids[i])

            np.random.seed(class_ids[i])
            color = tuple(int(c) for c in np.random.uniform(0, 255, 3))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        results_out = [{
            "boxes": final_boxes,
            "scores": final_scores,
            "class_ids": final_class_ids,
        }]

        return annotated, results_out

    def unload_model(self) -> None:
        with self._lock:
            self._session = None
            self._ready = False

    # -------------------------
    # Compatibility with UI
    # -------------------------

    def is_exporting(self) -> bool:
        return False

    def get_export_error(self):
        return None

    @property
    def is_loaded(self) -> bool:
        return self._ready

    # -------------------------
    # Internal
    # -------------------------

    def _prewarm(self) -> None:
        try:
            dummy = np.zeros((self._input_size, self._input_size, 3), dtype=np.uint8)

            blob = cv2.dnn.blobFromImage(
                dummy,
                1.0 / 255.0,
                (self._input_size, self._input_size),
                swapRB=True,
                crop=False,
            )

            with self._lock:
                self._session.run(None, {self._input_name: blob})

            print("ONNX prewarm success")

        except Exception as e:
            print("ONNX prewarm failed:", e)

"""
PyTorch (Ultralytics YOLO) inference backend.

Model lifecycle (Part 1): Model is created only in the inference thread via
ensure_model_created_in_current_thread(), never lazily in predict(). load_model()
stores path and clears model; inference thread calls ensure_model_created_in_current_thread()
before the predict loop. Pre-warm runs one dummy inference to initialize CUDA kernels.
Thread ownership (Part 4.7): predict() may only be called from the registered inference thread.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from app.yolo_inference.backends.base import AbstractModelBackend


def _create_yolo_model(weights_path: Path) -> Any:
    from ultralytics import YOLO
    return YOLO(str(weights_path))


def _draw_boxes(
    frame: np.ndarray,
    xyxy: np.ndarray,
    confs: np.ndarray,
    class_ids: np.ndarray,
    names: dict[int, str],
) -> np.ndarray:
    out = frame.copy()
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = map(int, xyxy[i])
        if x2 <= x1 or y2 <= y1:
            continue

        cid = int(class_ids[i])
        conf = float(confs[i])
        label = f"{names.get(cid, cid)} {conf:.2f}"

        np.random.seed(cid)
        color = tuple(int(x) for x in np.random.uniform(0, 255, 3))

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out, label, (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
        )

    return out


class PyTorchBackend(AbstractModelBackend):

    def __init__(self) -> None:
        self._weights_path: Optional[Path] = None
        self._model: Any = None
        self._force_cpu: bool = False
        self._ready: bool = False

        self._model_lock = threading.Lock()
        self._inference_thread_id: Optional[int] = None

    def load(self, weights_path: Path) -> None:
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(path)

        with self._model_lock:
            self._weights_path = path
            self._model = None
            self._ready = False
            self._force_cpu = False
            self._inference_thread_id = None

    def ensure_model_created_in_current_thread(self) -> None:
        with self._model_lock:
            if self._model is not None:
                return
            if self._weights_path is None:
                raise RuntimeError("Weights not loaded")

            self._model = _create_yolo_model(self._weights_path)
            self._inference_thread_id = threading.current_thread().ident

        self._prewarm()

        with self._model_lock:
            self._ready = True

    def _prewarm(self) -> None:
        try:
            import torch
            device = "cpu" if self._force_cpu else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

            if device == "cuda":
                dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                with torch.no_grad():
                    self._model.predict(
                        source=dummy,
                        device=device,
                        conf=0.25,
                        iou=0.45,
                        verbose=False,
                        stream=False,
                    )
        except Exception:
            pass

    def _check_thread(self) -> None:
        if self._inference_thread_id is None:
            raise RuntimeError("Model not initialized in inference thread")
        if threading.current_thread().ident != self._inference_thread_id:
            raise RuntimeError("predict() called from wrong thread")

    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.45,
        iou: float = 0.45,
    ) -> Tuple[np.ndarray, List[Any]]:

        if not self._ready:
            return frame, []

        self._check_thread()

        with self._model_lock:
            model = self._model

        device = "cpu" if self._force_cpu else None

        try:
            import torch
            with torch.no_grad():
                results = model.predict(
                    source=frame,
                    conf=conf,
                    iou=iou,
                    device=device,
                    verbose=False,
                    stream=False,
                )
        except RuntimeError:
            if not self._force_cpu:
                self._force_cpu = True
                import torch
                with torch.no_grad():
                    results = model.predict(
                        source=frame,
                        conf=conf,
                        iou=iou,
                        device="cpu",
                        verbose=False,
                        stream=False,
                    )
            else:
                raise

        if not results:
            return frame, []

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return frame, []

        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        class_ids = r.boxes.cls.cpu().numpy()

        names = getattr(r, "names", None) or getattr(model, "names", {})
        if isinstance(names, list):
            names = {i: n for i, n in enumerate(names)}

        annotated = _draw_boxes(frame, xyxy, confs, class_ids, names)

        results_out = [{
            "boxes": xyxy.tolist(),
            "scores": confs.tolist(),
            "class_ids": class_ids.tolist(),
        }]

        return annotated, results_out

    def unload_model(self) -> None:
        with self._model_lock:
            self._model = None
            self._ready = False
            self._inference_thread_id = None

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @property
    def is_loaded(self) -> bool:
        return self._ready

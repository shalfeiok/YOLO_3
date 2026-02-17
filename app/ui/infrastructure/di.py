"""
Simple DI container: resolves services from app.services and app.interfaces.
ThemeManager injected from outside (no global singleton) — Part 4.11.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from app.config import PROJECT_ROOT
from app.interfaces import IDetector, IDatasetConfigBuilder, ITrainer, IWindowCapture
from app.services import (
    DatasetConfigBuilder,
    DetectionService,
    TrainingService,
    WindowCaptureService,
)
from app.yolo_inference.onnx_detector import OnnxDetectionService

if TYPE_CHECKING:
    from app.ui.theme.manager import ThemeManager


class Container:
    """Resolves application services. Single place to swap implementations if needed."""

    def __init__(self) -> None:
        self._trainer: ITrainer | None = None
        self._detector: IDetector | None = None
        self._detector_onnx: IDetector | None = None
        self._window_capture: IWindowCapture | None = None
        self._dataset_builder: IDatasetConfigBuilder | None = None
        self._theme_manager: ThemeManager | None = None

    @property
    def trainer(self) -> ITrainer:
        if self._trainer is None:
            self._trainer = TrainingService()
        return self._trainer

    @property
    def detector(self) -> IDetector:
        if self._detector is None:
            self._detector = DetectionService()
        return self._detector

    @property
    def detector_onnx(self) -> IDetector:
        if self._detector_onnx is None:
            self._detector_onnx = OnnxDetectionService()
        return self._detector_onnx

    @property
    def window_capture(self) -> IWindowCapture:
        if self._window_capture is None:
            self._window_capture = WindowCaptureService()
        return self._window_capture

    @property
    def dataset_config_builder(self) -> IDatasetConfigBuilder:
        if self._dataset_builder is None:
            self._dataset_builder = DatasetConfigBuilder()
        return self._dataset_builder

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def theme_manager(self) -> ThemeManager | None:
        return self._theme_manager

    @theme_manager.setter
    def theme_manager(self, value: ThemeManager | None) -> None:
        self._theme_manager = value

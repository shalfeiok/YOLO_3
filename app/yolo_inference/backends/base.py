"""Abstract model backend for detection inference (Part 4.10). IDetector is unchanged; services delegate here."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np


class AbstractModelBackend(ABC):
    """
    Unified backend interface.

    Contract:
        load() must fully initialize backend (blocking).
        predict() must be safe to call after is_loaded == True.
        is_loaded means: model is fully ready for inference.
    """

    @abstractmethod
    def load(self, weights_path: Path) -> None:
        ...

    @abstractmethod
    def predict(
        self,
        frame: np.ndarray,
        conf: float = 0.45,
        iou: float = 0.45,
    ) -> Tuple[np.ndarray, List[Any]]:
        ...

    @abstractmethod
    def unload_model(self) -> None:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

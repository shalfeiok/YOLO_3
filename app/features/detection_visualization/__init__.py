"""
Визуализация детекции: выбор бэкенда отрисовки (OpenCV, D3DShot+PyTorch, ONNX),
настройки и их сохранение.
"""
from __future__ import annotations

from app.features.detection_visualization.backends import get_backend, list_backends
from app.features.detection_visualization.domain import (
    BACKEND_OPENCV,
    BACKEND_D3DSHOT_PYTORCH,
    BACKEND_ONNX,
    default_visualization_config,
    get_config_section,
    is_onnx_family,
    use_gpu_tensor_for_preview,
    VISUALIZATION_BACKEND_DISPLAY_NAMES,
)
from app.features.detection_visualization.repository import (
    load_visualization_config,
    save_visualization_config,
)
from app.features.detection_visualization.ui import (
    open_visualization_settings_dialog,
    reset_visualization_config_to_default,
)

__all__ = [
    "get_backend",
    "list_backends",
    "BACKEND_OPENCV",
    "BACKEND_D3DSHOT_PYTORCH",
    "BACKEND_ONNX",
    "VISUALIZATION_BACKEND_DISPLAY_NAMES",
    "default_visualization_config",
    "get_config_section",
    "is_onnx_family",
    "use_gpu_tensor_for_preview",
    "load_visualization_config",
    "save_visualization_config",
    "open_visualization_settings_dialog",
    "reset_visualization_config_to_default",
]

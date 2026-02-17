"""
Load/save integrations config (JSON). Export/import full config.
Used by all feature modules and by the Integrations tab.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import INTEGRATIONS_CONFIG_PATH


def default_config() -> dict[str, Any]:
    """Return default integrations config (all sections)."""
    return {
        "albumentations": {
            "enabled": False,
            "use_standard": True,
            "custom_transforms": [],
            "transform_p": 0.5,
        },
        "comet": {
            "enabled": False,
            "api_key": "",
            "project_name": "yolo26-project",
            "max_image_predictions": 100,
            "eval_batch_logging_interval": 1,
            "eval_log_confusion_matrix": True,
            "mode": "online",
        },
        "dvc": {
            "enabled": False,
        },
        "sagemaker": {
            "instance_type": "ml.m5.4xlarge",
            "endpoint_name": "",
            "model_path": "",
            "template_cloned_path": "",
        },
        "kfold": {
            "dataset_path": "",
            "data_yaml_path": "",
            "k_folds": 5,
            "random_state": 20,
            "output_path": "",
            "weights_path": "",
            "train_epochs": 100,
            "train_batch": 16,
            "train_project": "kfold_demo",
        },
        "tuning": {
            "data_yaml": "",
            "model_path": "",
            "epochs": 30,
            "iterations": 300,
            "project": "runs/detect",
            "name": "tune",
        },
        "model_export": {
            "weights_path": "",
            "format": "onnx",
            "output_dir": "",
        },
        "sahi": {
            "model_path": "",
            "source_dir": "",
            "slice_height": 256,
            "slice_width": 256,
            "overlap_height_ratio": 0.2,
            "overlap_width_ratio": 0.2,
        },
        "seg_isolation": {
            "model_path": "",
            "source_path": "",
            "output_dir": "",
            "background": "black",
            "crop": True,
        },
        "model_validation": {
            "data_yaml": "",
            "weights_path": "",
        },
        "ultralytics_solutions": {
            "solution_type": "ObjectCounter",
            "model_path": "",
            "source": "",
            "output_path": "",
            "region_points": "[(20, 400), (1260, 400)]",
            "fps": 30.0,
            "colormap": "COLORMAP_JET",
        },
        "detection_output": {
            "save_path": "",
            "save_frames": False,
        },
    }


def load_config(path: Path | None = None) -> dict[str, Any]:
    """
    Load integrations config from JSON file.
    Returns default config if file missing or invalid.
    """
    p = path or INTEGRATIONS_CONFIG_PATH
    if not p.exists():
        return default_config()
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        # Merge with defaults so new keys appear
        def_dict = default_config()
        for key in def_dict:
            if key in data and isinstance(data[key], dict) and isinstance(def_dict[key], dict):
                for k, v in def_dict[key].items():
                    if k not in data[key]:
                        data[key][k] = v
            elif key not in data:
                data[key] = def_dict[key]
        return data
    except (json.JSONDecodeError, OSError):
        return default_config()


def save_config(config: dict[str, Any], path: Path | None = None) -> None:
    """Save integrations config to JSON file."""
    p = path or INTEGRATIONS_CONFIG_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def export_config_to_file(config: dict[str, Any], export_path: Path) -> None:
    """Export full config to a user-chosen path (e.g. backup)."""
    export_path.parent.mkdir(parents=True, exist_ok=True)
    with open(export_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


def import_config_from_file(import_path: Path) -> dict[str, Any]:
    """
    Import config from file; merge with defaults (so structure is valid).
    Returns merged config (caller may then save_config).
    """
    def_dict = default_config()
    if not import_path.exists():
        return def_dict
    try:
        with open(import_path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return def_dict
    for key in def_dict:
        if key not in data:
            data[key] = def_dict[key]
        elif isinstance(def_dict[key], dict) and isinstance(data.get(key), dict):
            for k, v in def_dict[key].items():
                if k not in data[key]:
                    data[key][k] = v
    return data

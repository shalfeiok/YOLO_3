"""Обучение YOLO в фоновом потоке с прогрессом и выводом в консоль (SOLID: единственная ответственность).

Учитывает конфиг интеграций: Albumentations (augmentations), Comet ML (env).
"""
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, Callable, Optional

from app.console_redirect import (
    redirect_stdout_stderr_to_queue,
    restore_stdout_stderr,
)
from app.device_utils import PYTORCH_NIGHTLY_HINT
from app.exceptions import StopTrainingRequested
from app.interfaces import ITrainer


class TrainingService(ITrainer):
    """Запуск обучения Ultralytics YOLO в отдельном потоке; прогресс через callback, лог — в очередь для консоли UI."""

    def __init__(self) -> None:
        self._stop_requested = False
        self._thread: Optional[Thread] = None

    def train(
        self,
        data_yaml: Path,
        model_name: str,
        epochs: int,
        batch: int,
        imgsz: int,
        device: str,
        patience: int,
        project: Path,
        on_progress: Optional[Callable[[float, str], None]] = None,
        console_queue: Optional[Queue] = None,
        weights_path: Optional[Path] = None,
        workers: int = 0,
        optimizer: str = "",
        advanced_options: Optional[dict] = None,
    ) -> Path:
        """Запускает обучение в фоновом потоке; возвращает путь к best.pt по завершении. Использует конфиг интеграций (Albumentations, Comet)."""
        self._stop_requested = False
        result_holder: list[Path] = []

        def run() -> None:
            # Redirect stdout/stderr so full Ultralytics print() output (epoch progress, metrics) reaches UI console and is parsed for metrics
            old_out, old_err = None, None
            if console_queue is not None:
                old_out, old_err = redirect_stdout_stderr_to_queue(console_queue, also_keep_original=False)

            # Интеграции: Comet ML (env), Albumentations (augmentations) — настройки из вкладок «Интеграции» и «Обучение»
            comet_prev: dict = {}
            augmentations_list: list = []
            try:
                from app.features.integrations_config import load_config
                from app.features.albumentations_integration.domain import AlbumentationsConfig
                from app.features.albumentations_integration.service import get_albumentations_transforms
                from app.features.comet_integration.domain import CometConfig
                from app.features.comet_integration.service import apply_comet_env, restore_comet_env

                config = load_config()
                comet_cfg = CometConfig.from_dict(config.get("comet", {}))
                comet_prev = apply_comet_env(comet_cfg)
                albu_cfg = AlbumentationsConfig.from_dict(config.get("albumentations", {}))
                augmentations_list = get_albumentations_transforms(albu_cfg)
            except Exception:
                pass

            from ultralytics import YOLO

            load_path = str(weights_path) if weights_path and weights_path.exists() else model_name
            model = YOLO(load_path)
            project.mkdir(parents=True, exist_ok=True)

            def on_epoch_end(trainer: Any) -> None:
                if self._stop_requested:
                    raise StopTrainingRequested("Остановка по запросу пользователя")
                if on_progress and getattr(trainer, "epochs", None):
                    total = trainer.epochs
                    current = getattr(trainer, "epoch", 0) + 1
                    on_progress(current / total, f"Epoch {current}/{total}")

            model.add_callback("on_train_epoch_end", on_epoch_end)

            train_device = None  # auto = prefer GPU
            if device and device.strip().lower() == "cpu":
                train_device = "cpu"

            data_path = str(data_yaml)
            train_kw: dict = {
                "data": data_path,
                "epochs": epochs,
                "batch": batch,
                "imgsz": imgsz,
                "device": train_device,
                "patience": patience,
                "project": str(project),
                "exist_ok": True,
                "verbose": True,
                "workers": workers,
            }
            if optimizer and optimizer.strip():
                train_kw["optimizer"] = optimizer.strip()
            # Всегда передаём augmentations: пустой список отключает встроенные albumentations Ultralytics,
            # иначе используются трансформы из настроек «Обучение → Аугментация».
            train_kw["augmentations"] = augmentations_list
            # Расширенные настройки из диалога (cache, lr0, lrf, mosaic, mixup, seed, box, cls, dfl и др.)
            # и из последовательности обучения (plots, val, save_period)
            if advanced_options:
                for k, v in advanced_options.items():
                    if k in (
                        "cache", "amp", "lr0", "lrf", "mosaic", "mixup", "close_mosaic", "seed",
                        "fliplr", "flipud", "box", "cls", "dfl", "degrees", "translate", "scale",
                        "shear", "perspective", "hsv_h", "hsv_s", "hsv_v",
                        "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "weight_decay",
                        "plots", "val", "save_period",
                    ):
                        train_kw[k] = v
            # При cache=True на Windows spawn воркеров приводит к сериализации кэша в память → MemoryError.
            # Загрузка из кэша в одном процессе (workers=0) стабильна и быстра.
            if train_kw.get("cache"):
                train_kw["workers"] = 0
            try:
                try:
                    results = model.train(**train_kw)
                except RuntimeError as e:
                    err_msg = str(e)
                    if "no kernel image is available" in err_msg or "CUDA" in err_msg:
                        if console_queue is not None:
                            console_queue.put(f"[Fallback] GPU не совместим: {err_msg[:200]}")
                            console_queue.put(f"[Fallback] {PYTORCH_NIGHTLY_HINT}")
                            console_queue.put("[Fallback] Продолжаем на CPU…")
                        if on_progress:
                            on_progress(0, "Переход на CPU (GPU не совместим)…")
                        model = YOLO(load_path)
                        model.add_callback("on_train_epoch_end", on_epoch_end)
                        train_kw["device"] = "cpu"
                        results = model.train(**train_kw)
                    else:
                        raise

                if results and hasattr(results, "save_dir"):
                    best = Path(results.save_dir) / "weights" / "best.pt"
                    if best.exists():
                        result_holder.append(best)
                        # ONNX export is NOT done here (Part 2.7): moved to background after
                        # training_finished so the training thread is not blocked.
                if on_progress:
                    on_progress(1.0, "Training finished.")
            except StopTrainingRequested:
                if on_progress:
                    on_progress(-1.0, "Обучение остановлено.")
                if console_queue:
                    console_queue.put("[Остановлено пользователем]")
            except Exception as e:
                if on_progress:
                    on_progress(-1.0, str(e))
                raise
            finally:
                if old_out is not None and old_err is not None:
                    restore_stdout_stderr(old_out, old_err)
                # Восстановить COMET_* env после обучения
                if comet_prev:
                    try:
                        from app.features.comet_integration.service import restore_comet_env
                        restore_comet_env(comet_prev)
                    except Exception:
                        pass

        self._thread = Thread(target=run, daemon=True)
        self._thread.start()
        self._thread.join()
        self._thread = None
        if result_holder:
            return result_holder[0]
        return project / "train" / "weights" / "best.pt"

    def stop(self) -> None:
        self._stop_requested = True

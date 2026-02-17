"""
Training ViewModel: starts/stops training via ITrainer, bridges progress and console to signals.
Does not hold UI; View subscribes to signals and calls start_training/stop_training.
"""
from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer

from app.console_redirect import strip_ansi
from app.training_metrics import parse_metrics_line, parse_progress_line

if TYPE_CHECKING:
    from app.ui.infrastructure.di import Container
    from app.ui.infrastructure.signals import TrainingSignals

CONSOLE_POLL_MS = 80
CONSOLE_BATCH_MAX = 100  # emit up to this many lines per poll to reduce signal traffic


class TrainingViewModel(QObject):
    """Coordinates training: runs trainer in worker thread, polls console queue, emits signals."""

    def __init__(self, container: Container, signals: TrainingSignals) -> None:
        super().__init__()
        self._container = container
        self._signals = signals
        self._training_thread: Thread | None = None
        self._console_queue: Queue | None = None
        self._console_timer = QTimer(self)
        self._console_timer.timeout.connect(self._poll_console)
        self._log_file = None

    def start_training(
        self,
        data_yaml: Path,
        model_name: str,
        epochs: int,
        batch: int,
        imgsz: int,
        device: str,
        patience: int,
        project: Path,
        weights_path: Path | None,
        workers: int,
        optimizer: str,
        log_path: Path | None,
        advanced_options: dict | None = None,
    ) -> None:
        """Start training in background. Progress and console lines are emitted via signals."""
        self._console_queue = Queue()
        if log_path:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_file = open(log_path, "w", encoding="utf-8")
                self._log_file.write("Лог обучения\n")
            except Exception:
                self._log_file = None
        else:
            self._log_file = None

        trainer = self._container.trainer
        signals = self._signals

        def run() -> None:
            try:
                def on_progress(pct: float, msg: str) -> None:
                    signals.progress_updated.emit(pct, msg)

                best = trainer.train(
                    data_yaml=data_yaml,
                    model_name=model_name,
                    epochs=epochs,
                    batch=batch,
                    imgsz=imgsz,
                    device=device,
                    patience=patience,
                    project=project,
                    on_progress=on_progress,
                    console_queue=self._console_queue,
                    weights_path=weights_path,
                    workers=workers,
                    optimizer=optimizer,
                    advanced_options=advanced_options or {},
                )
                self._console_queue.put(None)
                signals.training_finished.emit(best, None)
            except Exception as e:
                self._console_queue.put(None)
                signals.training_finished.emit(None, str(e))
            finally:
                pass

        self._training_thread = Thread(target=run, daemon=True)
        self._training_thread.start()
        self._console_timer.start(CONSOLE_POLL_MS)

    def _poll_console(self) -> None:
        if self._console_queue is None:
            return
        batch: list[str] = []
        try:
            while len(batch) < CONSOLE_BATCH_MAX:
                line = self._console_queue.get_nowait()
                if line is None:
                    self._console_timer.stop()
                    if self._log_file:
                        try:
                            self._log_file.close()
                        except Exception:
                            pass
                        self._log_file = None
                    self._console_queue = None
                    if batch:
                        self._signals.console_lines_batch.emit(batch)
                    return
                batch.append(strip_ansi(line))
                if self._log_file:
                    try:
                        self._log_file.write(line + "\n")
                        self._log_file.flush()
                    except Exception:
                        pass
        except Empty:
            pass
        if batch:
            self._signals.console_lines_batch.emit(batch)

    def stop_training(self) -> None:
        self._container.trainer.stop()

    def parse_metrics_from_line(self, line: str) -> dict | None:
        """Return parsed metrics dict from a console line, or None."""
        return parse_metrics_line(line) or parse_progress_line(line)

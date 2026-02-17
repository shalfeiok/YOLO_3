"""
Training View: parameters, progress, metrics, console. Binds to TrainingViewModel and signals.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui.components.inputs import NoWheelSpinBox

from app.config import (
    DEFAULT_BATCH,
    DEFAULT_DATASET1,
    DEFAULT_EPOCHS,
    DEFAULT_IMGSZ,
    DEFAULT_PATIENCE,
    DEFAULT_WORKERS,
    PROJECT_ROOT,
)
from app.models import MODEL_HINTS, RECOMMENDED_EPOCHS, YOLO_MODEL_CHOICES
from app.services.system_metrics import get_cpu_percent, get_gpu_info, get_memory_info
from app.ui.training.constants import MAX_DATASETS, METRICS_HEADERS_RU, METRICS_TOOLTIP_RU_BASE
from app.ui.training.helpers import scan_trained_weights

from app.ui.components.buttons import PrimaryButton, SecondaryButton
from app.ui.components.cards import Card
from app.ui.components.dialogs import confirm_stop_training
from app.ui.components.log_view import LogView
from app.ui.theme.tokens import Tokens
from app.ui.views.metrics.dashboard import MetricsDashboardWidget
from app.ui.views.training.view_model import TrainingViewModel
from app.ui.views.training.advanced_settings_dialog import AdvancedTrainingSettingsDialog
from app.ui.views.training.sequence_dialog import (
    TrainingSequenceDialog,
    load_sequence_config,
)

if TYPE_CHECKING:
    from app.ui.infrastructure.di import Container
    from app.ui.infrastructure.signals import TrainingSignals

METRICS_UPDATE_MS = 1000


class TrainingView(QWidget):
    """Training tab: datasets, model, params, progress, metrics, console. Uses ViewModel for actions."""

    def __init__(self, container: Container, signals: TrainingSignals) -> None:
        super().__init__()
        self._container = container
        self._signals = signals
        self._vm = TrainingViewModel(container, signals)
        self._current_metrics: dict = {}
        self._metrics_start: dict = {}
        self._training_start_time: float | None = None
        self._epoch_start_time: float | None = None
        self._last_epoch: int | None = None
        self._total_epochs: int | None = None
        self._trained_choices: list[tuple[str, Path]] = []
        self._dataset_rows: list[tuple[QLabel, QLineEdit, QPushButton]] = []
        self._metrics_timer = None
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        t = Tokens
        layout = QVBoxLayout(self)
        layout.setContentsMargins(t.space_lg, t.space_lg, t.space_lg, t.space_lg)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(scroll.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget()
        main_layout = QVBoxLayout(content)
        main_layout.setSpacing(t.space_lg)

        # Datasets
        self._ds_group = QGroupBox("Датасеты")
        self._ds_group.setStyleSheet(self._group_style())
        ds_layout = QVBoxLayout(self._ds_group)
        self._add_dataset_row(ds_layout, 1, str(DEFAULT_DATASET1))
        self._add_ds_btn = SecondaryButton("+ Добавить датасет")
        self._add_ds_btn.setToolTip("Добавить ещё один датасет для объединённого обучения.")
        self._add_ds_btn.clicked.connect(self._on_add_dataset)
        ds_layout.addWidget(self._add_ds_btn)
        main_layout.addWidget(self._ds_group)

        # Model
        self._model_group = QGroupBox("Модель")
        self._model_group.setStyleSheet(self._group_style())
        model_layout = QFormLayout(self._model_group)
        self._model_combo = QComboBox()
        self._model_combo.setMinimumHeight(32)
        self._model_combo.setStyleSheet(self._combo_style())
        self._refresh_model_list()
        self._model_combo.setToolTip("Базовая архитектура модели YOLO (n/s/m/l/x). От неё зависят скорость и точность.")
        self._model_combo.currentTextChanged.connect(self._on_model_changed)
        model_layout.addRow("Модель:", self._model_combo)
        self._model_hint_label = QLabel("")
        self._model_hint_label.setWordWrap(True)
        self._model_hint_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        model_layout.addRow("", self._model_hint_label)
        self._weights_frame = QWidget()
        weights_layout = QHBoxLayout(self._weights_frame)
        weights_layout.setContentsMargins(0, 0, 0, 0)
        self._weights_edit = QLineEdit()
        self._weights_edit.setPlaceholderText("Путь к весам (.pt)")
        self._weights_edit.setToolTip("Путь к файлу весов .pt для дообучения (fine-tuning). Оставьте пустым для обучения с нуля выбранной модели.")
        self._weights_edit.setStyleSheet(self._line_edit_style())
        self._browse_weights_btn = SecondaryButton("Обзор…")
        self._browse_weights_btn.setToolTip("Выбрать файл весов (.pt)")
        self._browse_weights_btn.clicked.connect(self._browse_weights)
        weights_layout.addWidget(self._weights_edit)
        weights_layout.addWidget(self._browse_weights_btn)
        model_layout.addRow("Путь к весам:", self._weights_frame)
        self._weights_frame.hide()
        main_layout.addWidget(self._model_group)

        # Params
        self._params_group = QGroupBox("Параметры обучения")
        self._params_group.setStyleSheet(self._group_style())
        params_layout = QFormLayout(self._params_group)
        self._epochs_spin = NoWheelSpinBox()
        self._epochs_spin.setRange(1, 10000)
        self._epochs_spin.setValue(DEFAULT_EPOCHS)
        self._epochs_spin.setToolTip("Число эпох обучения (1–10000). Больше эпох — дольше обучение, обычно лучше сходимость.")
        self._epochs_spin.setStyleSheet(self._spin_style())
        params_layout.addRow("Эпохи:", self._epochs_spin)
        self._epochs_recommended = QLabel("")
        self._epochs_recommended.setStyleSheet(f"color: {t.text_secondary};")
        params_layout.addRow("", self._epochs_recommended)
        self._batch_spin = NoWheelSpinBox()
        self._batch_spin.setRange(-1, 256)
        self._batch_spin.setValue(DEFAULT_BATCH)
        self._batch_spin.setSpecialValueText("авто")
        self._batch_spin.setToolTip("Размер батча: -1 = авто (рекомендуется), иначе 1–256. Больше батч — быстрее на GPU, но нужно больше видеопамяти.")
        self._batch_spin.setStyleSheet(self._spin_style())
        params_layout.addRow("Batch:", self._batch_spin)
        self._imgsz_spin = NoWheelSpinBox()
        self._imgsz_spin.setRange(64, 2048)
        self._imgsz_spin.setValue(DEFAULT_IMGSZ)
        self._imgsz_spin.setToolTip("Размер стороны входного изображения в пикселях (64–2048). 640 — стандарт для YOLO.")
        self._imgsz_spin.setStyleSheet(self._spin_style())
        params_layout.addRow("Размер изображения:", self._imgsz_spin)
        self._patience_spin = NoWheelSpinBox()
        self._patience_spin.setRange(1, 1000)
        self._patience_spin.setValue(DEFAULT_PATIENCE)
        self._patience_spin.setToolTip("Early stopping: остановить обучение, если метрика не улучшалась столько эпох подряд.")
        self._patience_spin.setStyleSheet(self._spin_style())
        params_layout.addRow("Patience:", self._patience_spin)
        self._workers_spin = NoWheelSpinBox()
        self._workers_spin.setRange(0, 32)
        default_workers = min(32, os.cpu_count() or 8)
        self._workers_spin.setValue(default_workers)
        self._workers_spin.setSpecialValueText("гл. поток")
        self._workers_spin.setToolTip("Число потоков загрузки данных (по умолчанию = число ядер CPU). 0 = только главный поток; больше — быстрее загрузка, но выше нагрузка на CPU/RAM.")
        self._workers_spin.setStyleSheet(self._spin_style())
        params_layout.addRow("Workers:", self._workers_spin)
        self._optimizer_edit = QLineEdit()
        self._optimizer_edit.setPlaceholderText("авто")
        self._optimizer_edit.setStyleSheet(self._line_edit_style())
        self._optimizer_edit.setToolTip("SGD, Adam, AdamW или пусто (авто)")
        params_layout.addRow("Optimizer:", self._optimizer_edit)
        main_layout.addWidget(self._params_group)

        # Project dir
        proj_layout = QHBoxLayout()
        proj_lbl = QLabel("Папка runs:")
        proj_lbl.setToolTip("Каталог, куда сохраняются логи и веса обучения (runs/train/...).")
        proj_layout.addWidget(proj_lbl)
        self._project_edit = QLineEdit()
        self._project_edit.setText(str(PROJECT_ROOT / "runs" / "train"))
        self._project_edit.setToolTip("Путь к папке runs для сохранения результатов обучения.")
        self._project_edit.setStyleSheet(self._line_edit_style())
        proj_layout.addWidget(self._project_edit, 1)
        self._browse_project_btn = SecondaryButton("…")
        self._browse_project_btn.setToolTip("Выбрать папку для runs")
        self._browse_project_btn.clicked.connect(self._browse_project)
        self._delete_runs_btn = SecondaryButton("Удалить старые runs")
        self._delete_runs_btn.setToolTip("Удалить предыдущие запуски обучения в этой папке (освободить место).")
        self._delete_runs_btn.clicked.connect(self._delete_old_runs)
        proj_layout.addWidget(self._browse_project_btn)
        proj_layout.addWidget(self._delete_runs_btn)
        main_layout.addLayout(proj_layout)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 1000)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setStyleSheet(self._progress_style())
        main_layout.addWidget(self._progress_bar)
        self._status_label = QLabel("Готово к обучению.")
        self._status_label.setStyleSheet(f"color: {t.text_secondary};")
        main_layout.addWidget(self._status_label)
        self._stats_label = QLabel("")
        self._stats_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        main_layout.addWidget(self._stats_label)

        # Расширенные настройки и последовательность обучения (над Старт/Стоп)
        self._advanced_options: dict = {}
        self._sequence_order, self._sequence_step_settings = load_sequence_config()
        self._export_onnx_after_training = False
        adv_btn_layout = QHBoxLayout()
        adv_btn_layout.addStretch()
        self._advanced_btn = SecondaryButton("Расширенные настройки обучения")
        self._advanced_btn.setToolTip("Аугментация Albumentations, кэш, lr, mosaic, mixup, seed, веса потерь и др. Пресеты и профили.")
        self._advanced_btn.clicked.connect(self._open_advanced_settings)
        adv_btn_layout.addWidget(self._advanced_btn)
        self._sequence_btn = SecondaryButton("Последовательность обучения")
        self._sequence_btn.setToolTip("Порядок шагов (проверка датасетов, сбор data.yaml, очистка кэша, обучение, экспорт в ONNX) и настройки каждого шага.")
        self._sequence_btn.clicked.connect(self._open_sequence_dialog)
        adv_btn_layout.addWidget(self._sequence_btn)
        adv_btn_layout.addStretch()
        main_layout.addLayout(adv_btn_layout)

        # Buttons
        btn_layout = QHBoxLayout()
        self._start_btn = PrimaryButton("Старт обучения")
        self._start_btn.setToolTip("Запустить обучение модели по выбранным датасетам и параметрам")
        self._start_btn.clicked.connect(self._start_training)
        self._stop_btn = SecondaryButton("Стоп")
        self._stop_btn.setToolTip("Остановить обучение (будет запрошено подтверждение)")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop_clicked)
        btn_layout.addWidget(self._start_btn)
        btn_layout.addWidget(self._stop_btn)
        main_layout.addLayout(btn_layout)

        # Metrics block: заголовки → значения → под полями box/cls/dfl — проценты (крупнее)
        metrics_card = Card(self)
        metrics_card.setToolTip(METRICS_TOOLTIP_RU_BASE)
        metrics_ly = metrics_card.layout()
        title_metrics = QLabel("Показатели обучения")
        title_metrics.setStyleSheet(f"font-weight: bold; color: {t.text_primary}; font-size: 13px;")
        metrics_ly.addWidget(title_metrics)
        grid = QGridLayout()
        self._metric_value_labels: dict[str, QLabel] = {}
        self._metric_pct_labels: dict[str, QLabel] = {}  # box_loss, cls_loss, dfl_loss — под полем
        key_map = ("epoch", "gpu_mem", "box_loss", "cls_loss", "dfl_loss", "instances", "size")
        pct_style = f"color: {t.text_secondary}; font-size: 15px; font-weight: bold;"
        for col, (name, key) in enumerate(zip(METRICS_HEADERS_RU, key_map)):
            lbl = QLabel(name + ":")
            lbl.setStyleSheet(f"color: {t.text_secondary}; font-size: 12px;")
            grid.addWidget(lbl, 0, col)
            val = QLabel("—")
            val.setStyleSheet(f"color: {t.text_primary}; font-family: Consolas; font-size: 12px; min-width: 48px;")
            self._metric_value_labels[key] = val
            grid.addWidget(val, 1, col)
            if key in ("box_loss", "cls_loss", "dfl_loss"):
                pct_lbl = QLabel("")
                pct_lbl.setStyleSheet(pct_style)
                self._metric_pct_labels[key] = pct_lbl
                grid.addWidget(pct_lbl, 2, col)
        metrics_ly.addLayout(grid)
        # CPU / RAM / GPU внутри карточки
        self._sys_metrics_label = QLabel("CPU: —  RAM: —  GPU: —")
        self._sys_metrics_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px; margin-top: 4px;")
        self._sys_metrics_label.setToolTip("Загрузка системы во время обучения.")
        metrics_ly.addWidget(self._sys_metrics_label)
        # Таймеры
        timer_style = f"color: {t.text_secondary}; font-size: 11px;"
        metrics_ly.addWidget(QLabel("Таймеры:"))
        timer_grid = QGridLayout()
        self._timer_elapsed_total = QLabel("—")
        self._timer_elapsed_total.setStyleSheet(timer_style)
        self._timer_elapsed_epoch = QLabel("—")
        self._timer_elapsed_epoch.setStyleSheet(timer_style)
        self._timer_eta_epoch = QLabel("—")
        self._timer_eta_epoch.setStyleSheet(timer_style)
        self._timer_eta_total = QLabel("—")
        self._timer_eta_total.setStyleSheet(timer_style)
        timer_grid.addWidget(QLabel("С старта обучения:"), 0, 0)
        timer_grid.addWidget(self._timer_elapsed_total, 0, 1)
        timer_grid.addWidget(QLabel("С начала эпохи:"), 1, 0)
        timer_grid.addWidget(self._timer_elapsed_epoch, 1, 1)
        timer_grid.addWidget(QLabel("Осталось до конца эпохи:"), 2, 0)
        timer_grid.addWidget(self._timer_eta_epoch, 2, 1)
        timer_grid.addWidget(QLabel("Осталось до конца обучения:"), 3, 0)
        timer_grid.addWidget(self._timer_eta_total, 3, 1)
        for r in range(4):
            lbl = timer_grid.itemAtPosition(r, 0).widget()
            if isinstance(lbl, QLabel):
                lbl.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        metrics_ly.addLayout(timer_grid)
        main_layout.addWidget(metrics_card)

        # Live metrics dashboard (PyQtGraph) — отступы по горизонтали
        metrics_wrap = QWidget()
        metrics_wrap_layout = QHBoxLayout(metrics_wrap)
        metrics_wrap_layout.setContentsMargins(t.space_xl, 0, t.space_xl, 0)
        metrics_wrap_layout.setSpacing(0)
        self._metrics_dashboard = MetricsDashboardWidget(self)
        metrics_wrap_layout.addWidget(self._metrics_dashboard)
        main_layout.addWidget(metrics_wrap)

        # Log (replaces console)
        main_layout.addWidget(QLabel("Лог обучения:"))
        self._log_view = LogView(self)
        self._log_view.setMinimumHeight(200)
        main_layout.addWidget(self._log_view)

        main_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)

        self._on_model_changed(self._model_combo.currentText())
        self._start_metrics_timer()

    def _group_style(self) -> str:
        t = Tokens
        return f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}"

    def _combo_style(self) -> str:
        t = Tokens
        return f"QComboBox {{ background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; border-radius: {t.radius_sm}px; padding: 4px; min-height: 24px; }}"

    def _line_edit_style(self) -> str:
        t = Tokens
        return f"QLineEdit {{ background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; border-radius: {t.radius_sm}px; padding: 6px; }}"

    def _spin_style(self) -> str:
        t = Tokens
        return f"QSpinBox {{ background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; border-radius: {t.radius_sm}px; padding: 4px; min-width: 80px; }}"

    def _progress_style(self) -> str:
        t = Tokens
        return f"QProgressBar {{ border: 1px solid {t.border}; border-radius: {t.radius_sm}px; text-align: center; }} QProgressBar::chunk {{ background: {t.primary}; border-radius: 4px; }}"

    def refresh_theme(self) -> None:
        """Re-apply theme-dependent styles (called when theme changes)."""
        t = Tokens
        self._ds_group.setStyleSheet(self._group_style())
        self._model_group.setStyleSheet(self._group_style())
        self._params_group.setStyleSheet(self._group_style())
        self._model_combo.setStyleSheet(self._combo_style())
        self._model_hint_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        self._weights_edit.setStyleSheet(self._line_edit_style())
        for _lbl, edit, _btn in self._dataset_rows:
            edit.setStyleSheet(self._line_edit_style())
        self._epochs_spin.setStyleSheet(self._spin_style())
        self._epochs_recommended.setStyleSheet(f"color: {t.text_secondary};")
        self._batch_spin.setStyleSheet(self._spin_style())
        self._imgsz_spin.setStyleSheet(self._spin_style())
        self._patience_spin.setStyleSheet(self._spin_style())
        self._workers_spin.setStyleSheet(self._spin_style())
        self._optimizer_edit.setStyleSheet(self._line_edit_style())
        self._project_edit.setStyleSheet(self._line_edit_style())
        self._sys_metrics_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px; margin-top: 4px;")
        timer_style = f"color: {t.text_secondary}; font-size: 11px;"
        for w in (self._timer_elapsed_total, self._timer_elapsed_epoch, self._timer_eta_epoch, self._timer_eta_total):
            w.setStyleSheet(timer_style)
        self._progress_bar.setStyleSheet(self._progress_style())
        self._status_label.setStyleSheet(f"color: {t.text_secondary};")
        self._stats_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        pct_style = f"color: {t.text_secondary}; font-size: 15px; font-weight: bold;"
        for _key, w in self._metric_pct_labels.items():
            w.setStyleSheet(pct_style)
        for _key, w in self._metric_value_labels.items():
            w.setStyleSheet(f"color: {t.text_primary}; font-family: Consolas; font-size: 12px; min-width: 48px;")
        self._metrics_dashboard.refresh_theme()
        if hasattr(self._log_view, "refresh_theme"):
            self._log_view.refresh_theme()

    def _add_dataset_row(self, layout: QVBoxLayout, num: int, initial: str = "") -> None:
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(f"Датасет {num}:")
        lbl.setStyleSheet(f"font-weight: bold; color: {Tokens.text_primary};")
        edit = QLineEdit()
        edit.setText(initial)
        edit.setToolTip("Путь к папке датасета (с data.yaml и подпапками train/valid или train/val).")
        edit.setStyleSheet(self._line_edit_style())
        btn = SecondaryButton("…")
        btn.setToolTip("Выбрать папку датасета")
        idx = len(self._dataset_rows)
        btn.clicked.connect(lambda: self._browse_dataset(idx))
        row_layout.addWidget(lbl)
        row_layout.addWidget(edit, 1)
        row_layout.addWidget(btn)
        layout.insertWidget(layout.count() - 1, row)
        self._dataset_rows.append((lbl, edit, btn))

    def _on_add_dataset(self) -> None:
        if len(self._dataset_rows) >= MAX_DATASETS:
            return
        ds_group = self._add_ds_btn.parent()
        layout = ds_group.layout()
        n = len(self._dataset_rows) + 1
        self._add_dataset_row(layout, n, "")

    def _get_dataset_paths(self) -> list[Path]:
        paths = []
        for _, edit, _ in self._dataset_rows:
            p = edit.text().strip()
            if p and Path(p).is_dir():
                paths.append(Path(p))
        return paths

    def _validate_datasets(self, dataset_paths: list[Path]) -> str | None:
        """Проверка датасетов: папка, data.yaml, train и valid/val. Возвращает строку ошибки или None."""
        for i, base in enumerate(dataset_paths):
            if not base.is_dir():
                return f"Датасет {i + 1}: папка не найдена: {base}"
            if not (base / "data.yaml").exists():
                return f"Датасет {i + 1}: в папке нет data.yaml: {base}"
            if not (base / "train").is_dir():
                return f"Датасет {i + 1}: нет папки train: {base}"
            if not (base / "valid").is_dir() and not (base / "val").is_dir():
                return f"Датасет {i + 1}: нет папки valid или val: {base}"
        return None

    def _browse_dataset(self, index: int) -> None:
        if index < 0 or index >= len(self._dataset_rows):
            return
        _, edit, _ = self._dataset_rows[index]
        path = QFileDialog.getExistingDirectory(self, "Выберите папку датасета", edit.text())
        if path:
            edit.setText(path)

    def _model_values(self) -> list[str]:
        labels = [m.label for m in YOLO_MODEL_CHOICES]
        self._trained_choices = scan_trained_weights(self._container.project_root)
        if self._trained_choices:
            labels.append("—— Дообучение ——")
            labels.extend(t[0] for t in self._trained_choices)
        labels.append("Наша модель (файл…)…")
        return labels

    def _refresh_model_list(self) -> None:
        self._model_combo.clear()
        self._model_combo.addItems(self._model_values())

    def _get_model_id_for_choice(self, choice: str) -> str | None:
        for m in YOLO_MODEL_CHOICES:
            if m.label == choice:
                return m.model_id
        return None

    def _get_recommended_epochs(self, model_id: str) -> tuple[int, int]:
        for suffix in ("n", "s", "m", "l", "x", "c", "e"):
            if model_id.endswith(f"{suffix}.pt"):
                return RECOMMENDED_EPOCHS.get(suffix, (100, 300))
        return (100, 300)

    def _on_model_changed(self, choice: str) -> None:
        if choice == "Наша модель (файл…)…":
            self._weights_frame.show()
            self._model_hint_label.setText("Укажите путь к своим весам (.pt) для дообучения.")
            self._epochs_recommended.setText("")
        else:
            self._weights_frame.hide()
            model_id = self._get_model_id_for_choice(choice)
            if model_id:
                self._model_hint_label.setText(MODEL_HINTS.get(model_id, ""))
                low, high = self._get_recommended_epochs(model_id)
                self._epochs_recommended.setText(f"(рекомендуется {low}–{high})")
            else:
                self._model_hint_label.setText("")
                self._epochs_recommended.setText("")

    def _get_model_id_and_weights(self) -> tuple[str, Path | None]:
        choice = self._model_combo.currentText()
        if choice == "Наша модель (файл…)…":
            p = self._weights_edit.text().strip()
            if p and Path(p).exists():
                return ("", Path(p))
            return (YOLO_MODEL_CHOICES[0].model_id, None)
        for label, path in self._trained_choices:
            if choice == label:
                return ("", path)
        for m in YOLO_MODEL_CHOICES:
            if m.label == choice:
                return (m.model_id, None)
        return (YOLO_MODEL_CHOICES[0].model_id, None)

    def _browse_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выберите веса (.pt)", self._project_edit.text(), "PyTorch (*.pt);;Все файлы (*.*)")
        if path:
            self._weights_edit.setText(path)

    def _browse_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Папка для runs", self._project_edit.text())
        if path:
            self._project_edit.setText(path)

    def _delete_old_runs(self) -> None:
        p = Path(self._project_edit.text().strip())
        if not p.is_dir():
            QMessageBox.critical(self, "Ошибка", "Укажите существующую папку runs.")
            return
        try:
            children = list(p.iterdir())
        except OSError as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось прочитать папку: {e}")
            return
        if not children:
            QMessageBox.information(self, "Удаление", "Папка уже пуста.")
            return
        reply = QMessageBox.question(
            self, "Удалить старые runs?",
            f"Будет удалено содержимое папки:\n{p}\n\nПродолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        errs = []
        for child in children:
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError as e:
                errs.append(f"{child.name}: {e}")
        if errs:
            QMessageBox.critical(self, "Ошибка", "Не удалось удалить:\n" + "\n".join(errs[:5]))
        else:
            QMessageBox.information(self, "Готово", "Содержимое папки runs удалено.")

    def _start_metrics_timer(self) -> None:
        from PySide6.QtCore import QTimer
        self._metrics_timer = QTimer(self)
        self._metrics_timer.timeout.connect(self._tick_system_metrics)
        self._metrics_timer.start(METRICS_UPDATE_MS)

    @staticmethod
    def _format_duration(seconds: float) -> str:
        if seconds < 0 or not (seconds < 1e9):
            return "—"
        s = int(round(seconds))
        if s < 60:
            return f"0:{s:02d}"
        m, s = divmod(s, 60)
        if m < 60:
            return f"{m}:{s:02d}"
        h, m = divmod(m, 60)
        return f"{h}:{m:02d}:{s:02d}"

    def _tick_system_metrics(self) -> None:
        try:
            cpu = get_cpu_percent()
            used_gb, total_gb = get_memory_info()
            ram_s = f"RAM: {used_gb:.1f}/{total_gb:.1f} GB"
            cpu_s = f"CPU: {cpu:.0f}%"
            gpu_info = get_gpu_info()
            if gpu_info:
                gpu_s = f"GPU: {gpu_info['util']:.0f}%"
                if gpu_info.get("temp"):
                    gpu_s += f" {gpu_info['temp']}°C"
                gpu_s += f" ({gpu_info['mem_used_mb']:.0f}/{gpu_info['mem_total_mb']:.0f} MB)"
            else:
                gpu_s = "GPU: —"
            self._sys_metrics_label.setText(f"  {cpu_s}  |  {ram_s}  |  {gpu_s}")
        except KeyboardInterrupt:
            raise
        except Exception:
            self._sys_metrics_label.setText("CPU: —  RAM: —  GPU: —")
        # Таймеры
        if self._training_start_time is None:
            self._timer_elapsed_total.setText("—")
            self._timer_elapsed_epoch.setText("—")
            self._timer_eta_epoch.setText("—")
            self._timer_eta_total.setText("—")
            return
        now = time.time()
        elapsed_total = now - self._training_start_time
        self._timer_elapsed_total.setText(self._format_duration(elapsed_total))
        if self._epoch_start_time is not None:
            elapsed_epoch = now - self._epoch_start_time
            self._timer_elapsed_epoch.setText(self._format_duration(elapsed_epoch))
            m = self._current_metrics
            batch_pct = m.get("batch_pct")
            epoch = m.get("epoch")
            epoch_total = m.get("epoch_total") or self._total_epochs
            if batch_pct is not None and batch_pct > 0:
                eta_epoch_sec = elapsed_epoch * (100 - batch_pct) / batch_pct
                self._timer_eta_epoch.setText(self._format_duration(eta_epoch_sec))
            else:
                self._timer_eta_epoch.setText("—")
            if epoch is not None and epoch_total is not None and epoch_total > 0:
                progress = (epoch - 1) + (batch_pct or 0) / 100.0
                if progress > 0:
                    eta_total_sec = elapsed_total * (epoch_total - progress) / progress
                    self._timer_eta_total.setText(self._format_duration(max(0, eta_total_sec)))
                else:
                    self._timer_eta_total.setText("—")
            else:
                self._timer_eta_total.setText("—")
        else:
            self._timer_elapsed_epoch.setText("—")
            self._timer_eta_epoch.setText("—")
            self._timer_eta_total.setText("—")

    def _connect_signals(self) -> None:
        self._signals.progress_updated.connect(self._on_progress)
        self._signals.console_lines_batch.connect(self._on_console_lines_batch)
        self._signals.training_finished.connect(self._on_training_finished)

    def _on_progress(self, pct: float, msg: str) -> None:
        if pct >= 0:
            self._progress_bar.setValue(int(pct * 1000))
        self._status_label.setText(msg)

    def _on_console_lines_batch(self, lines: list[str]) -> None:
        for line in lines:
            parsed = self._vm.parse_metrics_from_line(line)
            if parsed:
                self._current_metrics.update(parsed)
                self._update_metrics_display()
        if lines:
            self._log_view.append_batch([(line, None) for line in lines])

    def _update_metrics_display(self) -> None:
        m = self._current_metrics
        for key in ("box_loss", "cls_loss", "dfl_loss", "size", "gpu_mem", "instances"):
            v = m.get(key)
            if v is not None and key not in self._metrics_start:
                self._metrics_start[key] = float(v) if isinstance(v, (int, float)) else v
        epoch = m.get("epoch")
        epoch_total = m.get("epoch_total")
        if epoch is not None and epoch != self._last_epoch:
            self._epoch_start_time = time.time()
            self._last_epoch = epoch
        ep_str = f"{epoch}/{epoch_total}" if epoch is not None and epoch_total is not None else "—"
        gpu = m.get("gpu_mem")
        if isinstance(gpu, float):
            gpu_s = f"{gpu:.1f}G"
        elif isinstance(gpu, int):
            gpu_s = f"{gpu}M" if gpu < 1000 else f"{gpu / 1024:.1f}G"
        else:
            gpu_s = "—"
        box = m.get("box_loss")
        cls = m.get("cls_loss")
        dfl = m.get("dfl_loss")
        inst = m.get("instances", "—")
        sz = m.get("size")
        for key, val in [
            ("epoch", ep_str),
            ("gpu_mem", gpu_s),
            ("box_loss", f"{box:.3f}" if isinstance(box, (int, float)) else "—"),
            ("cls_loss", f"{cls:.3f}" if isinstance(cls, (int, float)) else "—"),
            ("dfl_loss", f"{dfl:.3f}" if isinstance(dfl, (int, float)) else "—"),
            ("instances", str(inst)),
            ("size", f"{sz:.1f}" if isinstance(sz, (int, float)) else "—"),
        ]:
            if key in self._metric_value_labels:
                self._metric_value_labels[key].setText(str(val))
        for key, cur in [("box_loss", box), ("cls_loss", cls), ("dfl_loss", dfl)]:
            pct_text = ""
            if isinstance(cur, (int, float)):
                start_val = self._metrics_start.get(key)
                if start_val is not None and start_val != 0:
                    pct = ((cur - start_val) / start_val) * 100
                    sign = "↓" if pct < 0 else "↑"
                    pct_text = f"{sign}{abs(pct):.0f}%"
            if key in self._metric_pct_labels:
                self._metric_pct_labels[key].setText(pct_text)
        batch_pct = m.get("batch_pct")
        stats = f"Эпоха {ep_str}"
        if batch_pct is not None:
            stats += f"  ·  батч {batch_pct}%"
        self._stats_label.setText(stats)
        self._metrics_dashboard.push_metrics(m)

    def _on_training_finished(self, best_path: Path | None, error: str | None) -> None:
        self._training_start_time = None
        self._epoch_start_time = None
        self._current_metrics.clear()
        self._metrics_start.clear()
        self._timer_elapsed_total.setText("—")
        self._timer_elapsed_epoch.setText("—")
        self._timer_eta_epoch.setText("—")
        self._timer_eta_total.setText("—")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        if error:
            self._status_label.setText(f"Ошибка: {error}")
            self._progress_bar.setValue(0)
            QMessageBox.critical(self, "Ошибка обучения", error)
            return
        self._progress_bar.setValue(1000)
        status = f"Обучение завершено. Веса: {best_path}"
        data_yaml = getattr(self, "_last_data_yaml", None)
        project = getattr(self, "_last_project", None)
        if best_path and best_path.exists():
            if getattr(self, "_post_validation_after_training", False) and data_yaml and data_yaml.exists():
                self._status_label.setText("Валидация после обучения…")
                try:
                    from app.features.model_validation.service import run_validation
                    from app.features.model_validation.domain import ModelValidationConfig
                    run_validation(ModelValidationConfig(data_yaml=str(data_yaml), weights_path=str(best_path)))
                    status += "  Валидация выполнена."
                except Exception as e:
                    status += f"  Валидация: {e}"
            if getattr(self, "_predict_valid_after_training", False) and data_yaml and data_yaml.exists():
                self._status_label.setText("Предсказания на valid…")
                try:
                    from ultralytics import YOLO
                    model = YOLO(str(best_path))
                    valid_dir = data_yaml.parent / "valid" if (data_yaml.parent / "valid").is_dir() else data_yaml.parent / "val"
                    if valid_dir.is_dir():
                        model.predict(source=str(valid_dir), save=True)
                        status += "  Предсказания на valid сохранены (runs/detect/predict)."
                    else:
                        status += "  (папка valid не найдена)"
                except Exception as e:
                    status += f"  Predict: {e}"
            if getattr(self, "_export_onnx_after_training", False):
                self._status_label.setText("Экспорт в ONNX…")
                try:
                    from app.features.model_export.service import run_export
                    from app.features.model_export.domain import ModelExportConfig
                    out = run_export(ModelExportConfig(weights_path=str(best_path), format="onnx"))
                    if out:
                        status += f"  ONNX: {out}"
                except Exception as e:
                    status += f"  Ошибка экспорта ONNX: {e}"
        self._status_label.setText(status)
        self._refresh_model_list()

    def _on_stop_clicked(self) -> None:
        confirm_stop_training(self.window(), self._vm.stop_training)

    def _open_advanced_settings(self) -> None:
        dlg = AdvancedTrainingSettingsDialog(self._advanced_options, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._advanced_options = dlg.get_values()

    def _open_sequence_dialog(self) -> None:
        dlg = TrainingSequenceDialog(
            initial_order=self._sequence_order,
            initial_step_settings=self._sequence_step_settings,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._sequence_order, self._sequence_step_settings = dlg.get_sequence()

    def _start_training(self) -> None:
        dataset_paths = self._get_dataset_paths()
        if not dataset_paths:
            QMessageBox.critical(self, "Ошибка", "Укажите хотя бы один датасет (папку с data.yaml и train/valid).")
            return
        project = Path(self._project_edit.text().strip())
        combined_dir = project.parent / "combined_dataset"
        out_yaml = combined_dir / "data.yaml"
        order = list(self._sequence_order)
        step_settings = dict(self._sequence_step_settings)
        def step_enabled(step_id: str) -> bool:
            return step_settings.get(step_id, {}).get("enabled", True)
        self._export_onnx_after_training = step_enabled("export_onnx")
        self._post_validation_after_training = step_enabled("post_validation")
        self._predict_valid_after_training = step_enabled("predict_valid")
        build_yaml_done = False
        for step_id in order:
            if not step_enabled(step_id):
                continue
            if step_id == "validate_datasets":
                err = self._validate_datasets(dataset_paths)
                if err:
                    QMessageBox.critical(self, "Ошибка", err)
                    return
            elif step_id == "build_yaml":
                try:
                    self._container.dataset_config_builder.build_multi(dataset_paths, out_yaml)
                    build_yaml_done = True
                except Exception as e:
                    QMessageBox.critical(self, "Ошибка", f"Не удалось собрать датасет: {e}")
                    return
            elif step_id == "clear_cache":
                for base in dataset_paths:
                    for sub in ("train", "valid", "val"):
                        cache = base / sub / "labels.cache"
                        if cache.exists():
                            try:
                                cache.unlink()
                            except OSError:
                                pass
            elif step_id == "train":
                break
        if not build_yaml_done:
            try:
                self._container.dataset_config_builder.build_multi(dataset_paths, out_yaml)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось собрать датасет: {e}")
                return
        if not step_enabled("train"):
            QMessageBox.information(self, "Последовательность", "Шаг «Обучение» отключён в последовательности. Запуск отменён.")
            return
        out_yaml = out_yaml.resolve()
        model_id, weights_path = self._get_model_id_and_weights()
        if not model_id and not weights_path:
            QMessageBox.critical(self, "Ошибка", "Выберите базовую модель или укажите путь к весам (.pt).")
            return
        epochs = self._epochs_spin.value()
        batch = self._batch_spin.value()
        imgsz = self._imgsz_spin.value()
        patience = self._patience_spin.value()
        workers = self._workers_value()
        optimizer = self._optimizer_value()
        from datetime import datetime
        log_dir = project / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._progress_bar.setValue(0)
        self._current_metrics = {}
        self._metrics_start = {}
        self._training_start_time = time.time()
        self._total_epochs = epochs
        self._epoch_start_time = None
        self._last_epoch = None
        self._metrics_dashboard.clear()
        self._log_view.clear()
        self._log_view.append_line("Запуск обучения…")
        self._log_view.append_line(f"Лог записывается в: {log_path}")
        self._last_data_yaml = out_yaml
        self._last_project = project
        advanced_options = dict(self._advanced_options)
        train_opts = step_settings.get("train", {})
        if train_opts.get("enabled", True):
            advanced_options["plots"] = train_opts.get("plots", True)
            advanced_options["val"] = train_opts.get("val", True)
            advanced_options["save_period"] = train_opts.get("save_period", 0)
        self._vm.start_training(
            data_yaml=out_yaml,
            model_name=model_id or "yolo11n.pt",
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device="",
            patience=patience,
            project=project,
            weights_path=weights_path,
            workers=workers,
            optimizer=optimizer,
            log_path=log_path,
            advanced_options=advanced_options,
        )

    def _workers_value(self) -> int:
        return self._workers_spin.value()

    def _optimizer_value(self) -> str:
        return self._optimizer_edit.text().strip()

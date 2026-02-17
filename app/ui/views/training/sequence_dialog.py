"""
Диалог «Последовательность обучения»: порядок шагов (drag-and-drop) и настройки каждого шага.
Шаги: проверка датасетов, сбор data.yaml, очистка кэша, обучение, валидация, предсказания на valid, экспорт в ONNX.
У каждого шага — чекбокс «Включить», у обучения — графики, валидация во время обучения, период чекпоинтов.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.config import PROJECT_ROOT
from app.ui.components.buttons import SecondaryButton
from app.ui.components.inputs import NoWheelSpinBox
from app.ui.theme.tokens import Tokens

# Идентификаторы шагов и подписи
STEPS: list[tuple[str, str]] = [
    ("validate_datasets", "Проверка датасетов"),
    ("build_yaml", "Сбор data.yaml"),
    ("clear_cache", "Очистка кэша"),
    ("train", "Обучение"),
    ("post_validation", "Валидация после обучения (mAP, метрики)"),
    ("predict_valid", "Предсказания на valid (папка с результатами)"),
    ("export_onnx", "Экспорт в ONNX после обучения"),
]

DEFAULT_ORDER = [s[0] for s in STEPS]
DEFAULT_STEP_SETTINGS: dict[str, dict[str, Any]] = {
    "validate_datasets": {"enabled": True},
    "build_yaml": {"enabled": True},
    "clear_cache": {"enabled": True},
    "train": {"enabled": True, "plots": True, "val": True, "save_period": 0},
    "post_validation": {"enabled": False},
    "predict_valid": {"enabled": False},
    "export_onnx": {"enabled": False},
}


def load_sequence_config() -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Загрузить порядок и настройки шагов из JSON (если есть)."""
    path = PROJECT_ROOT / "training_sequence_config.json"
    if not path.exists():
        return (list(DEFAULT_ORDER), dict(DEFAULT_STEP_SETTINGS))
    try:
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        order = data.get("order", list(DEFAULT_ORDER))
        settings = data.get("step_settings", {})
        # Подмешать дефолты для недостающих шагов и ключей
        for sid, default in DEFAULT_STEP_SETTINGS.items():
            settings.setdefault(sid, {})
            for k, v in default.items():
                settings[sid].setdefault(k, v)
        step_ids = {s[0] for s in STEPS}
        order = [x for x in order if x in step_ids]
        for sid in step_ids:
            if sid not in order:
                order.append(sid)
        return (order, settings)
    except Exception:
        return (list(DEFAULT_ORDER), dict(DEFAULT_STEP_SETTINGS))


def save_sequence_config(order: list[str], step_settings: dict[str, dict[str, Any]]) -> None:
    """Сохранить порядок и настройки в JSON."""
    import json
    path = PROJECT_ROOT / "training_sequence_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"order": order, "step_settings": step_settings}, f, ensure_ascii=False, indent=2)


class TrainingSequenceDialog(QDialog):
    """Окно последовательности обучения: список шагов с drag-and-drop и настройки выбранного шага."""

    def __init__(
        self,
        initial_order: list[str] | None = None,
        initial_step_settings: dict[str, dict[str, Any]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Последовательность обучения")
        self.setMinimumSize(480, 420)
        self._order = list(initial_order) if initial_order else list(DEFAULT_ORDER)
        self._step_settings: dict[str, dict[str, Any]] = dict(DEFAULT_STEP_SETTINGS)
        if initial_step_settings:
            for k, v in initial_step_settings.items():
                self._step_settings.setdefault(k, {}).update(v)

        layout = QVBoxLayout(self)
        layout.setSpacing(Tokens.space_md)
        hint = QLabel("Перетащите элементы для изменения порядка выполнения. Выберите шаг — настройки справа.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {Tokens.text_secondary}; font-size: 11px;")
        layout.addWidget(hint)

        content = QHBoxLayout()
        content.setSpacing(Tokens.space_lg)
        # Список с drag-and-drop
        list_group = QGroupBox("Порядок шагов")
        list_group.setStyleSheet(
            f"QGroupBox {{ font-weight: bold; color: {Tokens.text_primary}; }} "
            f"QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}"
        )
        list_ly = QVBoxLayout(list_group)
        self._list = QListWidget()
        self._list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self._list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._list.setMinimumWidth(220)
        self._list.setStyleSheet(
            f"background: {Tokens.surface}; color: {Tokens.text_primary}; border: 1px solid {Tokens.border}; "
            f"border-radius: {Tokens.radius_sm}px; padding: 4px; font-size: 12px;"
        )
        self._list.currentItemChanged.connect(self._on_step_selected)
        list_ly.addWidget(self._list)
        content.addWidget(list_group)

        # Панель настроек выбранного шага: общий «Включить шаг» + стек опций
        settings_group = QGroupBox("Настройки шага")
        settings_group.setStyleSheet(list_group.styleSheet())
        settings_ly = QVBoxLayout(settings_group)
        self._enabled_cb = QCheckBox("Включить этот шаг", self)
        self._enabled_cb.setStyleSheet(f"color: {Tokens.text_primary}; font-weight: bold;")
        self._enabled_cb.setToolTip("Если выключено, шаг пропускается при запуске обучения.")
        self._enabled_cb.toggled.connect(self._on_enabled_toggled)
        settings_ly.addWidget(self._enabled_cb)
        self._current_step_id: str | None = None
        self._stack = QStackedWidget(self)
        self._step_to_index: dict[str, int] = {}
        # Страница без доп. опций
        no_settings_page = QWidget(self)
        no_ly = QVBoxLayout(no_settings_page)
        no_lbl = QLabel("Дополнительных опций нет.", self)
        no_lbl.setStyleSheet(f"color: {Tokens.text_secondary}; font-style: italic;")
        no_ly.addWidget(no_lbl)
        no_ly.addStretch()
        idx_none = self._stack.addWidget(no_settings_page)
        self._step_to_index["_none"] = idx_none
        for step_id, _ in STEPS:
            if step_id == "clear_cache":
                page = QWidget(self)
                ly = QVBoxLayout(page)
                lbl = QLabel("При включении шага перед обучением удаляются файлы labels.cache в train/valid.", self)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {Tokens.text_secondary}; font-size: 11px;")
                ly.addWidget(lbl)
                ly.addStretch()
                self._step_to_index["clear_cache"] = self._stack.addWidget(page)
            elif step_id == "train":
                page = QWidget(self)
                ly = QVBoxLayout(page)
                self._train_plots_cb = QCheckBox("Сохранять графики обучения (кривые потерь, метрики)", self)
                self._train_plots_cb.setChecked(self._step_settings.get("train", {}).get("plots", True))
                self._train_plots_cb.setToolTip("Сохранять в папку train графики и результаты эпох.")
                self._train_plots_cb.setStyleSheet(f"color: {Tokens.text_primary};")
                self._train_plots_cb.toggled.connect(lambda v: self._step_settings.setdefault("train", {}).__setitem__("plots", v))
                ly.addWidget(self._train_plots_cb)
                self._train_val_cb = QCheckBox("Валидация во время обучения (после каждой эпохи)", self)
                self._train_val_cb.setChecked(self._step_settings.get("train", {}).get("val", True))
                self._train_val_cb.setStyleSheet(f"color: {Tokens.text_primary};")
                self._train_val_cb.toggled.connect(lambda v: self._step_settings.setdefault("train", {}).__setitem__("val", v))
                ly.addWidget(self._train_val_cb)
                chk_ly = QHBoxLayout()
                chk_ly.addWidget(QLabel("Период чекпоинтов (эпох):", self))
                self._train_save_period_spin = NoWheelSpinBox(self)
                self._train_save_period_spin.setRange(0, 100)
                self._train_save_period_spin.setValue(self._step_settings.get("train", {}).get("save_period", 0))
                self._train_save_period_spin.setSpecialValueText("только best и last")
                self._train_save_period_spin.setToolTip("0 = сохранять только best.pt и last.pt; 1+ = дополнительно каждые N эпох.")
                self._train_save_period_spin.setStyleSheet(f"color: {Tokens.text_primary};")
                self._train_save_period_spin.valueChanged.connect(lambda v: self._step_settings.setdefault("train", {}).__setitem__("save_period", v))
                chk_ly.addWidget(self._train_save_period_spin)
                chk_ly.addStretch()
                ly.addLayout(chk_ly)
                ly.addStretch()
                self._step_to_index["train"] = self._stack.addWidget(page)
            elif step_id == "export_onnx":
                page = QWidget(self)
                ly = QVBoxLayout(page)
                lbl = QLabel("При включении после обучения best.pt экспортируется в ONNX в ту же папку.", self)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {Tokens.text_secondary}; font-size: 11px;")
                ly.addWidget(lbl)
                ly.addStretch()
                self._step_to_index["export_onnx"] = self._stack.addWidget(page)
            elif step_id == "post_validation":
                page = QWidget(self)
                ly = QVBoxLayout(page)
                lbl = QLabel("Запуск model.val() после обучения: mAP@.5, mAP@.5:.95, точность, полнота.", self)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {Tokens.text_secondary}; font-size: 11px;")
                ly.addWidget(lbl)
                ly.addStretch()
                self._step_to_index["post_validation"] = self._stack.addWidget(page)
            elif step_id == "predict_valid":
                page = QWidget(self)
                ly = QVBoxLayout(page)
                lbl = QLabel("Запуск предсказаний на valid и сохранение результатов в папку (save=True).", self)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: {Tokens.text_secondary}; font-size: 11px;")
                ly.addWidget(lbl)
                ly.addStretch()
                self._step_to_index["predict_valid"] = self._stack.addWidget(page)
            else:
                self._step_to_index[step_id] = idx_none
        settings_ly.addWidget(self._stack)
        content.addWidget(settings_group, 1)
        layout.addLayout(content)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        reset_btn = SecondaryButton("Сбросить порядок")
        reset_btn.clicked.connect(self._reset_order)
        buttons.addButton(reset_btn, QDialogButtonBox.ButtonRole.ResetRole)
        layout.addWidget(buttons)

        self._fill_list()
        self._list.setCurrentRow(0)
        self._on_step_selected()  # показать страницу для первого шага

    def _fill_list(self) -> None:
        step_by_id = {s[0]: s[1] for s in STEPS}
        self._list.clear()
        for step_id in self._order:
            if step_id not in step_by_id:
                continue
            item = QListWidgetItem(step_by_id[step_id])
            item.setData(Qt.ItemDataRole.UserRole, step_id)
            self._list.addItem(item)

    def _on_enabled_toggled(self, checked: bool) -> None:
        if self._current_step_id:
            self._step_settings.setdefault(self._current_step_id, {})["enabled"] = checked

    def _on_step_selected(self) -> None:
        row = self._list.currentRow()
        if row < 0:
            return
        item = self._list.item(row)
        step_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not step_id:
            return
        if self._current_step_id:
            self._step_settings.setdefault(self._current_step_id, {})["enabled"] = self._enabled_cb.isChecked()
        self._current_step_id = step_id
        self._enabled_cb.setChecked(self._step_settings.get(step_id, {}).get("enabled", True))
        self._enabled_cb.setVisible(True)
        idx = self._step_to_index.get(step_id, self._step_to_index["_none"])
        self._stack.setCurrentIndex(idx)

    def _reset_order(self) -> None:
        self._order = list(DEFAULT_ORDER)
        self._fill_list()

    def _sync_settings_from_widgets(self) -> None:
        if self._current_step_id:
            self._step_settings.setdefault(self._current_step_id, {})["enabled"] = self._enabled_cb.isChecked()
        self._step_settings.setdefault("train", {})["plots"] = self._train_plots_cb.isChecked()
        self._step_settings.setdefault("train", {})["val"] = self._train_val_cb.isChecked()
        self._step_settings.setdefault("train", {})["save_period"] = self._train_save_period_spin.value()

    def get_sequence(self) -> tuple[list[str], dict[str, dict[str, Any]]]:
        """Вернуть текущий порядок шагов и настройки шагов."""
        self._sync_settings_from_widgets()
        order = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            step_id = item.data(Qt.ItemDataRole.UserRole)
            if step_id:
                order.append(step_id)
        return (order, dict(self._step_settings))

    def accept(self) -> None:
        self._sync_settings_from_widgets()
        order, _ = self.get_sequence()
        save_sequence_config(order, self._step_settings)
        super().accept()

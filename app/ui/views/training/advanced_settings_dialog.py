"""
Диалог «Расширенные настройки обучения»: cache, lr, mosaic, mixup, seed, веса потерь и др.
Сохранение/загрузка профилей, стандартный профиль по умолчанию.
"""
from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.config import PROJECT_ROOT
from app.ui.components.buttons import PrimaryButton, SecondaryButton
from app.ui.components.inputs import NoWheelSpinBox
from app.ui.theme.tokens import Tokens

PROFILES_PATH = PROJECT_ROOT / "training_advanced_profiles.json"

# Значения по умолчанию (стандартный профиль Ultralytics)
DEFAULTS: dict[str, Any] = {
    "cache": False,
    "amp": True,
    "lr0": 0.01,
    "lrf": 0.01,
    "mosaic": 1.0,
    "mixup": 0.0,
    "close_mosaic": 10,
    "seed": 0,
    "fliplr": 0.5,
    "flipud": 0.0,
    "box": 7.5,
    "cls": 0.5,
    "dfl": 1.5,
    "degrees": 0.0,
    "translate": 0.1,
    "scale": 0.5,
    "shear": 0.0,
    "perspective": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.1,
    "weight_decay": 0.0005,
}


def _merge_preset(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Скопировать base и перезаписать ключами из overrides."""
    out = dict(base)
    for k, v in overrides.items():
        if k in out:
            out[k] = v
    return out


# Встроенные пресеты «на все случаи жизни»
PRESETS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "Стандартный",
        "Рекомендуемые настройки Ultralytics по умолчанию.",
        DEFAULTS,
    ),
    (
        "Быстрое обучение",
        "Кэш в RAM, полная аугментация. Быстрее эпохи при достаточной памяти.",
        _merge_preset(DEFAULTS, {"cache": True, "mosaic": 1.0, "mixup": 0.0}),
    ),
    (
        "Максимальное качество",
        "Меньше lr, больше mixup и аугментации. Для финального обучения на большом датасете.",
        _merge_preset(DEFAULTS, {
            "lr0": 0.001,
            "lrf": 0.01,
            "mosaic": 1.0,
            "mixup": 0.15,
            "close_mosaic": 5,
            "degrees": 10.0,
            "translate": 0.15,
            "scale": 0.5,
            "hsv_h": 0.02,
            "hsv_s": 0.8,
            "hsv_v": 0.4,
        }),
    ),
    (
        "Экономия памяти",
        "Без кэша, ослабленный mosaic. Для слабого GPU или большого разрешения.",
        _merge_preset(DEFAULTS, {"cache": False, "mosaic": 0.5, "mixup": 0.0, "close_mosaic": 5}),
    ),
    (
        "Воспроизводимость",
        "Фиксированный seed для повторяемых экспериментов.",
        _merge_preset(DEFAULTS, {"seed": 42}),
    ),
    (
        "Сильная аугментация",
        "Максимум геометрии и цветов. Для разнообразия данных и регуляризации.",
        _merge_preset(DEFAULTS, {
            "mosaic": 1.0,
            "mixup": 0.2,
            "degrees": 15.0,
            "translate": 0.2,
            "scale": 0.5,
            "fliplr": 0.5,
            "flipud": 0.1,
            "hsv_h": 0.025,
            "hsv_s": 0.8,
            "hsv_v": 0.45,
        }),
    ),
    (
        "Слабая аугментация",
        "Минимум трансформаций. Маленький датасет или предобученные веса.",
        _merge_preset(DEFAULTS, {
            "mosaic": 0.3,
            "mixup": 0.0,
            "degrees": 0.0,
            "translate": 0.05,
            "scale": 0.3,
            "hsv_h": 0.01,
            "hsv_s": 0.5,
            "hsv_v": 0.3,
        }),
    ),
    (
        "Fine-tuning",
        "Низкий lr, слабая аугментация. Дообучение готовой модели на своих данных.",
        _merge_preset(DEFAULTS, {
            "lr0": 0.001,
            "lrf": 0.01,
            "mosaic": 0.2,
            "mixup": 0.0,
            "close_mosaic": 15,
            "degrees": 0.0,
            "translate": 0.05,
            "scale": 0.3,
        }),
    ),
    (
        "Отладка / быстрый прогон",
        "Почти без аугментации. Проверка пайплайна и быстрая переобучение на малых эпохах.",
        _merge_preset(DEFAULTS, {
            "cache": False,
            "mosaic": 0.0,
            "mixup": 0.0,
            "close_mosaic": 0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.2,
            "fliplr": 0.5,
            "flipud": 0.0,
        }),
    ),
    (
        "Большой датасет",
        "Кэш, сильная аугментация. Когда данных много и нужна регуляризация.",
        _merge_preset(DEFAULTS, {
            "cache": True,
            "mosaic": 1.0,
            "mixup": 0.1,
            "degrees": 10.0,
            "translate": 0.15,
            "hsv_s": 0.8,
            "hsv_v": 0.4,
        }),
    ),
    (
        "Мелкие объекты",
        "Mosaic и масштаб для лучшего обнаружения мелких целей.",
        _merge_preset(DEFAULTS, {
            "mosaic": 1.0,
            "mixup": 0.1,
            "scale": 0.6,
            "translate": 0.15,
            "close_mosaic": 5,
        }),
    ),
]


def _edit_style() -> str:
    t = Tokens
    return (
        f"background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; "
        f"border-radius: {t.radius_sm}px; padding: 4px; min-width: 80px;"
    )


def load_profiles() -> dict[str, dict[str, Any]]:
    """Загрузить словарь профилей из JSON."""
    if not PROFILES_PATH.exists():
        return {}
    try:
        with open(PROFILES_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("profiles", {})
    except Exception:
        return {}


def save_profiles(profiles: dict[str, dict[str, Any]], last_used: str | None = None) -> None:
    """Сохранить профили в JSON."""
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PROFILES_PATH, "w", encoding="utf-8") as f:
        json.dump({"profiles": profiles, "last_used": last_used}, f, ensure_ascii=False, indent=2)


def get_last_used_profile_name() -> str | None:
    """Имя последнего использованного профиля."""
    if not PROFILES_PATH.exists():
        return None
    try:
        with open(PROFILES_PATH, encoding="utf-8") as f:
            return json.load(f).get("last_used")
    except Exception:
        return None


class AdvancedTrainingSettingsDialog(QDialog):
    """Окно расширенных настроек с профилями."""

    def __init__(self, initial: dict[str, Any] | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Расширенные настройки обучения")
        self.setMinimumSize(520, 620)
        self._values: dict[str, Any] = dict(DEFAULTS)
        if initial:
            for k, v in initial.items():
                if k in self._values:
                    self._values[k] = v
        self._widgets: dict[str, QWidget] = {}
        self._build_ui()
        self._load_profiles_combo()
        last = get_last_used_profile_name()
        if last and last in load_profiles():
            self._profile_combo.setCurrentText(last)  # _on_profile_selected применит профиль

    def _build_ui(self) -> None:
        t = Tokens
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(scroll.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget()
        form = QVBoxLayout(content)

        # Пресеты (быстрый выбор сценария)
        grp_preset = QGroupBox("Пресеты")
        grp_preset.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        preset_ly = QVBoxLayout(grp_preset)
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Сценарий:"))
        self._preset_combo = QComboBox()
        self._preset_combo.blockSignals(True)
        for name, _desc, _data in PRESETS:
            self._preset_combo.addItem(name)
        self._preset_combo.setCurrentIndex(0)
        self._preset_combo.blockSignals(False)
        self._preset_combo.setStyleSheet(_edit_style())
        self._preset_combo.setToolTip("Выберите готовый набор настроек под типичную задачу.")
        self._preset_combo.currentIndexChanged.connect(self._on_preset_selected)
        preset_row.addWidget(self._preset_combo, 1)
        preset_ly.addLayout(preset_row)
        self._preset_desc = QLabel("")
        self._preset_desc.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        self._preset_desc.setWordWrap(True)
        preset_ly.addWidget(self._preset_desc)
        form.addWidget(grp_preset)
        self._update_preset_description()

        # Профили
        grp_pro = QGroupBox("Профиль")
        grp_pro.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        pro_ly = QHBoxLayout(grp_pro)
        pro_ly.addWidget(QLabel("Профиль:"))
        self._profile_combo = QComboBox()
        self._profile_combo.setEditable(False)
        self._profile_combo.setStyleSheet(_edit_style())
        self._profile_combo.setToolTip("Выберите сохранённый профиль или «Стандартный» для значений по умолчанию.")
        self._profile_combo.currentTextChanged.connect(self._on_profile_selected)
        pro_ly.addWidget(self._profile_combo, 1)
        btn_std = SecondaryButton("Стандартный")
        btn_std.setToolTip("Сбросить все параметры к значениям по умолчанию Ultralytics.")
        btn_std.clicked.connect(self._load_default_profile)
        pro_ly.addWidget(btn_std)
        btn_save = SecondaryButton("Сохранить как…")
        btn_save.setToolTip("Сохранить текущие настройки под новым именем профиля.")
        btn_save.clicked.connect(self._save_profile_as)
        pro_ly.addWidget(btn_save)
        form.addWidget(grp_pro)

        # Аугментация Albumentations (конфиг интеграций; сохраняется при OK)
        grp_alb = QGroupBox("Аугментация (Albumentations)")
        grp_alb.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_alb.setToolTip("Случайные трансформы изображений во время обучения (Blur, CLAHE и др.). Сохраняется в конфиг интеграций.")
        alb_ly = QVBoxLayout(grp_alb)
        self._alb_enabled_cb = QCheckBox("Включить Albumentations во время обучения")
        self._alb_enabled_cb.setToolTip("Применять аугментацию к каждому батчу при обучении.")
        alb_ly.addWidget(self._alb_enabled_cb)
        alb_row1 = QHBoxLayout()
        alb_row1.addWidget(QLabel("Режим:"))
        self._alb_mode_combo = QComboBox()
        self._alb_mode_combo.addItems(["Стандартные трансформы", "Кастомные трансформы"])
        self._alb_mode_combo.setStyleSheet(_edit_style())
        self._alb_mode_combo.setToolTip("Стандартные — встроенный набор; кастомные — свой список.")
        alb_row1.addWidget(self._alb_mode_combo, 1)
        alb_ly.addLayout(alb_row1)
        alb_row2 = QHBoxLayout()
        alb_row2.addWidget(QLabel("Вероятность (p), %:"))
        self._alb_p_spin = NoWheelSpinBox()
        self._alb_p_spin.setRange(0, 100)
        self._alb_p_spin.setValue(50)
        self._alb_p_spin.setStyleSheet(_edit_style())
        self._alb_p_spin.setToolTip("Вероятность применения аугментации к изображению (0–100%).")
        alb_row2.addWidget(self._alb_p_spin)
        alb_ly.addLayout(alb_row2)
        self._alb_edit_btn = SecondaryButton("Редактировать кастомные трансформы")
        self._alb_edit_btn.setToolTip("Добавить/удалить трансформы в режиме «Кастомные трансформы».")
        self._alb_edit_btn.clicked.connect(self._open_albumentations_transforms_editor)
        alb_ly.addWidget(self._alb_edit_btn)
        alb_btn_row = QHBoxLayout()
        alb_doc_btn = SecondaryButton("Подробнее")
        alb_doc_btn.setToolTip("Документация Ultralytics по Albumentations.")
        alb_doc_btn.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/integrations/albumentations/"))
        alb_reset_btn = SecondaryButton("Сбросить по умолчанию")
        alb_reset_btn.setToolTip("Включить «Стандартные», p=50%, отключить аугментацию.")
        alb_reset_btn.clicked.connect(self._reset_albumentations_default)
        alb_btn_row.addWidget(alb_doc_btn)
        alb_btn_row.addWidget(alb_reset_btn)
        alb_btn_row.addStretch()
        alb_ly.addLayout(alb_btn_row)
        form.addWidget(grp_alb)
        self._load_albumentations_into_form()

        # Кэш и AMP
        grp_perf = QGroupBox("Производительность и память")
        grp_perf.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        perf_ly = QFormLayout(grp_perf)
        self._cache_cb = QCheckBox("Кэшировать датасет в RAM")
        self._cache_cb.setChecked(self._values["cache"])
        self._cache_cb.setToolTip("Загрузить все изображения в оперативную память. Ускоряет эпохи, но требует много RAM.")
        self._widgets["cache"] = self._cache_cb
        perf_ly.addRow(self._cache_cb)
        self._amp_cb = QCheckBox("Смешанная точность (AMP)")
        self._amp_cb.setChecked(self._values["amp"])
        self._amp_cb.setToolTip("Использовать автоматическую смешанную точность (FP16) на GPU. Обычно оставлять включённым.")
        self._widgets["amp"] = self._amp_cb
        perf_ly.addRow(self._amp_cb)
        form.addWidget(grp_perf)

        # Learning rate
        grp_lr = QGroupBox("Learning rate")
        grp_lr.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        lr_ly = QFormLayout(grp_lr)
        self._lr0 = QDoubleSpinBox()
        self._lr0.setRange(0.00001, 1.0)
        self._lr0.setDecimals(5)
        self._lr0.setSingleStep(0.001)
        self._lr0.setValue(self._values["lr0"])
        self._lr0.setStyleSheet(_edit_style())
        self._lr0.setToolTip("Начальный learning rate. При optimizer=auto может игнорироваться (подбор авто).")
        self._widgets["lr0"] = self._lr0
        lr_ly.addRow("Начальный (lr0):", self._lr0)
        self._lrf = QDoubleSpinBox()
        self._lrf.setRange(0.0001, 1.0)
        self._lrf.setDecimals(4)
        self._lrf.setValue(self._values["lrf"])
        self._lrf.setStyleSheet(_edit_style())
        self._lrf.setToolTip("Финальный lr = lr0 * lrf (затухание к концу обучения).")
        self._widgets["lrf"] = self._lrf
        lr_ly.addRow("Финальный множитель (lrf):", self._lrf)
        form.addWidget(grp_lr)

        # Аугментация YOLO
        grp_aug = QGroupBox("Встроенная аугментация YOLO")
        grp_aug.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        aug_ly = QFormLayout(grp_aug)
        self._mosaic = QDoubleSpinBox()
        self._mosaic.setRange(0.0, 1.0)
        self._mosaic.setDecimals(2)
        self._mosaic.setSingleStep(0.1)
        self._mosaic.setValue(self._values["mosaic"])
        self._mosaic.setStyleSheet(_edit_style())
        self._mosaic.setToolTip("Вероятность mosaic (склейка 4 изображений). 0 — отключить.")
        self._widgets["mosaic"] = self._mosaic
        aug_ly.addRow("Mosaic (0–1):", self._mosaic)
        self._mixup = QDoubleSpinBox()
        self._mixup.setRange(0.0, 1.0)
        self._mixup.setDecimals(2)
        self._mixup.setValue(self._values["mixup"])
        self._mixup.setStyleSheet(_edit_style())
        self._mixup.setToolTip("Вероятность mixup (смешивание двух изображений).")
        self._widgets["mixup"] = self._mixup
        aug_ly.addRow("MixUp (0–1):", self._mixup)
        self._close_mosaic = NoWheelSpinBox()
        self._close_mosaic.setRange(0, 1000)
        self._close_mosaic.setValue(self._values["close_mosaic"])
        self._close_mosaic.setStyleSheet(_edit_style())
        self._close_mosaic.setToolTip("За сколько эпох до конца отключить mosaic (стабилизация в конце).")
        self._widgets["close_mosaic"] = self._close_mosaic
        aug_ly.addRow("Отключить mosaic за (эпох):", self._close_mosaic)
        self._fliplr = QDoubleSpinBox()
        self._fliplr.setRange(0.0, 1.0)
        self._fliplr.setDecimals(2)
        self._fliplr.setValue(self._values["fliplr"])
        self._fliplr.setStyleSheet(_edit_style())
        self._fliplr.setToolTip("Вероятность горизонтального отражения.")
        self._widgets["fliplr"] = self._fliplr
        aug_ly.addRow("Гориз. отражение (fliplr):", self._fliplr)
        self._flipud = QDoubleSpinBox()
        self._flipud.setRange(0.0, 1.0)
        self._flipud.setDecimals(2)
        self._flipud.setValue(self._values["flipud"])
        self._flipud.setStyleSheet(_edit_style())
        self._flipud.setToolTip("Вероятность вертикального отражения.")
        self._widgets["flipud"] = self._flipud
        aug_ly.addRow("Верт. отражение (flipud):", self._flipud)
        form.addWidget(grp_aug)

        # Воспроизводимость
        grp_seed = QGroupBox("Воспроизводимость")
        grp_seed.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        seed_ly = QFormLayout(grp_seed)
        self._seed = NoWheelSpinBox()
        self._seed.setRange(0, 2**31 - 1)
        self._seed.setValue(self._values["seed"])
        self._seed.setStyleSheet(_edit_style())
        self._seed.setToolTip("Seed для генератора случайных чисел. 0 — случайный seed при каждом запуске.")
        self._widgets["seed"] = self._seed
        seed_ly.addRow("Seed (0 = случайный):", self._seed)
        form.addWidget(grp_seed)

        # Веса потерь
        grp_loss = QGroupBox("Веса потерь (advanced)")
        grp_loss.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        loss_ly = QFormLayout(grp_loss)
        self._box = QDoubleSpinBox()
        self._box.setRange(0.1, 20.0)
        self._box.setDecimals(2)
        self._box.setValue(self._values["box"])
        self._box.setStyleSheet(_edit_style())
        self._box.setToolTip("Вес потери bbox (локализация).")
        self._widgets["box"] = self._box
        loss_ly.addRow("box:", self._box)
        self._cls = QDoubleSpinBox()
        self._cls.setRange(0.1, 20.0)
        self._cls.setDecimals(2)
        self._cls.setValue(self._values["cls"])
        self._cls.setStyleSheet(_edit_style())
        self._cls.setToolTip("Вес потери классификации.")
        self._widgets["cls"] = self._cls
        loss_ly.addRow("cls:", self._cls)
        self._dfl = QDoubleSpinBox()
        self._dfl.setRange(0.1, 20.0)
        self._dfl.setDecimals(2)
        self._dfl.setValue(self._values["dfl"])
        self._dfl.setStyleSheet(_edit_style())
        self._dfl.setToolTip("Вес DFL (Distribution Focal Loss).")
        self._widgets["dfl"] = self._dfl
        loss_ly.addRow("dfl:", self._dfl)
        form.addWidget(grp_loss)

        # Геометрия и цвет (свёрнуто)
        grp_geom = QGroupBox("Геометрия и цвет (HSV)")
        grp_geom.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        geom_ly = QFormLayout(grp_geom)
        self._degrees = QDoubleSpinBox()
        self._degrees.setRange(0.0, 360.0)
        self._degrees.setValue(self._values["degrees"])
        self._degrees.setStyleSheet(_edit_style())
        self._degrees.setToolTip("Диапазон поворота изображения (градусы).")
        self._widgets["degrees"] = self._degrees
        geom_ly.addRow("Поворот (degrees):", self._degrees)
        self._translate = QDoubleSpinBox()
        self._translate.setRange(0.0, 1.0)
        self._translate.setDecimals(2)
        self._translate.setValue(self._values["translate"])
        self._translate.setStyleSheet(_edit_style())
        self._translate.setToolTip("Сдвиг (доля от размера).")
        self._widgets["translate"] = self._translate
        geom_ly.addRow("Сдвиг (translate):", self._translate)
        self._scale = QDoubleSpinBox()
        self._scale.setRange(0.0, 1.0)
        self._scale.setDecimals(2)
        self._scale.setValue(self._values["scale"])
        self._scale.setStyleSheet(_edit_style())
        self._scale.setToolTip("Масштаб (доля).")
        self._widgets["scale"] = self._scale
        geom_ly.addRow("Масштаб (scale):", self._scale)
        self._hsv_h = QDoubleSpinBox()
        self._hsv_h.setRange(0.0, 1.0)
        self._hsv_h.setDecimals(3)
        self._hsv_h.setValue(self._values["hsv_h"])
        self._hsv_h.setStyleSheet(_edit_style())
        self._hsv_h.setToolTip("Оттенок HSV.")
        self._widgets["hsv_h"] = self._hsv_h
        geom_ly.addRow("HSV Hue:", self._hsv_h)
        self._hsv_s = QDoubleSpinBox()
        self._hsv_s.setRange(0.0, 1.0)
        self._hsv_s.setDecimals(2)
        self._hsv_s.setValue(self._values["hsv_s"])
        self._hsv_s.setStyleSheet(_edit_style())
        self._hsv_s.setToolTip("Насыщенность HSV.")
        self._widgets["hsv_s"] = self._hsv_s
        geom_ly.addRow("HSV Sat:", self._hsv_s)
        self._hsv_v = QDoubleSpinBox()
        self._hsv_v.setRange(0.0, 1.0)
        self._hsv_v.setDecimals(2)
        self._hsv_v.setValue(self._values["hsv_v"])
        self._hsv_v.setStyleSheet(_edit_style())
        self._hsv_v.setToolTip("Яркость HSV.")
        self._widgets["hsv_v"] = self._hsv_v
        geom_ly.addRow("HSV Val:", self._hsv_v)
        form.addWidget(grp_geom)

        scroll.setWidget(content)
        layout.addWidget(scroll)

        # Кнопки
        bbox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bbox.accepted.connect(self._gather_and_accept)
        bbox.rejected.connect(self.reject)
        layout.addWidget(bbox)

    def _load_albumentations_into_form(self) -> None:
        """Загрузить настройки Albumentations из конфига в форму."""
        from app.features.albumentations_integration.repository import load_albumentations_config
        cfg = load_albumentations_config()
        self._alb_enabled_cb.setChecked(cfg.enabled)
        self._alb_mode_combo.setCurrentIndex(0 if cfg.use_standard else 1)
        self._alb_p_spin.setValue(int(cfg.transform_p * 100))

    def _save_albumentations_from_form(self) -> None:
        """Сохранить значения формы Albumentations в конфиг интеграций."""
        from app.features.albumentations_integration.repository import load_albumentations_config, save_albumentations_config
        from app.features.albumentations_integration.domain import AlbumentationsConfig
        cfg = load_albumentations_config()
        cfg.enabled = self._alb_enabled_cb.isChecked()
        cfg.use_standard = self._alb_mode_combo.currentIndex() == 0
        cfg.transform_p = self._alb_p_spin.value() / 100.0
        save_albumentations_config(cfg)

    def _reset_albumentations_default(self) -> None:
        """Сбросить настройки Albumentations к умолчанию в форме."""
        from app.features.albumentations_integration.domain import AlbumentationsConfig
        from app.features.albumentations_integration.repository import save_albumentations_config
        save_albumentations_config(AlbumentationsConfig(enabled=False, use_standard=True, custom_transforms=[], transform_p=0.5))
        self._alb_enabled_cb.setChecked(False)
        self._alb_mode_combo.setCurrentIndex(0)
        self._alb_p_spin.setValue(50)
        QMessageBox.information(self, "Albumentations", "Настройки сброшены по умолчанию.")

    def _open_albumentations_transforms_editor(self) -> None:
        """Диалог редактирования кастомных трансформов Albumentations."""
        from app.features.albumentations_integration.repository import load_albumentations_config, save_albumentations_config
        from app.features.albumentations_integration.domain import STANDARD_TRANSFORM_NAMES
        t = Tokens
        cfg = load_albumentations_config()
        transforms: list = list(cfg.custom_transforms)

        dlg = QDialog(self)
        dlg.setWindowTitle("Кастомные трансформы Albumentations")
        dlg.setMinimumSize(420, 320)
        main_layout = QVBoxLayout(dlg)
        main_layout.addWidget(QLabel("Кастомные трансформы (применяются при обучении):"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(scroll.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        list_widget = QWidget()
        list_layout = QVBoxLayout(list_widget)
        list_layout.setContentsMargins(0, 0, 0, 0)

        def _clear_layout(container: QVBoxLayout) -> None:
            while container.count():
                item = container.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.deleteLater()
                else:
                    child_layout = item.layout()
                    if child_layout is not None:
                        while child_layout.count():
                            sub = child_layout.takeAt(0)
                            if sub.widget() is not None:
                                sub.widget().deleteLater()
                        child_layout.deleteLater()

        def refresh_list() -> None:
            _clear_layout(list_layout)
            for i, tr in enumerate(transforms):
                name = tr.get("name", tr.get("transform", "?"))
                p_val = tr.get("p", 0.5)
                row = QHBoxLayout()
                row.addWidget(QLabel(name))
                row.addWidget(QLabel(f"p={p_val}"))
                row.addStretch()
                del_btn = SecondaryButton("Удалить")
                idx = i
                del_btn.clicked.connect(lambda checked=False, ix=idx: _remove(ix))
                row.addWidget(del_btn)
                list_layout.addLayout(row)

        def _remove(idx: int) -> None:
            if 0 <= idx < len(transforms):
                transforms.pop(idx)
                refresh_list()

        def add_transform() -> None:
            add_dlg = QDialog(dlg)
            add_dlg.setWindowTitle("Добавить трансформ")
            form_d = QFormLayout(add_dlg)
            name_combo = QComboBox()
            name_combo.addItems(STANDARD_TRANSFORM_NAMES)
            name_combo.setStyleSheet(f"background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; border-radius: {t.radius_sm}px; padding: 4px;")
            form_d.addRow("Трансформ:", name_combo)
            p_spin = NoWheelSpinBox()
            p_spin.setRange(0, 100)
            p_spin.setValue(50)
            p_spin.setStyleSheet(_edit_style())
            form_d.addRow("p (0–1):", p_spin)
            btn_row = QHBoxLayout()
            ok_btn = PrimaryButton("Добавить")
            cancel_btn = SecondaryButton("Отмена")
            def do_add() -> None:
                transforms.append({"name": name_combo.currentText(), "p": p_spin.value() / 100.0})
                refresh_list()
                add_dlg.accept()
            ok_btn.clicked.connect(do_add)
            cancel_btn.clicked.connect(add_dlg.reject)
            btn_row.addWidget(ok_btn)
            btn_row.addWidget(cancel_btn)
            form_d.addRow(btn_row)
            add_dlg.exec()

        refresh_list()
        scroll.setWidget(list_widget)
        main_layout.addWidget(scroll)
        add_btn = SecondaryButton("+ Добавить трансформ")
        add_btn.clicked.connect(add_transform)
        main_layout.addWidget(add_btn)
        save_close_btn = PrimaryButton("Сохранить и закрыть")
        def save_and_close() -> None:
            cfg.custom_transforms = transforms
            save_albumentations_config(cfg)
            dlg.accept()
        save_close_btn.clicked.connect(save_and_close)
        main_layout.addWidget(save_close_btn)
        dlg.exec()

    def _update_preset_description(self) -> None:
        idx = self._preset_combo.currentIndex()
        if 0 <= idx < len(PRESETS):
            self._preset_desc.setText(PRESETS[idx][1])

    def _on_preset_selected(self, index: int) -> None:
        if index < 0 or index >= len(PRESETS):
            return
        self._apply_profile_to_form(PRESETS[index][2])
        self._update_preset_description()

    def _load_profiles_combo(self) -> None:
        self._profile_combo.clear()
        self._profile_combo.addItem("Стандартный")
        for name in sorted(load_profiles().keys()):
            self._profile_combo.addItem(name)

    def _on_profile_selected(self, name: str) -> None:
        if name == "Стандартный":
            self._load_default_profile()
            return
        profiles = load_profiles()
        if name in profiles:
            self._apply_profile_to_form(profiles[name])

    def _apply_profile_to_form(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            if key not in self._widgets:
                continue
            w = self._widgets[key]
            if isinstance(w, QCheckBox):
                w.setChecked(bool(value))
            elif isinstance(w, NoWheelSpinBox):
                w.setValue(int(value) if isinstance(value, (int, float)) else 0)
            elif hasattr(w, "setValue"):
                w.setValue(float(value) if isinstance(value, (int, float)) else 0)

    def _load_default_profile(self) -> None:
        self._profile_combo.blockSignals(True)
        idx = self._profile_combo.findText("Стандартный")
        if idx >= 0:
            self._profile_combo.setCurrentIndex(idx)
        self._profile_combo.blockSignals(False)
        self._apply_profile_to_form(DEFAULTS)

    def _save_profile_as(self) -> None:
        name, ok = QInputDialog.getText(self, "Сохранить профиль", "Имя профиля:")
        if not ok or not name or not name.strip():
            return
        name = name.strip()
        profiles = load_profiles()
        profiles[name] = self._gather_values()
        save_profiles(profiles, last_used=name)
        self._load_profiles_combo()
        idx = self._profile_combo.findText(name)
        if idx >= 0:
            self._profile_combo.setCurrentIndex(idx)
        QMessageBox.information(self, "Профиль", f"Профиль «{name}» сохранён.")

    def _gather_values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, w in self._widgets.items():
            if isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            elif isinstance(w, NoWheelSpinBox):
                out[key] = w.value()
            elif hasattr(w, "value"):
                out[key] = w.value()
        return out

    def _gather_and_accept(self) -> None:
        self._save_albumentations_from_form()
        self._values = self._gather_values()
        profiles = load_profiles()
        current = self._profile_combo.currentText()
        if current and current != "Стандартный":
            save_profiles(profiles, last_used=current)
        self.accept()

    def get_values(self) -> dict[str, Any]:
        """Вернуть собранные значения (после accept)."""
        return dict(self._values)

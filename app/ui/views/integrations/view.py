"""
Integrations View: экспорт/импорт, секции B–K (Comet, DVC, SageMaker, K-Fold, Tuning, Export, SAHI, Seg, Validation).
Без аугментации, фич в реальном времени, гайдов и документации.
"""
from __future__ import annotations

import webbrowser
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.config import INTEGRATIONS_CONFIG_PATH
from app.features.comet_integration.repository import load_comet_config, save_comet_config
from app.features.comet_integration.domain import CometConfig
from app.features.dvc_integration.repository import load_dvc_config, save_dvc_config
from app.features.dvc_integration.domain import DVCConfig
from app.features.sagemaker_integration.repository import load_sagemaker_config, save_sagemaker_config
from app.features.sagemaker_integration.domain import SageMakerConfig
from app.features.kfold_integration.repository import load_kfold_config, save_kfold_config
from app.features.kfold_integration.domain import KFoldConfig
from app.features.hyperparameter_tuning.repository import load_tuning_config, save_tuning_config
from app.features.hyperparameter_tuning.domain import TuningConfig
from app.features.model_export.repository import load_export_config, save_export_config
from app.features.model_export.domain import ModelExportConfig, EXPORT_FORMATS
from app.features.sahi_integration.repository import load_sahi_config, save_sahi_config
from app.features.sahi_integration.domain import SahiConfig
from app.features.segmentation_isolation.repository import load_seg_isolation_config, save_seg_isolation_config
from app.features.segmentation_isolation.domain import SegIsolationConfig
from app.features.model_validation.repository import load_validation_config, save_validation_config
from app.features.model_validation.domain import ModelValidationConfig
from app.features.integrations_config import (
    export_config_to_file,
    import_config_from_file,
    load_config,
    save_config,
)

from app.ui.components.buttons import PrimaryButton, SecondaryButton
from app.ui.components.inputs import NoWheelSpinBox
from app.ui.theme.tokens import Tokens

LABEL_WIDTH = 200


def _edit_style() -> str:
    t = Tokens
    return (
        f"background: {t.surface}; color: {t.text_primary}; border: 1px solid {t.border}; "
        f"border-radius: {t.radius_sm}px; padding: 6px;"
    )


class IntegrationsView(QWidget):
    """Вкладка «Интеграции»: экспорт/импорт конфигурации, ссылки на документацию."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        t = Tokens
        layout = QVBoxLayout(self)
        layout.setContentsMargins(t.space_lg, t.space_lg, t.space_lg, t.space_lg)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(scroll.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        content = QWidget()
        main = QVBoxLayout(content)
        main.setSpacing(t.space_lg)

        # Заголовок и конфиг
        top = QHBoxLayout()
        top.addWidget(QLabel("Интеграции и мониторинг"))
        top.addStretch()
        export_btn = SecondaryButton("Экспорт конфигурации…")
        export_btn.setToolTip("Сохранить все настройки интеграций в JSON-файл.")
        export_btn.clicked.connect(self._export_config)
        import_btn = SecondaryButton("Импорт конфигурации…")
        import_btn.setToolTip("Загрузить настройки интеграций из JSON-файла.")
        import_btn.clicked.connect(self._import_config)
        top.addWidget(export_btn)
        top.addWidget(import_btn)
        main.addLayout(top)

        cfg_label = QLabel(f"Файл конфигурации: {INTEGRATIONS_CONFIG_PATH}")
        cfg_label.setStyleSheet(f"color: {t.text_secondary}; font-size: 11px;")
        cfg_label.setToolTip("Все настройки интеграций сохраняются в этот JSON-файл.")
        main.addWidget(cfg_label)

        # B. Comet ML
        grp_b = QGroupBox("B. Трекинг экспериментов (Comet ML)")
        grp_b.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_b.setToolTip("Логирование экспериментов обучения в облачный сервис Comet ML.")
        lay_b = QVBoxLayout(grp_b)
        cfg_b = load_comet_config()
        cb_b = QCheckBox("Логировать эксперименты в Comet ML")
        cb_b.setChecked(cfg_b.enabled)
        cb_b.setToolTip("Включить отправку метрик и артефактов в Comet при обучении.")
        lay_b.addWidget(cb_b)
        lb_key = QLabel("Comet API Key:")
        lb_key.setToolTip("Ключ API из личного кабинета Comet (comet.com).")
        lay_b.addWidget(lb_key)
        le_b_key = QLineEdit()
        le_b_key.setEchoMode(le_b_key.EchoMode.Password)
        le_b_key.setText(cfg_b.api_key)
        le_b_key.setPlaceholderText("Comet API Key")
        le_b_key.setToolTip("Вставьте API Key из настроек профиля Comet.")
        le_b_key.setStyleSheet(_edit_style())
        lay_b.addWidget(le_b_key)
        lb_proj = QLabel("Project Name:")
        lb_proj.setToolTip("Имя проекта в Comet, куда будут сохраняться эксперименты.")
        lay_b.addWidget(lb_proj)
        le_b_proj = QLineEdit()
        le_b_proj.setText(cfg_b.project_name)
        le_b_proj.setToolTip("Название проекта в Comet ML (например, yolo26-project).")
        le_b_proj.setStyleSheet(_edit_style())
        lay_b.addWidget(le_b_proj)
        def _save_b() -> None:
            c = CometConfig(
                enabled=cb_b.isChecked(),
                api_key=le_b_key.text().strip(),
                project_name=le_b_proj.text().strip(),
                max_image_predictions=cfg_b.max_image_predictions,
                eval_batch_logging_interval=cfg_b.eval_batch_logging_interval,
                eval_log_confusion_matrix=cfg_b.eval_log_confusion_matrix,
                mode=cfg_b.mode,
            )
            save_comet_config(c)
            QMessageBox.information(self, "Сохранено", "Настройки Comet ML сохранены.")
        def _reset_b() -> None:
            save_comet_config(CometConfig(enabled=False, api_key="", project_name="yolo26-project", max_image_predictions=100, eval_batch_logging_interval=1, eval_log_confusion_matrix=True, mode="online"))
            cb_b.setChecked(False)
            le_b_key.clear()
            le_b_proj.setText("yolo26-project")
            QMessageBox.information(self, "Сброс", "Настройки Comet сброшены по умолчанию.")
        row_b_btn = QHBoxLayout()
        b_doc = SecondaryButton("Подробнее")
        b_doc.setToolTip("Открыть документацию Ultralytics по интеграции Comet.")
        b_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/integrations/comet/"))
        row_b_btn.addWidget(b_doc)
        b_panel = SecondaryButton("Открыть панель Comet в браузере")
        b_panel.setToolTip("Перейти на сайт Comet ML.")
        b_panel.clicked.connect(lambda: webbrowser.open("https://www.comet.com/site/"))
        row_b_btn.addWidget(b_panel)
        b_reset = SecondaryButton("Сбросить по умолчанию")
        b_reset.setToolTip("Вернуть настройки Comet к значениям по умолчанию.")
        b_reset.clicked.connect(_reset_b)
        row_b_btn.addWidget(b_reset)
        btn_b = SecondaryButton("Применить настройки")
        btn_b.setToolTip("Записать настройки Comet в конфиг (используются при запуске обучения).")
        btn_b.clicked.connect(_save_b)
        row_b_btn.addWidget(btn_b)
        row_b_btn.addStretch()
        lay_b.addLayout(row_b_btn)
        main.addWidget(grp_b)

        # C. DVC
        grp_c = QGroupBox("C. DVC / DVCLive")
        grp_c.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_c.setToolTip("Интеграция с DVC для версионирования данных и метрик при обучении.")
        lay_c = QVBoxLayout(grp_c)
        cfg_c = load_dvc_config()
        cb_c = QCheckBox("Включить DVC при обучении")
        cb_c.setChecked(cfg_c.enabled)
        cb_c.setToolTip("Использовать DVCLive для логирования в DVC-репозиторий.")
        lay_c.addWidget(cb_c)
        def _save_c() -> None:
            save_dvc_config(DVCConfig(enabled=cb_c.isChecked()))
            QMessageBox.information(self, "Сохранено", "Настройки DVC сохранены.")
        row_c_btn = QHBoxLayout()
        c_doc = SecondaryButton("Подробнее")
        c_doc.setToolTip("Документация по интеграции DVC/DVCLive.")
        c_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/integrations/dvc/"))
        row_c_btn.addWidget(c_doc)
        def _reset_c() -> None:
            cb_c.setChecked(False)
            save_dvc_config(DVCConfig(enabled=False))
            QMessageBox.information(self, "Сброс", "Настройки DVC сброшены.")
        c_reset = SecondaryButton("Сбросить по умолчанию")
        c_reset.setToolTip("Отключить DVC и сбросить настройки.")
        c_reset.clicked.connect(_reset_c)
        row_c_btn.addWidget(c_reset)
        btn_c = SecondaryButton("Применить настройки")
        btn_c.setToolTip("Записать настройки DVC в конфиг (используются при обучении).")
        btn_c.clicked.connect(_save_c)
        row_c_btn.addWidget(btn_c)
        row_c_btn.addStretch()
        lay_c.addLayout(row_c_btn)
        main.addWidget(grp_c)

        # D. SageMaker
        grp_d = QGroupBox("D. Amazon SageMaker")
        grp_d.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_d.setToolTip("Параметры для развёртывания и обучения на Amazon SageMaker.")
        lay_d = QVBoxLayout(grp_d)
        cfg_d = load_sagemaker_config()
        lay_d.addWidget(QLabel("Instance type:"))
        le_d_inst = QLineEdit()
        le_d_inst.setText(cfg_d.instance_type)
        le_d_inst.setToolTip("Тип инстанса SageMaker (например, ml.m5.4xlarge).")
        le_d_inst.setStyleSheet(_edit_style())
        lay_d.addWidget(le_d_inst)
        lay_d.addWidget(QLabel("Endpoint name:"))
        le_d_end = QLineEdit()
        le_d_end.setText(cfg_d.endpoint_name)
        le_d_end.setToolTip("Имя эндпоинта развёртывания (если применимо).")
        le_d_end.setStyleSheet(_edit_style())
        lay_d.addWidget(le_d_end)
        lay_d.addWidget(QLabel("Model path:"))
        row_d_model = QHBoxLayout()
        le_d_model = QLineEdit()
        le_d_model.setText(cfg_d.model_path)
        le_d_model.setToolTip("Путь к файлу весов модели (.pt) для SageMaker.")
        le_d_model.setStyleSheet(_edit_style())
        row_d_model.addWidget(le_d_model, 1)
        browse_d_model = SecondaryButton("Обзор…")
        browse_d_model.setToolTip("Выбрать файл весов .pt")
        browse_d_model.clicked.connect(lambda: _browse_d_model())
        row_d_model.addWidget(browse_d_model)
        lay_d.addLayout(row_d_model)
        def _browse_d_model() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Модель", le_d_model.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                le_d_model.setText(path)
        row_d_tpl = QHBoxLayout()
        le_d_tpl = QLineEdit()
        le_d_tpl.setText(cfg_d.template_cloned_path)
        le_d_tpl.setToolTip("Путь к клонированному шаблону SageMaker для YOLO.")
        le_d_tpl.setStyleSheet(_edit_style())
        row_d_tpl.addWidget(le_d_tpl, 1)
        def _browse_d_tpl() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка шаблона", le_d_tpl.text())
            if path:
                le_d_tpl.setText(path)
        browse_d_tpl = SecondaryButton("Обзор…")
        browse_d_tpl.clicked.connect(_browse_d_tpl)
        row_d_tpl.addWidget(browse_d_tpl)
        lay_d.addWidget(QLabel("Template cloned path:"))
        lay_d.addLayout(row_d_tpl)
        def _save_d() -> None:
            save_sagemaker_config(SageMakerConfig(
                instance_type=le_d_inst.text().strip(),
                endpoint_name=le_d_end.text().strip(),
                model_path=le_d_model.text().strip(),
                template_cloned_path=le_d_tpl.text().strip(),
            ))
            QMessageBox.information(self, "Сохранено", "Настройки SageMaker сохранены.")
        def _reset_d() -> None:
            save_sagemaker_config(SageMakerConfig(instance_type="ml.m5.4xlarge", endpoint_name="", model_path="", template_cloned_path=""))
            le_d_inst.setText("ml.m5.4xlarge")
            le_d_end.clear()
            le_d_model.clear()
            le_d_tpl.clear()
            QMessageBox.information(self, "Сброс", "Настройки SageMaker сброшены.")
        row_d_btn = QHBoxLayout()
        d_doc = SecondaryButton("Подробнее")
        d_doc.setToolTip("Документация по интеграции Amazon SageMaker.")
        d_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/integrations/amazon-sagemaker/"))
        row_d_btn.addWidget(d_doc)
        d_reset = SecondaryButton("Сбросить по умолчанию")
        d_reset.setToolTip("Вернуть настройки SageMaker к умолчанию.")
        d_reset.clicked.connect(_reset_d)
        row_d_btn.addWidget(d_reset)
        def _clone_d() -> None:
            _save_d()
            from app.features.sagemaker_integration.service import clone_sagemaker_template
            p = le_d_tpl.text().strip()
            base = Path(p).parent if p else None
            ok, msg = clone_sagemaker_template(base)
            QMessageBox.information(self, "SageMaker", msg) if ok else QMessageBox.warning(self, "SageMaker", msg)
        d_clone = SecondaryButton("Клонировать шаблон")
        d_clone.setToolTip("Скачать репозиторий шаблона YOLO для SageMaker (git clone).")
        d_clone.clicked.connect(_clone_d)
        row_d_btn.addWidget(d_clone)
        def _deploy_d() -> None:
            _save_d()
            from app.features.sagemaker_integration.service import run_cdk_deploy
            p = Path(le_d_tpl.text().strip())
            if not p.is_dir():
                QMessageBox.warning(self, "SageMaker", "Укажите путь к клонированному шаблону.")
                return
            ok, msg = run_cdk_deploy(p)
            QMessageBox.information(self, "SageMaker", msg) if ok else QMessageBox.warning(self, "SageMaker", msg)
        d_deploy = SecondaryButton("Развернуть (CDK)")
        d_deploy.setToolTip("Запустить cdk deploy в папке шаблона.")
        d_deploy.clicked.connect(_deploy_d)
        row_d_btn.addWidget(d_deploy)
        btn_d = SecondaryButton("Применить настройки")
        btn_d.setToolTip("Записать настройки SageMaker в конфиг.")
        btn_d.clicked.connect(_save_d)
        row_d_btn.addWidget(btn_d)
        row_d_btn.addStretch()
        lay_d.addLayout(row_d_btn)
        main.addWidget(grp_d)

        # F. K-Fold
        grp_f = QGroupBox("F. K-Fold Cross Validation")
        grp_f.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_f.setToolTip("Разбиение датасета на K фолдов для перекрёстной проверки. Требуются: sklearn, pandas, pyyaml.")
        lay_f = QVBoxLayout(grp_f)
        cfg_f = load_kfold_config()
        lay_f.addWidget(QLabel("Dataset path:"))
        row_ds = QHBoxLayout()
        self._kfold_dataset_path = QLineEdit()
        self._kfold_dataset_path.setText(cfg_f.dataset_path)
        self._kfold_dataset_path.setToolTip("Папка с датасетом (images/ и labels/ или train/valid).")
        self._kfold_dataset_path.setStyleSheet(_edit_style())
        row_ds.addWidget(self._kfold_dataset_path, 1)
        btn_ds = SecondaryButton("Обзор…")
        btn_ds.setToolTip("Выбрать папку датасета")
        btn_ds.clicked.connect(lambda: _browse_kfold_dir("dataset"))
        row_ds.addWidget(btn_ds)
        lay_f.addLayout(row_ds)
        lay_f.addWidget(QLabel("Data YAML path:"))
        row_yaml = QHBoxLayout()
        self._kfold_data_yaml_path = QLineEdit()
        self._kfold_data_yaml_path.setText(cfg_f.data_yaml_path)
        self._kfold_data_yaml_path.setToolTip("Путь к data.yaml с путями и именами классов.")
        self._kfold_data_yaml_path.setStyleSheet(_edit_style())
        row_yaml.addWidget(self._kfold_data_yaml_path, 1)
        btn_yaml = SecondaryButton("Обзор…")
        btn_yaml.setToolTip("Выбрать файл data.yaml")
        btn_yaml.clicked.connect(lambda: _browse_kfold_yaml())
        row_yaml.addWidget(btn_yaml)
        lay_f.addLayout(row_yaml)
        lay_f.addWidget(QLabel("Output path:"))
        row_kfold_out = QHBoxLayout()
        self._kfold_output_path = QLineEdit()
        self._kfold_output_path.setText(cfg_f.output_path)
        self._kfold_output_path.setToolTip("Папка для сохранения фолдов (пусто = рядом с датасетом).")
        self._kfold_output_path.setStyleSheet(_edit_style())
        row_kfold_out.addWidget(self._kfold_output_path, 1)
        btn_kfold_out = SecondaryButton("Обзор…")
        btn_kfold_out.setToolTip("Выбрать папку для сохранения фолдов")
        btn_kfold_out.clicked.connect(lambda: _browse_kfold_output())
        row_kfold_out.addWidget(btn_kfold_out)
        lay_f.addLayout(row_kfold_out)
        lay_f.addWidget(QLabel("Weights path:"))
        row_kfold_w = QHBoxLayout()
        self._kfold_weights_path = QLineEdit()
        self._kfold_weights_path.setText(cfg_f.weights_path)
        self._kfold_weights_path.setToolTip("Путь к весам .pt для обучения по фолдам (опционально).")
        self._kfold_weights_path.setStyleSheet(_edit_style())
        row_kfold_w.addWidget(self._kfold_weights_path, 1)
        btn_kfold_w = SecondaryButton("Обзор…")
        btn_kfold_w.setToolTip("Выбрать файл весов .pt")
        btn_kfold_w.clicked.connect(lambda: _browse_kfold_weights())
        row_kfold_w.addWidget(btn_kfold_w)
        lay_f.addLayout(row_kfold_w)
        lay_f.addWidget(QLabel("Train project:"))
        row_kfold_proj = QHBoxLayout()
        self._kfold_train_project = QLineEdit()
        self._kfold_train_project.setText(cfg_f.train_project or "kfold_demo")
        self._kfold_train_project.setToolTip("Имя папки runs для обучения (например, kfold_demo).")
        self._kfold_train_project.setStyleSheet(_edit_style())
        row_kfold_proj.addWidget(self._kfold_train_project, 1)
        btn_kfold_proj = SecondaryButton("Обзор…")
        btn_kfold_proj.setToolTip("Выбрать папку runs для обучения по фолдам")
        btn_kfold_proj.clicked.connect(lambda: _browse_kfold_project())
        row_kfold_proj.addWidget(btn_kfold_proj)
        lay_f.addLayout(row_kfold_proj)
        def _browse_kfold_dir(which: str) -> None:
            path = QFileDialog.getExistingDirectory(self, "Выберите папку датасета", self._kfold_dataset_path.text())
            if path:
                self._kfold_dataset_path.setText(path)
        def _browse_kfold_yaml() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Выберите data.yaml", self._kfold_data_yaml_path.text(), "YAML (*.yaml);;Все (*.*)")
            if path:
                self._kfold_data_yaml_path.setText(path)
        def _browse_kfold_output() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка для фолдов", self._kfold_output_path.text())
            if path:
                self._kfold_output_path.setText(path)
        def _browse_kfold_weights() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Веса .pt", self._kfold_weights_path.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                self._kfold_weights_path.setText(path)
        def _browse_kfold_project() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка runs", self._kfold_train_project.text())
            if path:
                self._kfold_train_project.setText(path)
        row_f = QHBoxLayout()
        row_f.addWidget(QLabel("K folds:"))
        self._kfold_k = NoWheelSpinBox()
        self._kfold_k.setRange(2, 20)
        self._kfold_k.setValue(cfg_f.k_folds)
        self._kfold_k.setToolTip("Число фолдов для разбиения (2–20).")
        row_f.addWidget(self._kfold_k)
        row_f.addWidget(QLabel("Random state:"))
        self._kfold_rs = NoWheelSpinBox()
        self._kfold_rs.setValue(cfg_f.random_state)
        self._kfold_rs.setToolTip("Seed для воспроизводимости разбиения.")
        row_f.addWidget(self._kfold_rs)
        row_f.addWidget(QLabel("Train epochs:"))
        self._kfold_ep = NoWheelSpinBox()
        self._kfold_ep.setValue(cfg_f.train_epochs)
        self._kfold_ep.setToolTip("Число эпох при обучении по каждому фолду.")
        row_f.addWidget(self._kfold_ep)
        row_f.addWidget(QLabel("Train batch:"))
        self._kfold_bt = NoWheelSpinBox()
        self._kfold_bt.setValue(cfg_f.train_batch)
        self._kfold_bt.setToolTip("Размер батча при обучении по фолдам.")
        row_f.addWidget(self._kfold_bt)
        lay_f.addLayout(row_f)
        def _save_f() -> None:
            c = KFoldConfig(
                dataset_path=self._kfold_dataset_path.text().strip(),
                data_yaml_path=self._kfold_data_yaml_path.text().strip(),
                k_folds=self._kfold_k.value(),
                random_state=self._kfold_rs.value(),
                output_path=self._kfold_output_path.text().strip(),
                weights_path=self._kfold_weights_path.text().strip(),
                train_epochs=self._kfold_ep.value(),
                train_batch=self._kfold_bt.value(),
                train_project=self._kfold_train_project.text().strip() or "kfold_demo",
            )
            save_kfold_config(c)
            QMessageBox.information(self, "Сохранено", "Настройки K-Fold сохранены.")
        def _run_f_split() -> None:
            _save_f()
            from app.features.kfold_integration.service import run_kfold_split
            cfg = KFoldConfig(
                dataset_path=self._kfold_dataset_path.text().strip(),
                data_yaml_path=self._kfold_data_yaml_path.text().strip(),
                k_folds=self._kfold_k.value(),
                random_state=self._kfold_rs.value(),
                output_path=self._kfold_output_path.text().strip(),
                weights_path=self._kfold_weights_path.text().strip(),
                train_epochs=self._kfold_ep.value(),
                train_batch=self._kfold_bt.value(),
                train_project=self._kfold_train_project.text().strip() or "kfold_demo",
            )
            try:
                paths = run_kfold_split(cfg)
                QMessageBox.information(self, "K-Fold", f"Разбиение выполнено. Создано {len(paths)} фолдов.")
            except Exception as e:
                QMessageBox.critical(self, "K-Fold", str(e))
        def _run_f_train() -> None:
            _save_f()
            from app.features.kfold_integration.service import run_kfold_split, run_kfold_train
            cfg = KFoldConfig(
                dataset_path=self._kfold_dataset_path.text().strip(),
                data_yaml_path=self._kfold_data_yaml_path.text().strip(),
                k_folds=self._kfold_k.value(),
                random_state=self._kfold_rs.value(),
                output_path=self._kfold_output_path.text().strip(),
                weights_path=self._kfold_weights_path.text().strip(),
                train_epochs=self._kfold_ep.value(),
                train_batch=self._kfold_bt.value(),
                train_project=self._kfold_train_project.text().strip() or "kfold_demo",
            )
            try:
                yamls = run_kfold_split(cfg)
                if not yamls:
                    QMessageBox.warning(self, "K-Fold", "Нет YAML-файлов фолдов.")
                    return
                results = run_kfold_train(cfg, yamls)
                QMessageBox.information(self, "K-Fold", f"Обучение по фолдам завершено. Получено весов: {len(results)}.")
            except Exception as e:
                QMessageBox.critical(self, "K-Fold", str(e))
        row_f_btn = QHBoxLayout()
        f_doc = SecondaryButton("Подробнее")
        f_doc.setToolTip("Документация по K-Fold перекрёстной проверке.")
        f_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/kfold-cross-validation/"))
        row_f_btn.addWidget(f_doc)
        btn_f_split = SecondaryButton("Разбить на фолды")
        btn_f_split.setToolTip("Сохранить настройки и разбить датасет на K фолдов.")
        btn_f_split.clicked.connect(_run_f_split)
        row_f_btn.addWidget(btn_f_split)
        btn_f_train = SecondaryButton("Запустить обучение по фолдам")
        btn_f_train.setToolTip("Разбить на фолды (если нужно) и запустить обучение по каждому фолду.")
        btn_f_train.clicked.connect(_run_f_train)
        row_f_btn.addWidget(btn_f_train)
        row_f_btn.addStretch()
        lay_f.addLayout(row_f_btn)
        main.addWidget(grp_f)

        # G. Tuning
        grp_g = QGroupBox("G. Hyperparameter Tuning")
        grp_g.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_g.setToolTip("Подбор гиперпараметров (оптимизация learning rate, augmentation и т.д.).")
        lay_g = QVBoxLayout(grp_g)
        cfg_g = load_tuning_config()
        lay_g.addWidget(QLabel("Data YAML:"))
        row_tune_data = QHBoxLayout()
        self._tune_data = QLineEdit()
        self._tune_data.setText(cfg_g.data_yaml)
        self._tune_data.setToolTip("Путь к data.yaml датасета для подбора параметров.")
        self._tune_data.setStyleSheet(_edit_style())
        row_tune_data.addWidget(self._tune_data, 1)
        btn_tune_data = SecondaryButton("Обзор…")
        btn_tune_data.setToolTip("Выбрать файл data.yaml")
        btn_tune_data.clicked.connect(lambda: _browse_tune_data())
        row_tune_data.addWidget(btn_tune_data)
        lay_g.addLayout(row_tune_data)
        lay_g.addWidget(QLabel("Model path:"))
        row_tune_model = QHBoxLayout()
        self._tune_model = QLineEdit()
        self._tune_model.setText(cfg_g.model_path)
        self._tune_model.setToolTip("Путь к модели YOLO (.pt) или .yaml.")
        self._tune_model.setStyleSheet(_edit_style())
        row_tune_model.addWidget(self._tune_model, 1)
        btn_tune_model = SecondaryButton("Обзор…")
        btn_tune_model.setToolTip("Выбрать файл .pt или .yaml")
        btn_tune_model.clicked.connect(lambda: _browse_tune_model())
        row_tune_model.addWidget(btn_tune_model)
        lay_g.addLayout(row_tune_model)
        row_g = QHBoxLayout()
        row_g.addWidget(QLabel("Epochs:"))
        self._tune_epochs = NoWheelSpinBox()
        self._tune_epochs.setValue(cfg_g.epochs)
        self._tune_epochs.setToolTip("Число эпох на одну итерацию подбора.")
        row_g.addWidget(self._tune_epochs)
        row_g.addWidget(QLabel("Iterations:"))
        self._tune_iter = NoWheelSpinBox()
        self._tune_iter.setValue(cfg_g.iterations)
        self._tune_iter.setToolTip("Число итераций оптимизации гиперпараметров.")
        row_g.addWidget(self._tune_iter)
        lay_g.addLayout(row_g)
        lay_g.addWidget(QLabel("Project:"))
        row_tune_proj = QHBoxLayout()
        self._tune_proj = QLineEdit()
        self._tune_proj.setText(cfg_g.project)
        self._tune_proj.setToolTip("Папка runs для сохранения результатов (например, runs/detect).")
        self._tune_proj.setStyleSheet(_edit_style())
        row_tune_proj.addWidget(self._tune_proj, 1)
        btn_tune_proj = SecondaryButton("Обзор…")
        btn_tune_proj.setToolTip("Выбрать папку для результатов")
        btn_tune_proj.clicked.connect(lambda: _browse_tune_proj())
        row_tune_proj.addWidget(btn_tune_proj)
        lay_g.addLayout(row_tune_proj)
        lay_g.addWidget(QLabel("Name:"))
        self._tune_name = QLineEdit()
        self._tune_name.setText(cfg_g.name)
        self._tune_name.setToolTip("Имя эксперимента (например, tune).")
        self._tune_name.setStyleSheet(_edit_style())
        lay_g.addWidget(self._tune_name)
        def _browse_tune_data() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "data.yaml", self._tune_data.text(), "YAML (*.yaml);;Все (*.*)")
            if path:
                self._tune_data.setText(path)
        def _browse_tune_model() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Модель", self._tune_model.text(), "PyTorch (*.pt);;YAML (*.yaml);;Все (*.*)")
            if path:
                self._tune_model.setText(path)
        def _browse_tune_proj() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка runs", self._tune_proj.text())
            if path:
                self._tune_proj.setText(path)
        def _save_g() -> None:
            save_tuning_config(TuningConfig(
                data_yaml=self._tune_data.text().strip(),
                model_path=self._tune_model.text().strip(),
                epochs=self._tune_epochs.value(),
                iterations=self._tune_iter.value(),
                project=self._tune_proj.text().strip() or "runs/detect",
                name=self._tune_name.text().strip() or "tune",
            ))
            QMessageBox.information(self, "Сохранено", "Настройки Tuning сохранены.")
        def _run_g() -> None:
            _save_g()
            from app.features.hyperparameter_tuning.service import run_tune
            cfg = TuningConfig(
                data_yaml=self._tune_data.text().strip(),
                model_path=self._tune_model.text().strip(),
                epochs=self._tune_epochs.value(),
                iterations=self._tune_iter.value(),
                project=self._tune_proj.text().strip() or "runs/detect",
                name=self._tune_name.text().strip() or "tune",
            )
            try:
                run_tune(cfg)
                QMessageBox.information(self, "Tuning", "Подбор гиперпараметров завершён.")
            except Exception as e:
                QMessageBox.critical(self, "Tuning", str(e))
        row_g_btn = QHBoxLayout()
        g_doc = SecondaryButton("Подробнее")
        g_doc.setToolTip("Документация по подбору гиперпараметров.")
        g_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/hyperparameter-tuning/"))
        row_g_btn.addWidget(g_doc)
        btn_g_apply = SecondaryButton("Применить настройки")
        btn_g_apply.setToolTip("Записать настройки Tuning в конфиг.")
        btn_g_apply.clicked.connect(_save_g)
        row_g_btn.addWidget(btn_g_apply)
        btn_g_run = SecondaryButton("Запустить подбор")
        btn_g_run.setToolTip("Сохранить настройки и запустить model.tune().")
        btn_g_run.clicked.connect(_run_g)
        row_g_btn.addWidget(btn_g_run)
        row_g_btn.addStretch()
        lay_g.addLayout(row_g_btn)
        main.addWidget(grp_g)

        # H. Export
        grp_h = QGroupBox("H. Экспорт модели")
        grp_h.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_h.setToolTip("Экспорт обученной модели в другие форматы (ONNX, TensorRT, OpenVINO и др.).")
        lay_h = QVBoxLayout(grp_h)
        cfg_h = load_export_config()
        lay_h.addWidget(QLabel("Weights path:"))
        row_h_w = QHBoxLayout()
        self._exp_weights = QLineEdit()
        self._exp_weights.setText(cfg_h.weights_path)
        self._exp_weights.setToolTip("Путь к файлу весов .pt для экспорта.")
        self._exp_weights.setStyleSheet(_edit_style())
        row_h_w.addWidget(self._exp_weights, 1)
        def _browse_h_w() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Веса", self._exp_weights.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                self._exp_weights.setText(path)
        browse_h_w = SecondaryButton("Обзор…")
        browse_h_w.setToolTip("Выбрать файл весов .pt")
        browse_h_w.clicked.connect(_browse_h_w)
        row_h_w.addWidget(browse_h_w)
        lay_h.addLayout(row_h_w)
        lay_h.addWidget(QLabel("Format:"))
        self._exp_format = QComboBox()
        self._exp_format.addItems(EXPORT_FORMATS)
        idx_h = self._exp_format.findText(cfg_h.format)
        if idx_h >= 0:
            self._exp_format.setCurrentIndex(idx_h)
        self._exp_format.setToolTip("Целевой формат экспорта (ONNX, TensorRT, CoreML и т.д.).")
        self._exp_format.setStyleSheet(_edit_style())
        lay_h.addWidget(self._exp_format)
        lay_h.addWidget(QLabel("Output dir:"))
        row_h_out = QHBoxLayout()
        self._exp_out = QLineEdit()
        self._exp_out.setText(cfg_h.output_dir)
        self._exp_out.setToolTip("Папка для сохранения экспортированной модели.")
        self._exp_out.setStyleSheet(_edit_style())
        row_h_out.addWidget(self._exp_out, 1)
        def _browse_h_out() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка экспорта", self._exp_out.text())
            if path:
                self._exp_out.setText(path)
        browse_h_out = SecondaryButton("Обзор…")
        browse_h_out.setToolTip("Выбрать папку для экспорта")
        browse_h_out.clicked.connect(_browse_h_out)
        row_h_out.addWidget(browse_h_out)
        lay_h.addLayout(row_h_out)
        def _save_h() -> None:
            save_export_config(ModelExportConfig(
                weights_path=self._exp_weights.text().strip(),
                format=self._exp_format.currentText(),
                output_dir=self._exp_out.text().strip(),
            ))
            QMessageBox.information(self, "Сохранено", "Настройки экспорта сохранены.")
        def _run_h() -> None:
            _save_h()
            from app.features.model_export.service import run_export
            cfg = ModelExportConfig(
                weights_path=self._exp_weights.text().strip(),
                format=self._exp_format.currentText(),
                output_dir=self._exp_out.text().strip(),
            )
            try:
                out = run_export(cfg)
                QMessageBox.information(self, "Экспорт", f"Готово: {out}" if out else "Экспорт выполнен.")
            except Exception as e:
                QMessageBox.critical(self, "Экспорт", str(e))
        row_h_btn = QHBoxLayout()
        h_doc = SecondaryButton("Подробнее")
        h_doc.setToolTip("Документация по вариантам развёртывания модели.")
        h_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/model-deployment-options/"))
        row_h_btn.addWidget(h_doc)
        btn_h_apply = SecondaryButton("Применить настройки")
        btn_h_apply.setToolTip("Записать настройки экспорта в конфиг.")
        btn_h_apply.clicked.connect(_save_h)
        row_h_btn.addWidget(btn_h_apply)
        btn_h_run = SecondaryButton("Экспортировать модель")
        btn_h_run.setToolTip("Сохранить настройки и выполнить экспорт в выбранный формат.")
        btn_h_run.clicked.connect(_run_h)
        row_h_btn.addWidget(btn_h_run)
        row_h_btn.addStretch()
        lay_h.addLayout(row_h_btn)
        main.addWidget(grp_h)

        # I. SAHI
        grp_i = QGroupBox("I. SAHI (tiled inference)")
        grp_i.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_i.setToolTip("Детекция по плиткам для больших изображений (Slicing Aided Hyper Inference).")
        lay_i = QVBoxLayout(grp_i)
        cfg_i = load_sahi_config()
        lay_i.addWidget(QLabel("Model path:"))
        row_sahi_model = QHBoxLayout()
        self._sahi_model = QLineEdit()
        self._sahi_model.setText(cfg_i.model_path)
        self._sahi_model.setToolTip("Путь к весам модели .pt для инференса по плиткам.")
        self._sahi_model.setStyleSheet(_edit_style())
        row_sahi_model.addWidget(self._sahi_model, 1)
        btn_sahi_model = SecondaryButton("Обзор…")
        btn_sahi_model.setToolTip("Выбрать файл весов .pt")
        btn_sahi_model.clicked.connect(lambda: _browse_sahi_model())
        row_sahi_model.addWidget(btn_sahi_model)
        lay_i.addLayout(row_sahi_model)
        lay_i.addWidget(QLabel("Source dir:"))
        row_sahi_src = QHBoxLayout()
        self._sahi_src = QLineEdit()
        self._sahi_src.setText(cfg_i.source_dir)
        self._sahi_src.setToolTip("Папка с изображениями для инференса.")
        self._sahi_src.setStyleSheet(_edit_style())
        row_sahi_src.addWidget(self._sahi_src, 1)
        btn_sahi_src = SecondaryButton("Обзор…")
        btn_sahi_src.setToolTip("Выбрать папку с изображениями")
        btn_sahi_src.clicked.connect(lambda: _browse_sahi_src())
        row_sahi_src.addWidget(btn_sahi_src)
        lay_i.addLayout(row_sahi_src)
        row_i = QHBoxLayout()
        row_i.addWidget(QLabel("Slice height/width:"))
        self._sahi_sh = NoWheelSpinBox()
        self._sahi_sh.setValue(cfg_i.slice_height)
        self._sahi_sh.setToolTip("Высота плитки в пикселях.")
        row_i.addWidget(self._sahi_sh)
        self._sahi_sw = NoWheelSpinBox()
        self._sahi_sw.setValue(cfg_i.slice_width)
        self._sahi_sw.setToolTip("Ширина плитки в пикселях.")
        row_i.addWidget(self._sahi_sw)
        row_i.addWidget(QLabel("Overlap H/W ratio:"))
        self._sahi_oh = QLineEdit()
        self._sahi_oh.setText(str(cfg_i.overlap_height_ratio))
        self._sahi_oh.setFixedWidth(60)
        self._sahi_oh.setToolTip("Доля перекрытия по высоте (0–1).")
        self._sahi_oh.setStyleSheet(_edit_style())
        row_i.addWidget(self._sahi_oh)
        self._sahi_ow = QLineEdit()
        self._sahi_ow.setText(str(cfg_i.overlap_width_ratio))
        self._sahi_ow.setFixedWidth(60)
        self._sahi_ow.setToolTip("Доля перекрытия по ширине (0–1).")
        self._sahi_ow.setStyleSheet(_edit_style())
        row_i.addWidget(self._sahi_ow)
        lay_i.addLayout(row_i)
        def _browse_sahi_model() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Модель .pt", self._sahi_model.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                self._sahi_model.setText(path)
        def _browse_sahi_src() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка с изображениями", self._sahi_src.text())
            if path:
                self._sahi_src.setText(path)
        def _save_i() -> None:
            try:
                oh = float(self._sahi_oh.text())
                ow = float(self._sahi_ow.text())
            except ValueError:
                oh, ow = 0.2, 0.2
            save_sahi_config(SahiConfig(
                model_path=self._sahi_model.text().strip(),
                source_dir=self._sahi_src.text().strip(),
                slice_height=self._sahi_sh.value(),
                slice_width=self._sahi_sw.value(),
                overlap_height_ratio=oh,
                overlap_width_ratio=ow,
            ))
            QMessageBox.information(self, "Сохранено", "Настройки SAHI сохранены.")
        def _run_i() -> None:
            _save_i()
            from app.features.sahi_integration.service import run_sahi_predict
            try:
                oh = float(self._sahi_oh.text())
                ow = float(self._sahi_ow.text())
            except ValueError:
                oh, ow = 0.2, 0.2
            cfg = SahiConfig(
                model_path=self._sahi_model.text().strip(),
                source_dir=self._sahi_src.text().strip(),
                slice_height=self._sahi_sh.value(),
                slice_width=self._sahi_sw.value(),
                overlap_height_ratio=oh,
                overlap_width_ratio=ow,
            )
            try:
                run_sahi_predict(cfg)
                QMessageBox.information(self, "SAHI", "Инференс по плиткам завершён.")
            except Exception as e:
                QMessageBox.critical(self, "SAHI", str(e))
        row_i_btn = QHBoxLayout()
        i_doc = SecondaryButton("Подробнее")
        i_doc.setToolTip("Документация по SAHI (tiled inference).")
        i_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/sahi-tiled-inference/"))
        row_i_btn.addWidget(i_doc)
        btn_i_apply = SecondaryButton("Применить настройки")
        btn_i_apply.setToolTip("Записать настройки SAHI в конфиг.")
        btn_i_apply.clicked.connect(_save_i)
        row_i_btn.addWidget(btn_i_apply)
        btn_i_run = SecondaryButton("Запустить инференс")
        btn_i_run.setToolTip("Сохранить настройки и запустить детекцию по плиткам.")
        btn_i_run.clicked.connect(_run_i)
        row_i_btn.addWidget(btn_i_run)
        row_i_btn.addStretch()
        lay_i.addLayout(row_i_btn)
        main.addWidget(grp_i)

        # J. Seg isolation
        grp_j = QGroupBox("J. Изоляция объектов сегментации")
        grp_j.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_j.setToolTip("Вырезка объектов по маскам сегментации (фон чёрный или прозрачный).")
        lay_j = QVBoxLayout(grp_j)
        cfg_j = load_seg_isolation_config()
        lay_j.addWidget(QLabel("Model path:"))
        row_seg_model = QHBoxLayout()
        self._seg_model = QLineEdit()
        self._seg_model.setText(cfg_j.model_path)
        self._seg_model.setToolTip("Путь к модели сегментации .pt.")
        self._seg_model.setStyleSheet(_edit_style())
        row_seg_model.addWidget(self._seg_model, 1)
        btn_seg_model = SecondaryButton("Обзор…")
        btn_seg_model.setToolTip("Выбрать файл модели .pt")
        btn_seg_model.clicked.connect(lambda: _browse_seg_model())
        row_seg_model.addWidget(btn_seg_model)
        lay_j.addLayout(row_seg_model)
        lay_j.addWidget(QLabel("Source path (image or dir):"))
        row_seg_src = QHBoxLayout()
        self._seg_src = QLineEdit()
        self._seg_src.setText(cfg_j.source_path)
        self._seg_src.setToolTip("Изображение или папка с изображениями для обработки.")
        self._seg_src.setStyleSheet(_edit_style())
        row_seg_src.addWidget(self._seg_src, 1)
        btn_seg_src = SecondaryButton("Обзор…")
        btn_seg_src.setToolTip("Выбрать папку с изображениями (путь к файлу можно ввести вручную)")
        btn_seg_src.clicked.connect(lambda: _browse_seg_src())
        row_seg_src.addWidget(btn_seg_src)
        lay_j.addLayout(row_seg_src)
        lay_j.addWidget(QLabel("Output dir:"))
        row_seg_out = QHBoxLayout()
        self._seg_out = QLineEdit()
        self._seg_out.setText(cfg_j.output_dir)
        self._seg_out.setToolTip("Папка для сохранения вырезанных объектов.")
        self._seg_out.setStyleSheet(_edit_style())
        row_seg_out.addWidget(self._seg_out, 1)
        btn_seg_out = SecondaryButton("Обзор…")
        btn_seg_out.setToolTip("Выбрать папку для сохранения")
        btn_seg_out.clicked.connect(lambda: _browse_seg_out())
        row_seg_out.addWidget(btn_seg_out)
        lay_j.addLayout(row_seg_out)
        lay_j.addWidget(QLabel("Background:"))
        self._seg_bg = QComboBox()
        self._seg_bg.addItems(["black", "transparent"])
        self._seg_bg.setCurrentIndex(0 if cfg_j.background == "black" else 1)
        self._seg_bg.setToolTip("Фон вне маски: чёрный или прозрачный.")
        self._seg_bg.setStyleSheet(_edit_style())
        lay_j.addWidget(self._seg_bg)
        self._seg_crop = QCheckBox("Crop to bbox")
        self._seg_crop.setChecked(cfg_j.crop)
        self._seg_crop.setToolTip("Обрезать вывод по ограничивающему прямоугольнику объекта.")
        lay_j.addWidget(self._seg_crop)
        def _browse_seg_model() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Модель .pt", self._seg_model.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                self._seg_model.setText(path)
        def _browse_seg_src() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка с изображениями", self._seg_src.text())
            if path:
                self._seg_src.setText(path)
        def _browse_seg_out() -> None:
            path = QFileDialog.getExistingDirectory(self, "Папка для сохранения", self._seg_out.text())
            if path:
                self._seg_out.setText(path)
        def _save_j() -> None:
            save_seg_isolation_config(SegIsolationConfig(
                model_path=self._seg_model.text().strip(),
                source_path=self._seg_src.text().strip(),
                output_dir=self._seg_out.text().strip(),
                background=self._seg_bg.currentText(),
                crop=self._seg_crop.isChecked(),
            ))
            QMessageBox.information(self, "Сохранено", "Настройки Seg isolation сохранены.")
        def _run_j() -> None:
            _save_j()
            from app.features.segmentation_isolation.service import run_seg_isolation
            cfg = SegIsolationConfig(
                model_path=self._seg_model.text().strip(),
                source_path=self._seg_src.text().strip(),
                output_dir=self._seg_out.text().strip(),
                background=self._seg_bg.currentText(),
                crop=self._seg_crop.isChecked(),
            )
            try:
                n = run_seg_isolation(cfg)
                QMessageBox.information(self, "Seg isolation", f"Сохранено изображений: {n}.")
            except Exception as e:
                QMessageBox.critical(self, "Seg isolation", str(e))
        row_j_btn = QHBoxLayout()
        j_doc = SecondaryButton("Подробнее")
        j_doc.setToolTip("Документация по изоляции объектов сегментации.")
        j_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/isolating-segmentation-objects/"))
        row_j_btn.addWidget(j_doc)
        btn_j_apply = SecondaryButton("Применить настройки")
        btn_j_apply.setToolTip("Записать настройки в конфиг.")
        btn_j_apply.clicked.connect(_save_j)
        row_j_btn.addWidget(btn_j_apply)
        btn_j_run = SecondaryButton("Запустить изоляцию")
        btn_j_run.setToolTip("Сохранить настройки и выполнить вырезку объектов по маскам.")
        btn_j_run.clicked.connect(_run_j)
        row_j_btn.addWidget(btn_j_run)
        row_j_btn.addStretch()
        lay_j.addLayout(row_j_btn)
        main.addWidget(grp_j)

        # K. Validation
        grp_k = QGroupBox("K. Валидация модели")
        grp_k.setStyleSheet(f"QGroupBox {{ font-weight: bold; color: {t.text_primary}; }}")
        grp_k.setToolTip("Запуск валидации модели на датасете (метрики mAP и др.).")
        lay_k = QVBoxLayout(grp_k)
        cfg_k = load_validation_config()
        lay_k.addWidget(QLabel("Data YAML:"))
        row_val_data = QHBoxLayout()
        self._val_data = QLineEdit()
        self._val_data.setText(cfg_k.data_yaml)
        self._val_data.setToolTip("Путь к data.yaml датасета для валидации.")
        self._val_data.setStyleSheet(_edit_style())
        row_val_data.addWidget(self._val_data, 1)
        btn_val_data = SecondaryButton("Обзор…")
        btn_val_data.setToolTip("Выбрать файл data.yaml")
        btn_val_data.clicked.connect(lambda: _browse_val_data())
        row_val_data.addWidget(btn_val_data)
        lay_k.addLayout(row_val_data)
        lay_k.addWidget(QLabel("Weights path:"))
        row_val_weights = QHBoxLayout()
        self._val_weights = QLineEdit()
        self._val_weights.setText(cfg_k.weights_path)
        self._val_weights.setToolTip("Путь к весам модели .pt для оценки.")
        self._val_weights.setStyleSheet(_edit_style())
        row_val_weights.addWidget(self._val_weights, 1)
        btn_val_weights = SecondaryButton("Обзор…")
        btn_val_weights.setToolTip("Выбрать файл весов .pt")
        btn_val_weights.clicked.connect(lambda: _browse_val_weights())
        row_val_weights.addWidget(btn_val_weights)
        lay_k.addLayout(row_val_weights)
        def _browse_val_data() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "data.yaml", self._val_data.text(), "YAML (*.yaml);;Все (*.*)")
            if path:
                self._val_data.setText(path)
        def _browse_val_weights() -> None:
            path, _ = QFileDialog.getOpenFileName(self, "Веса .pt", self._val_weights.text(), "PyTorch (*.pt);;Все (*.*)")
            if path:
                self._val_weights.setText(path)
        def _save_k() -> None:
            save_validation_config(ModelValidationConfig(
                data_yaml=self._val_data.text().strip(),
                weights_path=self._val_weights.text().strip(),
            ))
            QMessageBox.information(self, "Сохранено", "Настройки валидации сохранены.")
        def _run_k() -> None:
            _save_k()
            from app.features.model_validation.service import run_validation
            cfg = ModelValidationConfig(
                data_yaml=self._val_data.text().strip(),
                weights_path=self._val_weights.text().strip(),
            )
            try:
                metrics = run_validation(cfg)
                msg = "Готово.\n" + "\n".join(f"{k}: {v:.4f}" for k, v in (metrics or {}).items())
                QMessageBox.information(self, "Валидация", msg)
            except Exception as e:
                QMessageBox.critical(self, "Валидация", str(e))
        row_k_btn = QHBoxLayout()
        k_doc = SecondaryButton("Подробнее")
        k_doc.setToolTip("Документация по оценке и анализу модели.")
        k_doc.clicked.connect(lambda: webbrowser.open("https://docs.ultralytics.com/ru/guides/model-evaluation-insights/"))
        row_k_btn.addWidget(k_doc)
        btn_k_apply = SecondaryButton("Применить настройки")
        btn_k_apply.setToolTip("Записать настройки валидации в конфиг.")
        btn_k_apply.clicked.connect(_save_k)
        row_k_btn.addWidget(btn_k_apply)
        btn_k_run = SecondaryButton("Запустить валидацию")
        btn_k_run.setToolTip("Сохранить настройки и выполнить model.val().")
        btn_k_run.clicked.connect(_run_k)
        row_k_btn.addWidget(btn_k_run)
        row_k_btn.addStretch()
        lay_k.addLayout(row_k_btn)
        main.addWidget(grp_k)

        main.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)

    def _export_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт конфигурации", str(Path.home()), "JSON (*.json);;Все файлы (*.*)"
        )
        if not path:
            return
        try:
            export_config_to_file(load_config(), Path(path))
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Экспорт", f"Конфигурация сохранена: {path}")
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Ошибка", str(e))

    def _import_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Импорт конфигурации", str(Path.home()), "JSON (*.json);;Все файлы (*.*)"
        )
        if not path:
            return
        try:
            merged = import_config_from_file(Path(path))
            save_config(merged)
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Импорт", "Конфигурация загружена и сохранена в приложение.")
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Ошибка", str(e))

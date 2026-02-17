"""
Entry point for Qt-based YOLO Desktop Studio UI.

Run: python main.py
Requires: pip install -r requirements.txt

Phase 1: opens main window with geometry persistence. No training/detection UI yet.
"""
from __future__ import annotations

import sys
import warnings

# PyTorch CUDA использует устаревший pynvml; предупреждение не исправить из приложения
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")

from app.ui.infrastructure import create_application, AppSettings, Container, TrainingSignals
from app.ui.infrastructure.application import run_application
from app.ui.shell import MainWindow


def main() -> None:
    app = create_application()
    settings = AppSettings()
    from app.ui.theme.manager import ThemeManager
    theme_manager = ThemeManager(settings)
    theme_manager.set_theme(settings.get_theme())

    container = Container()
    container.theme_manager = theme_manager
    training_signals = TrainingSignals()

    window = MainWindow(settings, container=container, signals=training_signals)
    window.show()

    run_application(app)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)

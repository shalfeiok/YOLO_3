"""
Feature modules (integrations): Albumentations, Comet, DVC, SageMaker;
K-Fold, Tuning, Export, SAHI; Seg isolation, Validation, Solutions, Guides launchers.

Each integration is an isolated module with domain, service, repository, ui.
See: https://docs.ultralytics.com/ru/integrations/
"""

from app.features.albumentations_integration.ui import build_albumentations_section
from app.features.comet_integration.ui import build_comet_section
from app.features.dvc_integration.ui import build_dvc_section
from app.features.guides_launchers.ui import build_guides_launchers_section
from app.features.hyperparameter_tuning.ui import build_tuning_section
from app.features.kfold_integration.ui import build_kfold_section
from app.features.model_export.ui import build_export_section
from app.features.model_validation.ui import build_validation_section
from app.features.sagemaker_integration.ui import build_sagemaker_section
from app.features.sahi_integration.ui import build_sahi_section
from app.features.segmentation_isolation.ui import build_seg_isolation_section
from app.features.ultralytics_solutions.ui import build_solutions_section

__all__ = [
    "build_albumentations_section",
    "build_comet_section",
    "build_dvc_section",
    "build_export_section",
    "build_guides_launchers_section",
    "build_kfold_section",
    "build_sagemaker_section",
    "build_sahi_section",
    "build_seg_isolation_section",
    "build_solutions_section",
    "build_tuning_section",
    "build_validation_section",
]

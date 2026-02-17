"""Ultralytics Solutions: Distance, Heatmap, ObjectCounter, RegionCounter, SpeedEstimator, TrackZone."""

from app.features.ultralytics_solutions.domain import SOLUTION_TYPES, SolutionsConfig
from app.features.ultralytics_solutions.repository import load_solutions_config, save_solutions_config
from app.features.ultralytics_solutions.service import run_solution
from app.features.ultralytics_solutions.ui import build_solutions_section

__all__ = [
    "SOLUTION_TYPES",
    "SolutionsConfig",
    "load_solutions_config",
    "save_solutions_config",
    "run_solution",
    "build_solutions_section",
]

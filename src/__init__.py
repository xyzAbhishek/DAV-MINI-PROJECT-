"""The Great Canteen Mystery - Core Analytics & Forecasting Package."""

from .data_cleaner import load_and_clean_canteen_data, CleaningReport
from .analyzer import (
    compute_kpis,
    compute_slot_summary,
    compute_item_summary,
    compute_daily_summary,
    compute_temp_item_correlations,
)
from .model import train_demand_models, predict_demand

__all__ = [
    "load_and_clean_canteen_data",
    "CleaningReport",
    "compute_kpis",
    "compute_slot_summary",
    "compute_item_summary",
    "compute_daily_summary",
    "compute_temp_item_correlations",
    "train_demand_models",
    "predict_demand",
]

"""Machine learning demand forecasting models for Canteen Sales."""

from dataclasses import dataclass
from typing import Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


SLOT_COLUMNS = [
    "Morning (8-11 AM)",
    "Lunch (11 AM-3 PM)",
    "Evening (3-7 PM)",
]


@dataclass
class ModelBundle:
    linear_model: LinearRegression
    rf_model: RandomForestRegressor
    feature_names: list
    metrics: Dict[str, Dict[str, float]]
    eval_df: pd.DataFrame


def prepare_slot_daily_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Build Date x TimeSlot dataset for demand forecasting."""
    slot_daily = (
        clean_df.groupby(["Date", "TimeSlot"])
        .agg(
            Footfall=("Footfall_Clean", "first"),
            Temp_C=("Temp_Clean", "first"),
            DayOfWeekNum=("DayOfWeekNum", "first"),
            Total_Units=("Qty", "sum"),
            Total_Revenue=("Revenue", "sum"),
        )
        .reset_index()
    )
    slot_daily["IsWeekend"] = slot_daily["DayOfWeekNum"].isin([5, 6]).astype(int)
    for slot in SLOT_COLUMNS:
        slot_daily[f"Slot_{slot}"] = (slot_daily["TimeSlot"] == slot).astype(int)
    return slot_daily


def train_demand_models(clean_df: pd.DataFrame, random_state: int = 42) -> ModelBundle:
    """Train Linear Regression and Random Forest models to predict slot-level unit demand."""
    df_feat = prepare_slot_daily_features(clean_df)
    feature_names = [
        "Footfall",
        "Temp_C",
        "DayOfWeekNum",
        "IsWeekend",
        "Slot_Morning (8-11 AM)",
        "Slot_Lunch (11 AM-3 PM)",
        "Slot_Evening (3-7 PM)",
    ]
    X = df_feat[feature_names]
    y = df_feat["Total_Units"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=random_state).fit(
        X_train, y_train
    )

    lr_pred = np.maximum(0, lr.predict(X_test))
    rf_pred = np.maximum(0, rf.predict(X_test))

    metrics = {
        "Linear Regression": {
            "R2": float(r2_score(y_test, lr_pred)),
            "MAE": float(mean_absolute_error(y_test, lr_pred)),
            "RMSE": float(root_mean_squared_error(y_test, lr_pred)),
        },
        "Random Forest": {
            "R2": float(r2_score(y_test, rf_pred)),
            "MAE": float(mean_absolute_error(y_test, rf_pred)),
            "RMSE": float(root_mean_squared_error(y_test, rf_pred)),
        },
    }

    eval_df = pd.DataFrame(
        {
            "Actual_Units": y_test.values,
            "LR_Predicted": np.round(lr_pred, 1),
            "RF_Predicted": np.round(rf_pred, 1),
        }
    )

    return ModelBundle(
        linear_model=lr,
        rf_model=rf,
        feature_names=feature_names,
        metrics=metrics,
        eval_df=eval_df,
    )


def predict_demand(
    bundle: ModelBundle,
    footfall: float,
    temp_c: float,
    day_of_week_num: int,
    time_slot: str,
    model_choice: str = "Random Forest",
) -> float:
    """Predict expected units sold for a given service window and day conditions."""
    if footfall <= 0:
        raise ValueError("Footfall must be a positive number.")
    if not (0 <= day_of_week_num <= 6):
        raise ValueError("day_of_week_num must be between 0 (Monday) and 6 (Sunday).")
    if time_slot not in SLOT_COLUMNS:
        raise ValueError(f"time_slot must be one of {SLOT_COLUMNS}")

    row = {
        "Footfall": float(footfall),
        "Temp_C": float(temp_c),
        "DayOfWeekNum": int(day_of_week_num),
        "IsWeekend": int(day_of_week_num in (5, 6)),
        "Slot_Morning (8-11 AM)": int(time_slot == "Morning (8-11 AM)"),
        "Slot_Lunch (11 AM-3 PM)": int(time_slot == "Lunch (11 AM-3 PM)"),
        "Slot_Evening (3-7 PM)": int(time_slot == "Evening (3-7 PM)"),
    }
    X_in = pd.DataFrame([row])[bundle.feature_names]
    model = bundle.rf_model if model_choice == "Random Forest" else bundle.linear_model
    pred = float(model.predict(X_in)[0])
    return max(0.0, round(pred, 1))

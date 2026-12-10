"""Statistical analysis and aggregation functions for Canteen Sales."""

from typing import Dict, Any
import pandas as pd
from scipy import stats


def compute_kpis(clean_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core KPIs from the cleaned canteen DataFrame."""
    if clean_df.empty:
        return {
            "transactions": 0,
            "total_units": 0,
            "total_revenue": 0.0,
            "avg_qty": 0.0,
            "median_qty": 0.0,
            "peak_hour": "N/A",
            "avg_daily_footfall": 0.0,
            "avg_temp_c": 0.0,
        }

    hour_units = clean_df.groupby("HourInt")["Qty"].sum()
    peak_hr = int(hour_units.idxmax())
    daily_meta = clean_df.groupby("Date").agg(
        footfall=("Footfall_Clean", "first"),
        temp=("Temp_Clean", "first"),
    )

    return {
        "transactions": int(len(clean_df)),
        "total_units": int(clean_df["Qty"].sum()),
        "total_revenue": float(clean_df["Revenue"].sum()),
        "avg_qty": float(clean_df["Qty"].mean()),
        "median_qty": float(clean_df["Qty"].median()),
        "peak_hour": f"{peak_hr:02d}:00 - {peak_hr + 1:02d}:00",
        "avg_daily_footfall": float(daily_meta["footfall"].mean()),
        "avg_temp_c": float(daily_meta["temp"].mean()),
    }


def compute_slot_summary(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions, units, average order size, and revenue by TimeSlot."""
    order = ["Morning (8-11 AM)", "Lunch (11 AM-3 PM)", "Evening (3-7 PM)"]
    summary = (
        clean_df.groupby("TimeSlot")
        .agg(
            Transactions=("Qty", "count"),
            Total_Units=("Qty", "sum"),
            Avg_Order_Qty=("Qty", "mean"),
            Median_Qty=("Qty", "median"),
            Total_Revenue=("Revenue", "sum"),
        )
        .reindex([s for s in order if s in clean_df["TimeSlot"].unique()])
        .reset_index()
    )
    return summary


def compute_item_summary(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate performance metrics by menu item."""
    return (
        clean_df.groupby("Item_Clean")
        .agg(
            Transactions=("Qty", "count"),
            Total_Units=("Qty", "sum"),
            Avg_Order_Qty=("Qty", "mean"),
            Unit_Price=("Price_Clean", "first"),
            Total_Revenue=("Revenue", "sum"),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index()
        .rename(columns={"Item_Clean": "Item"})
    )


def compute_daily_summary(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily totals alongside temperature, footfall, and day type."""
    return (
        clean_df.groupby(["Date", "DayType", "IsEventDay", "DayOfWeek", "DayOfWeekNum"])
        .agg(
            Temp_C=("Temp_Clean", "first"),
            Footfall=("Footfall_Clean", "first"),
            Transactions=("Qty", "count"),
            Total_Units=("Qty", "sum"),
            Total_Revenue=("Revenue", "sum"),
        )
        .reset_index()
        .sort_values("Date")
    )


def compute_temp_item_correlations(clean_df: pd.DataFrame, normal_days_only: bool = True) -> pd.DataFrame:
    """Compute Pearson correlation and p-value between daily Temp_C and each item's daily units."""
    subset = clean_df[~clean_df["IsEventDay"]] if normal_days_only else clean_df
    pivot = (
        subset.groupby(["Date", "Temp_Clean", "Item_Clean"])["Qty"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    rows = []
    for col in pivot.columns[2:]:
        if pivot[col].std() == 0:
            continue
        r, p = stats.pearsonr(pivot["Temp_Clean"], pivot[col])
        rows.append(
            {
                "Item": col,
                "Pearson_r": round(float(r), 4),
                "p_value": round(float(p), 4),
                "Significant (p<0.05)": bool(p < 0.05),
            }
        )
    return pd.DataFrame(rows).sort_values("Pearson_r")

"""Data loading, validation, cleaning, and anomaly detection for Canteen Sales."""

from dataclasses import dataclass
from typing import Tuple, Union, IO
import os
import pandas as pd
import numpy as np


REQUIRED_COLUMNS = {"Txn_Dt", "Time", "Item", "Qty", "Price(Rs)", "PayMode", "Temp_C", "foot fall"}


@dataclass
class CleaningReport:
    raw_rows: int
    after_dedup_rows: int
    duplicates_removed: int
    extreme_qty_outliers: int
    clean_rows: int
    temp_imputed: int
    footfall_imputed: int
    date_min: str
    date_max: str
    unique_days: int
    event_days: int


def _parse_time_str(val: object) -> pd.Timestamp:
    """Parse mixed time formats ('12.50', '08:31', '1:28 PM', '8:05 AM')."""
    s = str(val).strip()
    if "AM" in s.upper() or "PM" in s.upper():
        return pd.to_datetime(s, format="%I:%M %p")
    return pd.to_datetime(s.replace(".", ":"), format="%H:%M")


def _assign_time_slot(hour_int: int) -> str:
    """Assign canteen service window based on hour of day."""
    if hour_int < 11:
        return "Morning (8-11 AM)"
    if hour_int < 15:
        return "Lunch (11 AM-3 PM)"
    return "Evening (3-7 PM)"


def load_raw_dataset(source: Union[str, IO[bytes]], sheet_name: str = "Data") -> pd.DataFrame:
    """Load Excel (.xlsx/.xls) or CSV file with validation."""
    if isinstance(source, str):
        if not os.path.exists(source):
            raise FileNotFoundError(f"Dataset file not found: {source}")
        ext = os.path.splitext(source)[1].lower()
    else:
        name = getattr(source, "name", "")
        ext = os.path.splitext(name)[1].lower()

    if ext in (".xlsx", ".xls"):
        xl = pd.ExcelFile(source)
        target_sheet = sheet_name if sheet_name in xl.sheet_names else xl.sheet_names[0]
        df = xl.parse(target_sheet)
    elif ext == ".csv":
        df = pd.read_csv(source)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please upload .xlsx, .xls, or .csv.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df.columns = [str(c).strip() for c in df.columns]
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def load_and_clean_canteen_data(
    source: Union[str, IO[bytes]],
    qty_outlier_threshold: int = 100,
    event_footfall_threshold: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, CleaningReport]:
    """
    Load and clean the canteen dataset.

    Returns:
        raw_df: Raw DataFrame with stripped column names.
        clean_df: Cleaned DataFrame excluding duplicates and extreme Qty entry errors.
        outliers_df: DataFrame of extreme Qty outliers (Qty >= qty_outlier_threshold).
        report: CleaningReport dataclass summarizing all cleaning steps.
    """
    raw_df = load_raw_dataset(source)
    df = raw_df.copy()
    raw_rows = len(df)

    # 1. Parse mixed date formats ('2025/08/03', '01-08-2025', '05 Aug 2025')
    df["Date"] = pd.to_datetime(df["Txn_Dt"], format="mixed", dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"]).copy()

    # 2. Parse mixed time formats ('12.50', '08:31', '1:28 PM')
    parsed_t = df["Time"].apply(_parse_time_str)
    df["ParsedTime"] = parsed_t.dt.time
    df["HourInt"] = parsed_t.dt.hour
    df["HourDecimal"] = parsed_t.dt.hour + parsed_t.dt.minute / 60.0
    df["TimeSlot"] = df["HourInt"].apply(_assign_time_slot)
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["DayOfWeekNum"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeekNum"].isin([5, 6])

    # 3. Standardize Item, Price, PayMode
    df["Item_Clean"] = df["Item"].astype(str).str.strip().str.title()
    df["Price_Clean"] = (
        df["Price(Rs)"]
        .astype(str)
        .str.replace("Rs", "", case=False, regex=False)
        .str.strip()
    )
    df["Price_Clean"] = pd.to_numeric(df["Price_Clean"], errors="coerce")
    df["Qty"] = pd.to_numeric(df["Qty"], errors="coerce")
    df = df.dropna(subset=["Qty", "Price_Clean"]).copy()
    df["Qty"] = df["Qty"].astype(int)

    pay_map = {
        "upi": "UPI",
        "gpay": "UPI (GPay)",
        "cash": "Cash",
        "card": "Card",
        "debit card": "Card (Debit)",
    }
    df["PayMode_Clean"] = (
        df["PayMode"].astype(str).str.strip().str.lower().map(pay_map).fillna("Other")
    )

    # 4. Recover day-level Temp_C and foot fall ('?', '-', NaN -> same-day valid value)
    temp_num = pd.to_numeric(df["Temp_C"], errors="coerce")
    ff_num = pd.to_numeric(df["foot fall"], errors="coerce")
    temp_missing_before = int(temp_num.isna().sum())
    ff_missing_before = int(ff_num.isna().sum())

    df["Temp_Clean"] = temp_num.groupby(df["Date"]).transform(lambda s: s.fillna(s.median()))
    df["Footfall_Clean"] = ff_num.groupby(df["Date"]).transform(lambda s: s.fillna(s.median()))
    df["Temp_Clean"] = df["Temp_Clean"].fillna(df["Temp_Clean"].median())
    df["Footfall_Clean"] = df["Footfall_Clean"].fillna(df["Footfall_Clean"].median())

    # 5. Deduplicate exact & re-entered near-duplicate transactions
    dedup_df = df.drop_duplicates(
        subset=["Date", "ParsedTime", "Item_Clean", "Qty"], keep="first"
    ).copy()
    after_dedup_rows = len(dedup_df)
    duplicates_removed = raw_rows - after_dedup_rows

    # 6. Flag Event Days vs Normal Days & separate extreme Qty entry errors
    dedup_df["IsEventDay"] = dedup_df["Footfall_Clean"] > event_footfall_threshold
    dedup_df["DayType"] = np.where(dedup_df["IsEventDay"], "Event / Fest Day", "Normal Day")
    dedup_df["Revenue"] = dedup_df["Qty"] * dedup_df["Price_Clean"]

    outliers_df = dedup_df[dedup_df["Qty"] >= qty_outlier_threshold].copy()
    clean_df = dedup_df[dedup_df["Qty"] < qty_outlier_threshold].copy()

    event_days_count = int(clean_df.loc[clean_df["IsEventDay"], "Date"].nunique())
    report = CleaningReport(
        raw_rows=raw_rows,
        after_dedup_rows=after_dedup_rows,
        duplicates_removed=duplicates_removed,
        extreme_qty_outliers=len(outliers_df),
        clean_rows=len(clean_df),
        temp_imputed=temp_missing_before,
        footfall_imputed=ff_missing_before,
        date_min=clean_df["Date"].min().strftime("%Y-%m-%d"),
        date_max=clean_df["Date"].max().strftime("%Y-%m-%d"),
        unique_days=int(clean_df["Date"].nunique()),
        event_days=event_days_count,
    )
    return raw_df, clean_df, outliers_df, report

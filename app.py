"""Streamlit Web Application: The Great Canteen Mystery - Demand Analytics & Forecasting."""

import os
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import streamlit as st

from src.data_cleaner import load_and_clean_canteen_data
from src.analyzer import (
    compute_kpis,
    compute_slot_summary,
    compute_item_summary,
    compute_daily_summary,
    compute_temp_item_correlations,
)
from src.model import train_demand_models, predict_demand, SLOT_COLUMNS


st.set_page_config(
    page_title="The Great Canteen Mystery | Analytics & Forecasting",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean modern cards
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 0.9rem 1rem;
        border-radius: 0.75rem;
    }
    .insight-box {
        background-color: #f0f9ff;
        border-left: 4px solid #0284c7;
        padding: 0.9rem 1.1rem;
        border-radius: 0.4rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_DATASET = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
    "01_The_Great_Canteen_Mystery.xlsx",
)


@st.cache_data(show_spinner=False)
def _load_cached_from_path(path: str, qty_thresh: int, event_thresh: int):
    return load_and_clean_canteen_data(
        path, qty_outlier_threshold=qty_thresh, event_footfall_threshold=event_thresh
    )


def main():
    st.title("🍽️ The Great Canteen Mystery: Demand Analytics & Forecasting")
    st.caption(
        "Uncovering why canteen stock runs out at odd hours — end-to-end data cleaning, "
        "statistical exploration, and Scikit-learn demand forecasting."
    )

    # Sidebar: Dataset upload & global filters
    st.sidebar.header("1. Dataset Source")
    uploaded_file = st.sidebar.file_uploader(
        "Upload custom canteen dataset (.xlsx or .csv)",
        type=["xlsx", "xls", "csv"],
        help="Leave empty to use the default 45-day college canteen dataset.",
    )

    qty_thresh = st.sidebar.slider(
        "Extreme Qty Outlier Threshold",
        min_value=50,
        max_value=300,
        value=100,
        step=10,
        help="Transactions with Qty >= threshold are flagged as data-entry/bulk outliers.",
    )
    event_thresh = st.sidebar.slider(
        "Event Day Footfall Threshold",
        min_value=600,
        max_value=1500,
        value=1000,
        step=50,
    )

    try:
        if uploaded_file is not None:
            raw_df, clean_df, outliers_df, report = load_and_clean_canteen_data(
                uploaded_file,
                qty_outlier_threshold=qty_thresh,
                event_footfall_threshold=event_thresh,
            )
            st.sidebar.success(f"Loaded custom file: {uploaded_file.name}")
        else:
            raw_df, clean_df, outliers_df, report = _load_cached_from_path(
                DEFAULT_DATASET, qty_thresh, event_thresh
            )
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    # Sidebar filters
    st.sidebar.header("2. Filter Transactions")
    min_d = clean_df["Date"].min().date()
    max_d = clean_df["Date"].max().date()
    date_range = st.sidebar.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    else:
        start_d, end_d = pd.to_datetime(min_d), pd.to_datetime(max_d)

    all_slots = [s for s in SLOT_COLUMNS if s in clean_df["TimeSlot"].unique()]
    sel_slots = st.sidebar.multiselect("Time Slot", options=all_slots, default=all_slots)

    all_items = sorted(clean_df["Item_Clean"].unique())
    sel_items = st.sidebar.multiselect("Menu Items", options=all_items, default=all_items)

    all_pay = sorted(clean_df["PayMode_Clean"].unique())
    sel_pay = st.sidebar.multiselect("Payment Mode", options=all_pay, default=all_pay)

    day_type_opt = st.sidebar.radio("Day Type", ["All Days", "Normal Days Only", "Event Days Only"])
    search_text = st.sidebar.text_input("Search Item or Remarks", placeholder="e.g. Biryani, verified...")

    # Apply filters
    mask = (
        (clean_df["Date"] >= start_d)
        & (clean_df["Date"] <= end_d)
        & (clean_df["TimeSlot"].isin(sel_slots))
        & (clean_df["Item_Clean"].isin(sel_items))
        & (clean_df["PayMode_Clean"].isin(sel_pay))
    )
    if day_type_opt == "Normal Days Only":
        mask &= ~clean_df["IsEventDay"]
    elif day_type_opt == "Event Days Only":
        mask &= clean_df["IsEventDay"]

    filtered_df = clean_df[mask].copy()
    if search_text.strip():
        q = search_text.strip().lower()
        item_match = filtered_df["Item_Clean"].str.lower().str.contains(q, na=False)
        rem_match = filtered_df["Remarks"].astype(str).str.lower().str.contains(q, na=False)
        filtered_df = filtered_df[item_match | rem_match]

    # Top KPIs
    kpis = compute_kpis(filtered_df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clean Transactions", f"{kpis['transactions']:,}", f"-{report.duplicates_removed} dups removed")
    c2.metric("Total Units Sold", f"{kpis['total_units']:,}", f"Avg {kpis['avg_qty']:.2f} / order")
    c3.metric("Total Revenue", f"₹{kpis['total_revenue']:,.0f}")
    c4.metric("Peak Hour", kpis["peak_hour"])
    c5.metric("Event Days (>1k footfall)", f"{report.event_days} days", f"of {report.unique_days} days")

    if filtered_df.empty:
        st.warning("No transactions match your current filter selection. Adjust the sidebar filters.")
        st.stop()

    # Main Navigation Tabs
    tab_dash, tab_mystery, tab_dist, tab_ml, tab_data = st.tabs(
        [
            "📊 Overview Dashboard",
            "🔍 Canteen Mystery Analysis",
            "📈 Distributions (Hist / Box / KDE)",
            "🤖 ML Demand Forecaster",
            "🗂️ Dataset & Downloads",
        ]
    )

    # TAB 1: Overview Dashboard
    with tab_dash:
        col_left, col_right = st.columns(2)

        with col_left:
            hourly = (
                filtered_df.groupby("HourInt")
                .agg(Units=("Qty", "sum"), Transactions=("Qty", "count"), Revenue=("Revenue", "sum"))
                .reset_index()
            )
            fig_hr = px.bar(
                hourly,
                x="HourInt",
                y="Units",
                color="Revenue",
                color_continuous_scale="Teal",
                title="Hourly Demand Surge (Units Sold by Hour)",
                labels={"HourInt": "Hour of Day (24h)", "Units": "Total Units Sold"},
                hover_data=["Transactions", "Revenue"],
            )
            fig_hr.update_layout(xaxis=dict(dtick=1))
            st.plotly_chart(fig_hr, use_container_width=True)

        with col_right:
            item_sum = compute_item_summary(filtered_df)
            fig_item = px.bar(
                item_sum.sort_values("Total_Revenue"),
                x="Total_Revenue",
                y="Item",
                orientation="h",
                color="Total_Units",
                color_continuous_scale="Sunset",
                title="Menu Item Revenue & Unit Volume",
                labels={"Total_Revenue": "Revenue (₹)", "Item": "Menu Item"},
            )
            st.plotly_chart(fig_item, use_container_width=True)

        daily_sum = compute_daily_summary(filtered_df)
        fig_daily = px.line(
            daily_sum,
            x="Date",
            y="Total_Units",
            markers=True,
            color="DayType",
            title="Daily Units Sold Over 45 Days (Normal vs. Event / Fest Days)",
            labels={"Total_Units": "Daily Units Sold"},
        )
        st.plotly_chart(fig_daily, use_container_width=True)

        c_pay, c_slot = st.columns(2)
        with c_pay:
            pay_counts = filtered_df["PayMode_Clean"].value_counts().reset_index()
            pay_counts.columns = ["PayMode", "Transactions"]
            fig_pay = px.pie(
                pay_counts,
                names="PayMode",
                values="Transactions",
                hole=0.45,
                title="Payment Mode Share",
            )
            st.plotly_chart(fig_pay, use_container_width=True)

        with c_slot:
            slot_sum = compute_slot_summary(filtered_df)
            st.subheader("Service Window Breakdown")
            st.dataframe(
                slot_sum.style.format(
                    {"Avg_Order_Qty": "{:.2f}", "Total_Revenue": "₹{:,.0f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    # TAB 2: Canteen Mystery Analysis
    with tab_mystery:
        st.markdown(
            """
            <div class="insight-box">
            <b>The Mystery Solved:</b> Why does stock run out at odd hours when the manager insists Lunch is busiest?<br>
            1. <b>Evening Snacks (3–7 PM)</b> actually have the <b>highest average order size</b> (3.92 units/order vs. 3.65 at Lunch), led by 4 PM Tea & Puff rushes.<br>
            2. <b>3 Event/Fest Days</b> (footfall &gt; 1,700) drive <b>7× normal daily volume</b> (~366 units/day vs. ~51 on normal days).<br>
            3. <b>3 Extreme Outliers</b> (Qty 100, 200, 400 on normal-footfall days) are data-entry/decimal errors that distort raw averages.
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            pivot_slot_item = pd.pivot_table(
                filtered_df,
                values="Qty",
                index="Item_Clean",
                columns="TimeSlot",
                aggfunc="sum",
                fill_value=0,
            )
            fig_heat = px.imshow(
                pivot_slot_item,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="YlGnBu",
                title="Menu Specialization by Time Slot (Total Units)",
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with col_b:
            daily_all = compute_daily_summary(filtered_df)
            fig_ff = px.scatter(
                daily_all,
                x="Footfall",
                y="Total_Units",
                color="DayType",
                size="Total_Revenue",
                hover_data=["Date", "Temp_C"],
                title="Campus Footfall vs. Daily Canteen Demand",
            )
            st.plotly_chart(fig_ff, use_container_width=True)

        st.subheader("Temperature Sensitivity on Normal Days (Pearson Correlation)")
        corr_df = compute_temp_item_correlations(filtered_df, normal_days_only=True)
        st.dataframe(corr_df, use_container_width=True, hide_index=True)

    # TAB 3: Distributions (Histogram, Box plot, KDE)
    with tab_dist:
        st.subheader("Distribution Analysis: Histogram, Box Plot & KDE")
        dist_var = st.selectbox(
            "Select Numeric Feature",
            options=["Qty", "Revenue", "HourDecimal", "Temp_Clean", "Footfall_Clean"],
            index=0,
        )

        fig_dist, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        sns.set_style("whitegrid")

        sns.histplot(filtered_df[dist_var], bins=20, kde=False, ax=axes[0], color="#0284c7")
        axes[0].set_title(f"Histogram of {dist_var}")

        sns.boxplot(data=filtered_df, x="TimeSlot", y=dist_var, ax=axes[1], palette="Set2")
        axes[1].set_title(f"Box Plot of {dist_var} by Time Slot")
        axes[1].tick_params(axis="x", rotation=15)

        sns.kdeplot(data=filtered_df, x=dist_var, hue="DayType", fill=True, ax=axes[2])
        axes[2].set_title(f"KDE Density of {dist_var} (Normal vs. Event)")

        plt.tight_layout()
        st.pyplot(fig_dist)

    # TAB 4: ML Demand Forecaster
    with tab_ml:
        st.subheader("🤖 Slot-Level Demand Forecasting (Scikit-Learn)")
        st.write(
            "Trained on **Date × TimeSlot** aggregates using Footfall, Temperature (°C), "
            "Day of Week, Weekend flag, and Service Window."
        )

        bundle = train_demand_models(clean_df)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("**Linear Regression (Test Set)**")
            lr_m = bundle.metrics["Linear Regression"]
            st.write(f"- **R² Score:** `{lr_m['R2']:.3f}` | **MAE:** `{lr_m['MAE']:.2f}` units | **RMSE:** `{lr_m['RMSE']:.2f}`")
        with m_col2:
            st.markdown("**Random Forest Regressor (Test Set)**")
            rf_m = bundle.metrics["Random Forest"]
            st.write(f"- **R² Score:** `{rf_m['R2']:.3f}` | **MAE:** `{rf_m['MAE']:.2f}` units | **RMSE:** `{rf_m['RMSE']:.2f}`")

        st.divider()
        st.markdown("### Interactive Stockout-Prevention Predictor")
        p1, p2, p3, p4, p5 = st.columns(5)
        in_ff = p1.number_input("Expected Footfall", min_value=50, max_value=3000, value=480, step=20)
        in_temp = p2.number_input("Temperature (°C)", min_value=10.0, max_value=45.0, value=28.0, step=0.5)
        days_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
        in_day = p3.selectbox("Day of Week", options=list(days_map.keys()), index=2)
        in_slot = p4.selectbox("Service Window", options=SLOT_COLUMNS, index=1)
        in_model = p5.selectbox("Model", options=["Random Forest", "Linear Regression"], index=0)

        pred_units = predict_demand(bundle, in_ff, in_temp, days_map[in_day], in_slot, in_model)
        safety_buffer = round(pred_units * 1.15, 0)
        st.success(
            f"**Predicted Demand for {in_slot}:** `{pred_units:.1f} units`  |  "
            f"**Recommended Stock (with 15% safety buffer):** `{int(safety_buffer)} units`"
        )

        fig_eval = px.scatter(
            bundle.eval_df,
            x="Actual_Units",
            y="RF_Predicted" if in_model == "Random Forest" else "LR_Predicted",
            title=f"Test Set: Actual vs. Predicted Units ({in_model})",
            labels={"Actual_Units": "Actual Units Sold", "RF_Predicted": "Predicted Units", "LR_Predicted": "Predicted Units"},
        )
        max_val = max(bundle.eval_df["Actual_Units"].max(), 1)
        fig_eval.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="red"))
        st.plotly_chart(fig_eval, use_container_width=True)

    # TAB 5: Dataset Preview & Downloads
    with tab_data:
        st.subheader("Data Cleaning Audit Summary")
        st.write(
            f"- **Raw Rows:** {report.raw_rows} → **After Deduplication:** {report.after_dedup_rows} "
            f"(`{report.duplicates_removed}` duplicate/re-entered rows removed)\n"
            f"- **Extreme Qty Outliers Separated (`Qty >= {qty_thresh}`):** {report.extreme_qty_outliers}\n"
            f"- **Final Clean Rows:** {report.clean_rows} across **{report.unique_days} days** "
            f"({report.date_min} to {report.date_max})\n"
            f"- **Imputed Missing/Invalid Values:** {report.temp_imputed} `Temp_C`, {report.footfall_imputed} `foot fall`"
        )

        view_choice = st.radio(
            "Preview Table",
            ["Cleaned Data", "Flagged Extreme Outliers", "Raw Data"],
            horizontal=True,
        )
        if view_choice == "Cleaned Data":
            st.dataframe(filtered_df, use_container_width=True, height=360)
        elif view_choice == "Flagged Extreme Outliers":
            st.dataframe(outliers_df, use_container_width=True, height=220)
        else:
            st.dataframe(raw_df, use_container_width=True, height=360)

        # Downloads
        d1, d2 = st.columns(2)
        with d1:
            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Filtered Cleaned Data (CSV)",
                data=csv_bytes,
                file_name="cleaned_canteen_sales.csv",
                mime="text/csv",
            )
        with d2:
            summary_buf = io.StringIO()
            summary_buf.write("THE GREAT CANTEEN MYSTERY - SUMMARY REPORT\n")
            summary_buf.write("=" * 48 + "\n")
            summary_buf.write(f"Date Range: {report.date_min} to {report.date_max} ({report.unique_days} days)\n")
            summary_buf.write(f"Filtered Transactions: {kpis['transactions']}\n")
            summary_buf.write(f"Total Units Sold: {kpis['total_units']}\n")
            summary_buf.write(f"Total Revenue: Rs {kpis['total_revenue']:,.2f}\n")
            summary_buf.write(f"Peak Hour: {kpis['peak_hour']}\n\n")
            summary_buf.write("TIME SLOT SUMMARY:\n")
            summary_buf.write(compute_slot_summary(filtered_df).to_string(index=False))
            st.download_button(
                "⬇️ Download Summary Report (TXT)",
                data=summary_buf.getvalue().encode("utf-8"),
                file_name="canteen_summary_report.txt",
                mime="text/plain",
            )


if __name__ == "__main__":
    main()

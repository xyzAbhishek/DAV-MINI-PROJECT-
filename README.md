# The Great Canteen Mystery: Demand Analytics & Stockout-Prevention System

A complete college-level Python Data Analytics, Machine Learning, and Streamlit Web Application built around **`01_The_Great_Canteen_Mystery.xlsx`** (45 days of college canteen sales, 945 raw records).

## Problem Statement
The canteen manager believes *"lunch is our busiest time"*, yet stock keeps running out at odd hours. This project cleans mixed-format transaction logs, separates data-entry errors from genuine campus event surges, uncovers time-slot and weather-driven ordering patterns, and forecasts service-window demand using Scikit-learn.

## Key Findings
- **Data Cleaning (`945 -> 900 -> 897` rows):** Standardized 3 date formats, 3 time formats, inconsistent item casing/spaces, `Rs` price prefixes, and 10 payment-mode variants; recovered missing/`?`/`-` daily `Temp_C` and `foot fall` values from same-day records; removed 45 duplicate/re-entered transactions; and isolated 3 extreme quantity errors (`Biryani 400`, `Coffee 200`, `Coffee 100` on normal-footfall days).
- **The Evening Surge:** While Lunch (`11 AM–3 PM`) leads in total transactions (`456`) and revenue (`₹1,35,991`), **Evening (`3–7 PM`)** has the **highest average order size** (`3.92` units/order vs. `3.65` at Lunch), driven by `4 PM` Tea (`357` units) and Puff (`311` units) rushes.
- **Event / Fest Days:** Three high-footfall days (`2025-07-13`, `2025-07-14`, `2025-07-31` with `1,727–1,780` footfall) generated `~7×` normal daily unit demand (`366` vs. `51.3` units/day).
- **Footfall & Weather Drivers:** Campus footfall strongly predicts daily units sold (`r = 0.903`, `R² = 0.816`). On normal days, cooler temperatures increase Tea demand (`r = -0.317, p = 0.041`), while warmer temperatures increase Puff demand (`r = +0.421, p = 0.0056`).

## Project Structure
```text
canteen-mystery-project/
├── app.py                              # Standalone Streamlit web application
├── project.ipynb                       # Complete 17-section Jupyter Notebook
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── data/
│   └── 01_The_Great_Canteen_Mystery.xlsx
└── src/
    ├── __init__.py
    ├── data_cleaner.py                 # Validation, cleaning, imputation & outlier isolation
    ├── analyzer.py                     # KPIs, slot/item aggregations & correlations
    └── model.py                        # Scikit-learn Linear Regression & Random Forest
```

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

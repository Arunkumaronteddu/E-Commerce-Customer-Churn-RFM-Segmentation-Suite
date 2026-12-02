# RetentionIQ — E-Commerce Customer Churn & RFM Segmentation Suite

An end-to-end **E-Commerce Customer Churn Prediction, RFM Segmentation, Cohort Retention, and Retention ROI Simulation** platform built with Python, SQLite window-function analytics, scikit-learn, Plotly, and Streamlit.

---

## 1. Business Problem
Acquiring a new e-commerce customer costs 5–7x more than retaining an existing buyer, yet growth teams often lack a unified view of **who is slipping away**, **how much forward revenue is at risk**, and **what discount/outreach budget generates positive net ROI**.

**RetentionIQ** solves this end-to-end by:
1. Ingesting and cleaning messy raw transaction logs into a relational SQLite warehouse (`data/ecommerce.db`).
2. Computing **Recency, Frequency, Monetary (RFM)** metrics, **12-month Acquisition Cohort Retention**, and **Rule-Based + K-Means Customer Segments** via SQL window functions and clustering.
3. Training leakage-free, probability-calibrated **Logistic Regression** and **Random Forest** churn models to score 90-day churn probability (`0–100%`) and 12-month forward `predicted_ltv` per customer.
4. Delivering an executive dark-mode **Streamlit + Plotly** dashboard with a dynamic **Retention Strategy ROI Simulator**.

---

## 2. Project Architecture

```text
Project/
├── .streamlit/
│   └── config.toml              # Dark-mode executive Streamlit theme
├── data/
│   ├── raw_transactions.csv     # 127,298 synthetic messy rows across 5,000 customers (24 months)
│   └── ecommerce.db             # SQLite warehouse (clean_transactions, customer_rfm, cohort_retention, customer_predictions)
├── models/
│   ├── churn_artifacts.joblib   # Trained calibrated models, feature importances, ROC metrics
│   └── metadata.json            # Model evaluation & portfolio summary
├── src/
│   ├── __init__.py
│   ├── utils.py                 # Paths, color palettes, currency formatters, Plotly theme
│   ├── generate_data.py         # Synthetic e-commerce dataset generator with realistic anomalies
│   ├── pipeline.py              # SQLite ingestion, SQL deduplication/cleaning, window-function RFM/cohorts & K-Means
│   └── model.py                 # Temporal cutoff feature extraction, calibrated ML training, LTV & ROI simulator
├── app.py                       # 4-tab dark-mode Streamlit executive dashboard
├── requirements.txt
└── README.md
```

---

## 3. Methodology

### A. Synthetic Messy Data & SQL Cleaning Pipeline (`src/generate_data.py`, `src/pipeline.py`)
- **Dataset Scale:** `127,298` raw transaction lines spanning 24 months (`2024-12-01` to `2026-11-30`) across `5,000` unique customers and 6 product categories.
- **Injected Anomalies:**
  - `5,343` rows with missing `CustomerID` (guest/unlinked checkouts)
  - `8,414` return/cancellation rows (`Quantity < 0`, `C`-prefixed invoices)
  - `3,068` exact duplicate invoice lines
  - `505` invalid `UnitPrice <= 0` rows
- **SQLite Window-Function Transformations:**
  - **Deduplication (`ROW_NUMBER() OVER (PARTITION BY ...)`):** Strips `2,936` duplicate valid lines while retaining `7,869` valid return records to net revenue accurately (`118,527` clean rows, `$15.13M` total net revenue).
  - **RFM Computation (`MIN/MAX OVER`, `NTILE(5) OVER`):** Computes Recency (days since last completed order), Frequency (distinct completed orders), Monetary (net revenue after returns), return rate, category diversity, and 1–5 RFM quintile scores.
  - **Cohort Retention Matrix (`MIN(order_month) OVER`, `MAX(...) OVER`):** Tracks monthly acquisition cohorts across Months 0–12.
  - **Segmentation (Rule-Based + K-Means):** Standardizes log-transformed RFM features (`StandardScaler` + 5-cluster `KMeans`, silhouette score `0.3957`) alongside interpretable RFM rules to classify customers into *Champions*, *Loyal Customers*, *New Customers*, *At-Risk High Value*, and *Hibernating*.

### B. Leakage-Free Churn Modeling & ROI Simulation (`src/model.py`)
- **Churn Definition:** No completed purchase in a 90-day window.
- **Temporal Cutoff Split (Zero Data Leakage):** Features (`recency_days`, `frequency`, `monetary`, `avg_order_value`, `tenure_days`, `purchase_velocity`, `avg_interpurchase_days`, `return_rate`, `category_diversity`, `orders_last_90d`, `recent_90d_spend_ratio`) are extracted strictly up to `T_cutoff = T_max - 90 days` (`2026-09-01`), while the binary churn target is observed in `(T_cutoff, T_max]`.
- **Calibrated Classifiers (80/20 Stratified Holdout, 5-fold CV calibration):**
  - **Calibrated Random Forest (Isotonic):** ROC-AUC **0.8928**, Precision **84.24%**, Recall **85.01%**, F1 **0.8462**, Brier Score **0.1260**
  - **Calibrated Logistic Regression (Sigmoid):** ROC-AUC **0.8738**, Precision **83.51%**, Recall **85.19%**, F1 **0.8434**, Brier Score **0.1386**
- **Retention ROI Engine:** For any target segment, discount %, outreach cost per user, and expected win-back rate, computes:
  - `Expected Revenue at Risk = sum(predicted_ltv * churn_probability)`
  - `Gross Recovered = Expected Revenue at Risk * winback_rate`
  - `Total Cost = (Gross Recovered * discount_pct) + (targeted_customers * cost_per_user)`
  - `Net Profit = Gross Recovered - Total Cost` and `ROI % = (Net Profit / Total Cost) * 100`

---

## 4. Key Findings
1. **Concentrated Revenue Risk in At-Risk High Value:** Across `5,000` customers (`$8.15M` total 12M predicted LTV, `$3.12M` total revenue at risk), **1,683 At-Risk High Value customers** average `$3,707` in historical net spend and `84.8%` churn probability—representing **`$1.53M` in expected revenue at risk** (`49.0%` of total portfolio risk).
2. **Primary Behavioral Churn Drivers:** Random Forest driver attribution shows churn is governed most strongly by **Days Since Last Purchase (`22.7%`)**, **90-Day Spend Momentum Ratio (`16.7%`)**, **Orders in Prior 90 Days (`10.6%`)**, and **Product Return Rate (`10.2%`)** (while Logistic Regression highlights Recency `34.0%` and Return Rate `22.8%`).
3. **Cohort Retention Curve:** Average retention drops from `100%` at Month 0 to `43.8%` at Month 1, stabilizes near `37.8%` at Month 3 and `39.0%` at Month 6, and settles at `29.2%` by Month 12—highlighting the critical post-Month-1 onboarding window.
4. **High-Leverage Retention ROI:** Targeting *At-Risk High Value* (`1,683` users) with a **15% discount**, **$5 outreach cost/user**, and **25% expected win-back rate** yields **`$381.9K` gross recovered revenue**, **`$65.7K` total cost**, **`$316.2K` net profit**, and **`481.3%` ROI** (break-even win-back rate: `0.65%`).

---

## 5. Quickstart & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate messy synthetic dataset (127K+ rows, 5,000 customers, 24 months)
python -m src.generate_data

# 3. Run SQLite cleaning, window-function RFM/cohorts, and K-Means segmentation
python -m src.pipeline

# 4. Train calibrated churn models and score customer LTV & churn risk
python -m src.model

# 5. Launch the interactive executive dashboard
python -m streamlit run app.py
```

### Dashboard Tabs
1. **Executive Overview:** KPI summary cards, 24-month net revenue trend with 3-month moving average, segment treemap, and category revenue breakdown.
2. **RFM & Cohort Analysis:** Toggleable 3D/2D RFM scatter plot, segment breakdown table, churn probability boxplots, and annotated Months 0–12 cohort retention heatmap.
3. **Churn Risk & Drivers:** Model performance comparison (ROC-AUC, Precision/Recall, Brier Score), ROC curve overlay, driver attribution chart, and searchable/sortable at-risk high-LTV customer table with CSV export.
4. **Retention Strategy Simulator:** Interactive controls for Target Segment, Offer Discount %, Campaign Cost/User, and Expected Win-Back Rate with economics waterfall, sensitivity curve, and cross-segment ROI comparison.

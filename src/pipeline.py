"""Data ingestion, SQL cleaning, SQL window-function RFM & cohort pipeline, and segmentation."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils import DB_PATH, RAW_DATA_PATH


SQL_CREATE_CLEAN_TRANSACTIONS = """
DROP TABLE IF EXISTS clean_transactions;

CREATE TABLE clean_transactions AS
WITH filtered_raw AS (
    SELECT
        TRIM(InvoiceNo) AS InvoiceNo,
        TRIM(StockCode) AS StockCode,
        TRIM(Description) AS Description,
        TRIM(Category) AS Category,
        CAST(Quantity AS INTEGER) AS Quantity,
        datetime(InvoiceDate) AS InvoiceDate,
        CAST(UnitPrice AS REAL) AS UnitPrice,
        TRIM(CustomerID) AS CustomerID,
        TRIM(Country) AS Country,
        ROW_NUMBER() OVER (
            PARTITION BY
                TRIM(InvoiceNo),
                TRIM(StockCode),
                CAST(Quantity AS INTEGER),
                datetime(InvoiceDate),
                CAST(UnitPrice AS REAL),
                TRIM(CustomerID)
            ORDER BY rowid
        ) AS dup_rn
    FROM raw_transactions
    WHERE CustomerID IS NOT NULL
      AND TRIM(CustomerID) <> ''
      AND CAST(UnitPrice AS REAL) > 0
      AND CAST(Quantity AS INTEGER) <> 0
)
SELECT
    InvoiceNo,
    StockCode,
    Description,
    Category,
    Quantity,
    InvoiceDate,
    strftime('%Y-%m-01', InvoiceDate) AS order_month,
    UnitPrice,
    ROUND(Quantity * UnitPrice, 2) AS line_revenue,
    CASE
        WHEN Quantity < 0 OR InvoiceNo LIKE 'C%' THEN 1
        ELSE 0
    END AS is_return,
    CustomerID,
    Country
FROM filtered_raw
WHERE dup_rn = 1;

CREATE INDEX IF NOT EXISTS idx_clean_cust_date ON clean_transactions(CustomerID, InvoiceDate);
CREATE INDEX IF NOT EXISTS idx_clean_month ON clean_transactions(order_month);
"""


SQL_COMPUTE_RFM_BASE = """
DROP TABLE IF EXISTS customer_rfm_base;

CREATE TABLE customer_rfm_base AS
WITH snapshot AS (
    SELECT datetime(MAX(InvoiceDate), '+1 day') AS snapshot_date
    FROM clean_transactions
    WHERE is_return = 0
),
customer_category_rank AS (
    SELECT
        CustomerID,
        Category,
        SUM(CASE WHEN is_return = 0 THEN line_revenue ELSE 0 END) AS cat_spend,
        ROW_NUMBER() OVER (
            PARTITION BY CustomerID
            ORDER BY SUM(CASE WHEN is_return = 0 THEN line_revenue ELSE 0 END) DESC, Category ASC
        ) AS cat_rn
    FROM clean_transactions
    GROUP BY CustomerID, Category
),
customer_country_rank AS (
    SELECT
        CustomerID,
        Country,
        ROW_NUMBER() OVER (
            PARTITION BY CustomerID
            ORDER BY COUNT(*) DESC, Country ASC
        ) AS ctry_rn
    FROM clean_transactions
    GROUP BY CustomerID, Country
),
tx_enriched AS (
    SELECT
        ct.*,
        MIN(CASE WHEN ct.is_return = 0 THEN ct.InvoiceDate END) OVER (PARTITION BY ct.CustomerID) AS first_purchase_date,
        MAX(CASE WHEN ct.is_return = 0 THEN ct.InvoiceDate END) OVER (PARTITION BY ct.CustomerID) AS last_purchase_date
    FROM clean_transactions ct
),
customer_agg AS (
    SELECT
        t.CustomerID,
        MAX(t.first_purchase_date) AS first_purchase_date,
        MAX(t.last_purchase_date) AS last_purchase_date,
        CAST(
            ROUND(
                julianday((SELECT snapshot_date FROM snapshot))
                - julianday(MAX(t.last_purchase_date))
            ) AS INTEGER
        ) AS recency_days,
        CAST(
            ROUND(
                julianday((SELECT snapshot_date FROM snapshot))
                - julianday(MAX(t.first_purchase_date))
            ) AS INTEGER
        ) AS tenure_days,
        COUNT(DISTINCT CASE WHEN t.is_return = 0 THEN t.InvoiceNo END) AS frequency,
        ROUND(SUM(t.line_revenue), 2) AS monetary,
        ROUND(SUM(CASE WHEN t.is_return = 0 THEN t.line_revenue ELSE 0 END), 2) AS gross_revenue,
        ROUND(ABS(SUM(CASE WHEN t.is_return = 1 THEN t.line_revenue ELSE 0 END)), 2) AS return_amount,
        SUM(CASE WHEN t.is_return = 0 THEN t.Quantity ELSE 0 END) AS gross_units,
        ABS(SUM(CASE WHEN t.is_return = 1 THEN t.Quantity ELSE 0 END)) AS returned_units,
        COUNT(DISTINCT CASE WHEN t.is_return = 0 THEN t.Category END) AS category_diversity
    FROM tx_enriched t
    GROUP BY t.CustomerID
    HAVING MAX(t.last_purchase_date) IS NOT NULL
       AND COUNT(DISTINCT CASE WHEN t.is_return = 0 THEN t.InvoiceNo END) > 0
),
scored AS (
    SELECT
        ca.*,
        ROUND(ca.gross_revenue * 1.0 / ca.frequency, 2) AS avg_order_value,
        ROUND(
            CASE
                WHEN ca.gross_units > 0 THEN MIN(1.0, ca.returned_units * 1.0 / ca.gross_units)
                ELSE 0.0
            END,
            4
        ) AS return_rate,
        NTILE(5) OVER (ORDER BY ca.recency_days DESC, ca.CustomerID ASC) AS r_score,
        NTILE(5) OVER (ORDER BY ca.frequency ASC, ca.monetary ASC, ca.CustomerID ASC) AS f_score,
        NTILE(5) OVER (ORDER BY ca.monetary ASC, ca.frequency ASC, ca.CustomerID ASC) AS m_score
    FROM customer_agg ca
)
SELECT
    s.*,
    (s.r_score || '-' || s.f_score || '-' || s.m_score) AS rfm_code,
    ROUND((s.r_score + s.f_score + s.m_score) / 3.0, 2) AS rfm_avg_score,
    COALESCE(ccr.Country, 'Unknown') AS country,
    COALESCE(cat.Category, 'General') AS favorite_category
FROM scored s
LEFT JOIN customer_country_rank ccr
    ON s.CustomerID = ccr.CustomerID AND ccr.ctry_rn = 1
LEFT JOIN customer_category_rank cat
    ON s.CustomerID = cat.CustomerID AND cat.cat_rn = 1;
"""


SQL_COMPUTE_COHORT_RETENTION = """
DROP TABLE IF EXISTS cohort_retention;

CREATE TABLE cohort_retention AS
WITH customer_cohorts AS (
    SELECT
        CustomerID,
        order_month,
        MIN(order_month) OVER (PARTITION BY CustomerID) AS cohort_month
    FROM clean_transactions
    WHERE is_return = 0
    GROUP BY CustomerID, order_month
),
cohort_offsets AS (
    SELECT
        CustomerID,
        strftime('%Y-%m', cohort_month) AS cohort_month,
        (
            (CAST(strftime('%Y', order_month) AS INTEGER) - CAST(strftime('%Y', cohort_month) AS INTEGER)) * 12
            + (CAST(strftime('%m', order_month) AS INTEGER) - CAST(strftime('%m', cohort_month) AS INTEGER))
        ) AS cohort_index
    FROM customer_cohorts
),
cohort_counts AS (
    SELECT
        cohort_month,
        cohort_index,
        COUNT(DISTINCT CustomerID) AS active_customers
    FROM cohort_offsets
    WHERE cohort_index BETWEEN 0 AND 12
    GROUP BY cohort_month, cohort_index
),
with_cohort_size AS (
    SELECT
        cohort_month,
        cohort_index,
        active_customers,
        MAX(CASE WHEN cohort_index = 0 THEN active_customers END) OVER (
            PARTITION BY cohort_month
        ) AS cohort_size
    FROM cohort_counts
)
SELECT
    cohort_month,
    cohort_index,
    active_customers,
    cohort_size,
    ROUND(100.0 * active_customers / NULLIF(cohort_size, 0), 2) AS retention_pct
FROM with_cohort_size
ORDER BY cohort_month ASC, cohort_index ASC;
"""


def _assign_rule_segment(row: pd.Series) -> str:
    """Assign interpretable RFM business segment based on Recency, Frequency, Monetary & Tenure."""
    recency = row["recency_days"]
    tenure = row["tenure_days"]
    freq = row["frequency"]
    r, f, m = row["r_score"], row["f_score"], row["m_score"]

    if tenure <= 95 and recency <= 90 and freq <= 3:
        return "New Customers"
    if r >= 4 and f >= 4 and m >= 4 and recency <= 60:
        return "Champions"
    if recency > 80 and (m >= 3 or f >= 3):
        return "At-Risk High Value"
    if r >= 3 and f >= 3 and recency <= 80:
        return "Loyal Customers"
    if recency <= 75 and freq >= 2:
        return "Loyal Customers"
    return "Hibernating"


def _apply_kmeans_segmentation(rfm_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, float]:
    """Run K-Means clustering on standardized log-RFM features and map cluster centroids."""
    df = rfm_df.copy()

    features = pd.DataFrame(
        {
            "log_recency": np.log1p(np.clip(df["recency_days"].to_numpy(), 0, None)),
            "log_frequency": np.log1p(np.clip(df["frequency"].to_numpy(), 0, None)),
            "log_monetary": np.log1p(np.clip(df["monetary"].to_numpy(), 0, None)),
        },
        index=df.index,
    )

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=5, random_state=seed, n_init=20)
    clusters = kmeans.fit_predict(scaled)
    sil_score = float(silhouette_score(scaled, clusters))

    df["kmeans_cluster"] = clusters

    # Rank cluster centroids to assign descriptive cluster archetypes
    centroid_summary = (
        df.groupby("kmeans_cluster")
        .agg(
            avg_recency=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            avg_tenure=("tenure_days", "mean"),
        )
        .reset_index()
    )

    # Map each cluster uniquely based on centroid properties
    used_labels: set[str] = set()
    cluster_to_label: dict[int, str] = {}

    # 1. Champions: highest composite frequency + monetary with low recency
    centroid_summary["champ_rank"] = (
        centroid_summary["avg_frequency"].rank(pct=True)
        + centroid_summary["avg_monetary"].rank(pct=True)
        - centroid_summary["avg_recency"].rank(pct=True)
    )
    champ_cluster = int(centroid_summary.sort_values("champ_rank", ascending=False).iloc[0]["kmeans_cluster"])
    cluster_to_label[champ_cluster] = "Champions"
    used_labels.add("Champions")

    # 2. New Customers: lowest average tenure among remaining
    remaining = centroid_summary[~centroid_summary["kmeans_cluster"].isin(cluster_to_label)]
    new_cluster = int(remaining.sort_values("avg_tenure", ascending=True).iloc[0]["kmeans_cluster"])
    cluster_to_label[new_cluster] = "New Customers"
    used_labels.add("New Customers")

    # 3. Hibernating: highest recency + lowest monetary among remaining
    remaining = centroid_summary[~centroid_summary["kmeans_cluster"].isin(cluster_to_label)]
    remaining = remaining.copy()
    remaining["hib_rank"] = remaining["avg_recency"].rank(pct=True) - remaining["avg_monetary"].rank(pct=True)
    hib_cluster = int(remaining.sort_values("hib_rank", ascending=False).iloc[0]["kmeans_cluster"])
    cluster_to_label[hib_cluster] = "Hibernating"
    used_labels.add("Hibernating")

    # 4. At-Risk High Value vs Loyal Customers among final two
    remaining = centroid_summary[~centroid_summary["kmeans_cluster"].isin(cluster_to_label)]
    remaining_sorted = remaining.sort_values("avg_recency", ascending=False)
    at_risk_cluster = int(remaining_sorted.iloc[0]["kmeans_cluster"])
    loyal_cluster = int(remaining_sorted.iloc[1]["kmeans_cluster"])
    cluster_to_label[at_risk_cluster] = "At-Risk High Value"
    cluster_to_label[loyal_cluster] = "Loyal Customers"

    df["kmeans_segment"] = df["kmeans_cluster"].map(cluster_to_label)
    df["rule_segment"] = df.apply(_assign_rule_segment, axis=1)

    # Final unified segment uses rule-based thresholds grounded by behavioral RFM boundaries,
    # while preserving K-Means cluster metadata and silhouette score for analytical depth.
    df["segment"] = df["rule_segment"]
    return df, round(sil_score, 4)


def run_pipeline(
    raw_csv_path: Path = RAW_DATA_PATH,
    db_path: Path = DB_PATH,
    seed: int = 42,
) -> dict:
    """Execute end-to-end ingestion, SQL cleaning, window-function RFM/cohorts, and segmentation."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found at {raw_csv_path}. Run src/generate_data.py first.")

    raw_df = pd.read_csv(raw_csv_path, dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str})

    raw_rows = len(raw_df)
    missing_cust_rows = int((raw_df["CustomerID"].isna() | (raw_df["CustomerID"].str.strip() == "")).sum())
    invalid_price_rows = int((raw_df["UnitPrice"] <= 0).sum())
    zero_qty_rows = int((raw_df["Quantity"] == 0).sum())

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        raw_df.to_sql("raw_transactions", conn, if_exists="replace", index=False)

        conn.executescript(SQL_CREATE_CLEAN_TRANSACTIONS)
        conn.executescript(SQL_COMPUTE_RFM_BASE)
        conn.executescript(SQL_COMPUTE_COHORT_RETENTION)

        clean_stats = pd.read_sql_query(
            """
            SELECT
                COUNT(*) AS clean_rows,
                SUM(is_return) AS return_rows,
                COUNT(DISTINCT CustomerID) AS unique_customers,
                ROUND(SUM(line_revenue), 2) AS total_net_revenue,
                MIN(InvoiceDate) AS min_date,
                MAX(InvoiceDate) AS max_date
            FROM clean_transactions
            """,
            conn,
        ).iloc[0]

        rfm_df = pd.read_sql_query("SELECT * FROM customer_rfm_base", conn)
        rfm_segmented, silhouette = _apply_kmeans_segmentation(rfm_df, seed=seed)
        rfm_segmented.to_sql("customer_rfm", conn, if_exists="replace", index=False)

        duplicates_removed = (
            raw_rows
            - int(
                raw_df[
                    raw_df["CustomerID"].notna()
                    & (raw_df["CustomerID"].fillna("").str.strip() != "")
                    & (raw_df["UnitPrice"] > 0)
                    & (raw_df["Quantity"] != 0)
                ].shape[0]
            )
        )
        valid_pre_dedup = raw_rows - duplicates_removed
        exact_dups_removed = int(valid_pre_dedup - int(clean_stats["clean_rows"]))

        audit_df = pd.DataFrame(
            [
                {
                    "raw_rows": int(raw_rows),
                    "missing_customer_rows": int(missing_cust_rows),
                    "invalid_price_rows": int(invalid_price_rows),
                    "zero_qty_rows": int(zero_qty_rows),
                    "duplicate_rows_removed": int(max(0, exact_dups_removed)),
                    "clean_rows": int(clean_stats["clean_rows"]),
                    "return_rows": int(clean_stats["return_rows"]),
                    "unique_customers": int(clean_stats["unique_customers"]),
                    "total_net_revenue": float(clean_stats["total_net_revenue"]),
                    "min_date": str(clean_stats["min_date"]),
                    "max_date": str(clean_stats["max_date"]),
                    "kmeans_silhouette_score": float(silhouette),
                }
            ]
        )
        audit_df.to_sql("pipeline_audit", conn, if_exists="replace", index=False)

    return audit_df.iloc[0].to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQL cleaning, RFM, cohort, and segmentation pipeline.")
    parser.add_argument("--raw-csv", type=Path, default=RAW_DATA_PATH, help="Input raw transactions CSV")
    parser.add_argument("--db-path", type=Path, default=DB_PATH, help="Output SQLite database path")
    args = parser.parse_args()

    summary = run_pipeline(raw_csv_path=args.raw_csv, db_path=args.db_path)
    print("SQL Pipeline completed successfully:")
    for k, v in summary.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()

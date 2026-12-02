"""Predictive churn modeling, LTV estimation, and Retention ROI simulation engine."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import DB_PATH, MODEL_ARTIFACTS_PATH, MODEL_METADATA_PATH, SEGMENTS_ORDER


FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "tenure_days",
    "purchase_velocity",
    "avg_interpurchase_days",
    "return_rate",
    "category_diversity",
    "orders_last_90d",
    "recent_90d_spend_ratio",
]

FEATURE_LABELS = {
    "recency_days": "Days Since Last Purchase",
    "frequency": "Total Completed Orders",
    "monetary": "Net Historical Spend ($)",
    "avg_order_value": "Average Order Value ($)",
    "tenure_days": "Customer Tenure (Days)",
    "purchase_velocity": "Order Velocity (Orders / Month)",
    "avg_interpurchase_days": "Avg Days Between Orders",
    "return_rate": "Product Return Rate",
    "category_diversity": "Category Diversity",
    "orders_last_90d": "Orders in Prior 90 Days",
    "recent_90d_spend_ratio": "90-Day Spend Momentum Ratio",
}


def extract_behavioral_features(tx_df: pd.DataFrame, as_of_date: pd.Timestamp) -> pd.DataFrame:
    """Compute strictly leakage-free behavioral features up to `as_of_date`."""
    hist = tx_df[tx_df["InvoiceDate"] <= as_of_date].copy()
    purchases = hist[hist["is_return"] == 0].copy()
    if purchases.empty:
        return pd.DataFrame(columns=["CustomerID", *FEATURE_COLUMNS])

    recent_start = as_of_date - pd.Timedelta(days=90)

    # Order-level aggregation for interpurchase intervals
    order_dates = (
        purchases.groupby(["CustomerID", "InvoiceNo"], as_index=False)["InvoiceDate"]
        .min()
        .sort_values(["CustomerID", "InvoiceDate"])
    )
    order_dates["prev_date"] = order_dates.groupby("CustomerID")["InvoiceDate"].shift(1)
    order_dates["gap_days"] = (order_dates["InvoiceDate"] - order_dates["prev_date"]).dt.total_seconds() / 86400.0

    gap_stats = order_dates.groupby("CustomerID")["gap_days"].mean().rename("avg_interpurchase_days")

    # Purchase summary per customer
    purch_agg = purchases.groupby("CustomerID").agg(
        first_date=("InvoiceDate", "min"),
        last_date=("InvoiceDate", "max"),
        frequency=("InvoiceNo", "nunique"),
        gross_revenue=("line_revenue", "sum"),
        gross_units=("Quantity", "sum"),
        category_diversity=("Category", "nunique"),
        orders_last_90d=("InvoiceNo", lambda s: s[purchases.loc[s.index, "InvoiceDate"] > recent_start].nunique()),
        spend_last_90d=(
            "line_revenue",
            lambda s: s[purchases.loc[s.index, "InvoiceDate"] > recent_start].sum(),
        ),
    )

    # Net monetary and returns across all transactions (purchases + returns) up to as_of_date
    net_agg = hist.groupby("CustomerID").agg(
        monetary=("line_revenue", "sum"),
        returned_units=("Quantity", lambda s: int(np.abs(s[s < 0].sum()))),
    )

    feats = purch_agg.join(net_agg, how="left").join(gap_stats, how="left")
    feats["recency_days"] = (as_of_date - feats["last_date"]).dt.total_seconds() / 86400.0
    feats["tenure_days"] = np.maximum(1.0, (as_of_date - feats["first_date"]).dt.total_seconds() / 86400.0)
    feats["avg_order_value"] = feats["gross_revenue"] / np.maximum(feats["frequency"], 1)
    feats["purchase_velocity"] = feats["frequency"] / np.maximum(feats["tenure_days"] / 30.0, 1.0)
    feats["avg_interpurchase_days"] = feats["avg_interpurchase_days"].fillna(feats["tenure_days"])
    feats["return_rate"] = np.clip(
        feats["returned_units"] / np.maximum(feats["gross_units"], 1),
        0.0,
        1.0,
    )
    feats["recent_90d_spend_ratio"] = np.clip(
        feats["spend_last_90d"] / np.maximum(feats["gross_revenue"], 1.0),
        0.0,
        1.0,
    )

    feats = feats.reset_index()
    for col in FEATURE_COLUMNS:
        feats[col] = feats[col].astype(float).round(4)

    return feats[["CustomerID", *FEATURE_COLUMNS]]


def _evaluate_binary_classifier(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification, calibration, and ROC curve metrics on holdout set."""
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    # Downsample ROC curve cleanly for fast plotting/serialization
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]

    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "roc_fpr": [round(float(x), 4) for x in fpr],
        "roc_tpr": [round(float(x), 4) for x in tpr],
    }


def _estimate_predicted_ltv(df: pd.DataFrame) -> pd.Series:
    """Estimate 12-month forward expected LTV using shrunk spend rate & survival probability."""
    global_monthly_mean = float(
        (df["monetary"].clip(lower=0) / np.maximum(df["tenure_days"] / 30.0, 1.0)).median()
    )
    active_months = np.maximum(df["tenure_days"] / 30.0, 1.0)
    raw_monthly_spend = df["monetary"].clip(lower=0) / active_months

    # Empirical Bayes shrinkage toward global median for very short-tenure customers
    shrink_weight = active_months / (active_months + 2.5)
    stabilized_monthly_spend = shrink_weight * raw_monthly_spend + (1.0 - shrink_weight) * global_monthly_mean

    survival_prob = np.clip(1.0 - (df["churn_probability"] / 100.0), 0.10, 0.98)
    expected_12m_ltv = stabilized_monthly_spend * 12.0 * (0.35 + 0.65 * survival_prob)
    return expected_12m_ltv.round(2)


def train_and_score(
    db_path: Path = DB_PATH,
    artifacts_path: Path = MODEL_ARTIFACTS_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    churn_window_days: int = 90,
    seed: int = 42,
) -> dict:
    """Train calibrated Logistic Regression & Random Forest models and score all customers."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}. Run src/pipeline.py first.")

    with sqlite3.connect(db_path) as conn:
        tx_df = pd.read_sql_query(
            "SELECT InvoiceNo, Category, Quantity, InvoiceDate, line_revenue, is_return, CustomerID "
            "FROM clean_transactions",
            conn,
            parse_dates=["InvoiceDate"],
        )
        rfm_df = pd.read_sql_query("SELECT * FROM customer_rfm", conn)

    max_purchase_date = tx_df.loc[tx_df["is_return"] == 0, "InvoiceDate"].max()
    cutoff_date = max_purchase_date - pd.Timedelta(days=churn_window_days)

    # 1. Build temporal train/eval dataset (no future leakage)
    train_features = extract_behavioral_features(tx_df, as_of_date=cutoff_date)

    future_purchases = tx_df[
        (tx_df["is_return"] == 0)
        & (tx_df["InvoiceDate"] > cutoff_date)
        & (tx_df["InvoiceDate"] <= max_purchase_date)
    ]
    retained_customers = set(future_purchases["CustomerID"].unique())

    train_features["churned"] = (~train_features["CustomerID"].isin(retained_customers)).astype(int)

    X = train_features[FEATURE_COLUMNS]
    y = train_features["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )

    # 2. Calibrated Logistic Regression
    base_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=seed)),
        ]
    )
    cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=5)
    cal_lr.fit(X_train, y_train)

    # 3. Calibrated Random Forest
    base_rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    cal_rf = CalibratedClassifierCV(estimator=base_rf, method="isotonic", cv=5)
    cal_rf.fit(X_train, y_train)

    lr_metrics = _evaluate_binary_classifier("Calibrated Logistic Regression", cal_lr, X_test, y_test)
    rf_metrics = _evaluate_binary_classifier("Calibrated Random Forest", cal_rf, X_test, y_test)

    # Select best model by ROC-AUC
    if rf_metrics["roc_auc"] >= lr_metrics["roc_auc"]:
        best_model_name = "Calibrated Random Forest"
        best_model = cal_rf
    else:
        best_model_name = "Calibrated Logistic Regression"
        best_model = cal_lr

    # Extract feature importances from Random Forest calibrated folds + Logistic Regression standardized coeffs
    rf_importances = np.mean(
        [cc.estimator.feature_importances_ for cc in cal_rf.calibrated_classifiers_],
        axis=0,
    )
    lr_coefs = np.mean(
        [np.abs(cc.estimator.named_steps["clf"].coef_[0]) for cc in cal_lr.calibrated_classifiers_],
        axis=0,
    )
    lr_coefs_norm = lr_coefs / np.maximum(lr_coefs.sum(), 1e-9)

    fi_df = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "label": [FEATURE_LABELS[f] for f in FEATURE_COLUMNS],
                "rf_importance": np.round(rf_importances, 4),
                "lr_normalized_weight": np.round(lr_coefs_norm, 4),
            }
        )
        .sort_values("rf_importance", ascending=False)
        .reset_index(drop=True)
    )

    # 4. Score all current customers as of snapshot_date = max_purchase_date + 1 day
    snapshot_date = max_purchase_date + pd.Timedelta(days=1)
    current_features = extract_behavioral_features(tx_df, as_of_date=snapshot_date)
    current_probs = best_model.predict_proba(current_features[FEATURE_COLUMNS])[:, 1]

    scored_df = rfm_df.merge(
        current_features[
            [
                "CustomerID",
                "purchase_velocity",
                "avg_interpurchase_days",
                "orders_last_90d",
                "recent_90d_spend_ratio",
            ]
        ],
        on="CustomerID",
        how="left",
    )

    prob_map = dict(zip(current_features["CustomerID"], np.round(current_probs * 100.0, 2)))
    scored_df["churn_probability"] = scored_df["CustomerID"].map(prob_map).fillna(50.0)
    scored_df["is_churned_90d"] = (scored_df["recency_days"] >= churn_window_days).astype(int)
    scored_df["risk_tier"] = pd.cut(
        scored_df["churn_probability"],
        bins=[-0.01, 30.0, 60.0, 100.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)
    scored_df["predicted_ltv"] = _estimate_predicted_ltv(scored_df)
    scored_df["revenue_at_risk"] = np.round(
        scored_df["predicted_ltv"] * (scored_df["churn_probability"] / 100.0), 2
    )

    with sqlite3.connect(db_path) as conn:
        scored_df.to_sql("customer_predictions", conn, if_exists="replace", index=False)
        fi_df.to_sql("feature_importances", conn, if_exists="replace", index=False)

    artifacts_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "logistic_regression": cal_lr,
            "random_forest": cal_rf,
            "best_model_name": best_model_name,
            "feature_columns": FEATURE_COLUMNS,
            "feature_importances": fi_df,
            "metrics": {
                "logistic_regression": lr_metrics,
                "random_forest": rf_metrics,
            },
        },
        artifacts_path,
    )

    metadata = {
        "churn_window_days": churn_window_days,
        "observation_cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
        "training_samples": int(len(train_features)),
        "training_churn_rate_pct": round(float(y.mean() * 100.0), 2),
        "best_model": best_model_name,
        "metrics": {
            "logistic_regression": {k: v for k, v in lr_metrics.items() if k not in ("roc_fpr", "roc_tpr")},
            "random_forest": {k: v for k, v in rf_metrics.items() if k not in ("roc_fpr", "roc_tpr")},
        },
        "scored_customers": int(len(scored_df)),
        "current_90d_inactivity_rate_pct": round(float(scored_df["is_churned_90d"].mean() * 100.0), 2),
        "avg_predicted_churn_prob_pct": round(float(scored_df["churn_probability"].mean()), 2),
        "total_predicted_ltv": round(float(scored_df["predicted_ltv"].sum()), 2),
        "total_revenue_at_risk": round(float(scored_df["revenue_at_risk"].sum()), 2),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def simulate_retention_roi(
    df: pd.DataFrame,
    target_segments: list[str] | str = "At-Risk High Value",
    discount_pct: float = 15.0,
    campaign_cost_per_user: float = 5.0,
    expected_winback_rate: float = 25.0,
    min_churn_risk_pct: float = 0.0,
) -> dict:
    """Calculate projected recovered revenue, campaign costs, net profit, and ROI per segment."""
    if isinstance(target_segments, str):
        selected = SEGMENTS_ORDER if target_segments == "All Segments" else [target_segments]
    else:
        selected = list(target_segments) if target_segments else SEGMENTS_ORDER

    targeted = df[
        df["segment"].isin(selected) & (df["churn_probability"] >= min_churn_risk_pct)
    ].copy()

    if targeted.empty:
        empty_seg = pd.DataFrame(
            columns=[
                "segment",
                "targeted_customers",
                "revenue_at_risk",
                "gross_recovered",
                "discount_cost",
                "outreach_cost",
                "total_cost",
                "net_profit",
                "roi_pct",
            ]
        )
        return {
            "targeted_customers": 0,
            "revenue_at_risk": 0.0,
            "gross_recovered": 0.0,
            "discount_cost": 0.0,
            "outreach_cost": 0.0,
            "total_cost": 0.0,
            "net_profit": 0.0,
            "roi_pct": 0.0,
            "breakeven_winback_pct": 0.0,
            "segment_breakdown": empty_seg,
        }

    winback_frac = expected_winback_rate / 100.0
    discount_frac = discount_pct / 100.0

    targeted["expected_rev_at_risk"] = targeted["predicted_ltv"] * (targeted["churn_probability"] / 100.0)
    targeted["gross_recovered"] = targeted["expected_rev_at_risk"] * winback_frac
    targeted["discount_cost"] = targeted["gross_recovered"] * discount_frac
    targeted["outreach_cost"] = float(campaign_cost_per_user)
    targeted["total_cost"] = targeted["discount_cost"] + targeted["outreach_cost"]
    targeted["net_profit"] = targeted["gross_recovered"] - targeted["total_cost"]

    seg_breakdown = (
        targeted.groupby("segment", as_index=False)
        .agg(
            targeted_customers=("CustomerID", "count"),
            revenue_at_risk=("expected_rev_at_risk", "sum"),
            gross_recovered=("gross_recovered", "sum"),
            discount_cost=("discount_cost", "sum"),
            outreach_cost=("outreach_cost", "sum"),
            total_cost=("total_cost", "sum"),
            net_profit=("net_profit", "sum"),
        )
    )
    seg_breakdown["roi_pct"] = np.where(
        seg_breakdown["total_cost"] > 0,
        (seg_breakdown["net_profit"] / seg_breakdown["total_cost"]) * 100.0,
        0.0,
    )
    seg_breakdown = seg_breakdown.sort_values("net_profit", ascending=False).reset_index(drop=True)

    rev_at_risk = float(targeted["expected_rev_at_risk"].sum())
    gross_rec = float(targeted["gross_recovered"].sum())
    disc_cost = float(targeted["discount_cost"].sum())
    out_cost = float(targeted["outreach_cost"].sum())
    tot_cost = float(targeted["total_cost"].sum())
    net_prof = float(targeted["net_profit"].sum())
    roi = (net_prof / tot_cost * 100.0) if tot_cost > 0 else 0.0

    # Break-even win-back %: w * rev_at_risk * (1 - discount_frac) = out_cost
    margin_pool = rev_at_risk * max(1.0 - discount_frac, 1e-6)
    breakeven_pct = (out_cost / margin_pool * 100.0) if margin_pool > 0 else 100.0

    return {
        "targeted_customers": int(len(targeted)),
        "revenue_at_risk": round(rev_at_risk, 2),
        "gross_recovered": round(gross_rec, 2),
        "discount_cost": round(disc_cost, 2),
        "outreach_cost": round(out_cost, 2),
        "total_cost": round(tot_cost, 2),
        "net_profit": round(net_prof, 2),
        "roi_pct": round(roi, 2),
        "breakeven_winback_pct": round(min(100.0, breakeven_pct), 2),
        "segment_breakdown": seg_breakdown.round(2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated churn models and score customers.")
    parser.add_argument("--db-path", type=Path, default=DB_PATH, help="SQLite database path")
    parser.add_argument("--churn-days", type=int, default=90, help="Churn inactivity threshold in days")
    args = parser.parse_args()

    meta = train_and_score(db_path=args.db_path, churn_window_days=args.churn_days)
    print("Churn model training & scoring complete:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

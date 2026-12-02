"""Synthetic messy e-commerce transaction dataset generator.

Generates 50,000+ realistic transaction line items across 5,000 customers over 24 months,
including realistic data anomalies: missing CustomerIDs, duplicate invoice lines,
negative quantities (returns/cancellations), and invalid unit prices.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils import RAW_DATA_PATH


PRODUCT_CATALOG = [
    ("SKU101", "Wireless Noise-Canceling Earbuds", "Electronics", 79.99),
    ("SKU102", "USB-C Fast Charging Hub", "Electronics", 34.50),
    ("SKU103", "Smart Fitness Tracker Band", "Electronics", 119.00),
    ("SKU104", "4K Webcam Pro", "Electronics", 94.00),
    ("SKU201", "Merino Wool Crewneck Sweater", "Apparel", 68.00),
    ("SKU202", "Performance Running Jacket", "Apparel", 89.50),
    ("SKU203", "Organic Cotton Hoodie", "Apparel", 54.00),
    ("SKU204", "Tailored Chino Trousers", "Apparel", 62.00),
    ("SKU301", "Minimalist Ceramic Pour-Over Set", "Home & Living", 44.00),
    ("SKU302", "Weighted Linen Throw Blanket", "Home & Living", 76.00),
    ("SKU303", "Smart LED Desk Lamp", "Home & Living", 49.50),
    ("SKU304", "Stainless Insulated Tumbler", "Home & Living", 28.00),
    ("SKU401", "Vitamin C Brightening Serum", "Beauty & Care", 38.00),
    ("SKU402", "Hydrating Barrier Night Cream", "Beauty & Care", 42.50),
    ("SKU403", "Botanical Hair Repair Oil", "Beauty & Care", 31.00),
    ("SKU501", "Non-Slip Natural Rubber Yoga Mat", "Sports & Fitness", 58.00),
    ("SKU502", "Adjustable Resistance Band Kit", "Sports & Fitness", 36.00),
    ("SKU503", "Carbon Trail Trekking Poles", "Sports & Fitness", 84.00),
    ("SKU601", "Full-Grain Leather Cardholder", "Accessories", 39.00),
    ("SKU602", "Polarized Classic Sunglasses", "Accessories", 65.00),
    ("SKU603", "Water-Resistant Travel Backpack", "Accessories", 92.00),
]

COUNTRIES = [
    ("United States", 0.52),
    ("United Kingdom", 0.18),
    ("Canada", 0.11),
    ("Germany", 0.08),
    ("Australia", 0.06),
    ("France", 0.05),
]


def _seasonal_multiplier(month: int) -> float:
    """Apply realistic retail seasonality (Q4 spike, mild summer dip)."""
    weights = {
        1: 0.85, 2: 0.88, 3: 0.95, 4: 0.98, 5: 1.02, 6: 0.96,
        7: 0.92, 8: 0.97, 9: 1.04, 10: 1.12, 11: 1.38, 12: 1.45,
    }
    return weights.get(month, 1.0)


def generate_synthetic_transactions(
    n_customers: int = 5000,
    months: int = 24,
    seed: int = 42,
    output_path: Path = RAW_DATA_PATH,
) -> pd.DataFrame:
    """Create a realistic, intentionally messy synthetic transaction dataset."""
    rng = np.random.default_rng(seed)

    end_date = pd.Timestamp("2026-11-30 23:59:00")
    start_date = (end_date - pd.DateOffset(months=months) + pd.Timedelta(days=1)).normalize()
    total_days = (end_date.normalize() - start_date).days

    # Assign latent customer archetypes to ensure rich RFM & churn signal
    archetypes = rng.choice(
        ["Champion", "Loyal", "New", "AtRisk", "Hibernating"],
        size=n_customers,
        p=[0.15, 0.26, 0.14, 0.21, 0.24],
    )

    country_names = [c[0] for c in COUNTRIES]
    country_probs = [c[1] for c in COUNTRIES]
    customer_countries = rng.choice(country_names, size=n_customers, p=country_probs)

    catalog_codes = np.array([p[0] for p in PRODUCT_CATALOG])
    catalog_descs = np.array([p[1] for p in PRODUCT_CATALOG])
    catalog_cats = np.array([p[2] for p in PRODUCT_CATALOG])
    catalog_prices = np.array([p[3] for p in PRODUCT_CATALOG])

    records: list[dict] = []
    invoice_counter = 500000

    for cust_idx in range(n_customers):
        cust_id = f"CUST_{cust_idx + 1:05d}"
        arch = archetypes[cust_idx]
        country = customer_countries[cust_idx]

        # Determine customer acquisition day & last active ceiling
        if arch == "Champion":
            first_day = int(rng.integers(0, int(total_days * 0.55)))
            last_ceiling = total_days - int(rng.integers(0, 32))
            mean_gap = float(rng.uniform(22, 42))
            qty_lam = 2.6
            lines_range = (2, 5)
            return_prob = 0.03
        elif arch == "Loyal":
            first_day = int(rng.integers(0, int(total_days * 0.65)))
            last_ceiling = total_days - int(rng.integers(5, 65))
            mean_gap = float(rng.uniform(38, 72))
            qty_lam = 1.9
            lines_range = (1, 4)
            return_prob = 0.045
        elif arch == "New":
            first_day = total_days - int(rng.integers(8, 82))
            last_ceiling = total_days - int(rng.integers(0, 18))
            mean_gap = float(rng.uniform(18, 40))
            qty_lam = 1.7
            lines_range = (1, 3)
            return_prob = 0.04
        elif arch == "AtRisk":
            # Historically engaged high-value customers who went quiet 95-210 days ago
            first_day = int(rng.integers(0, int(total_days * 0.45)))
            last_ceiling = total_days - int(rng.integers(95, 210))
            mean_gap = float(rng.uniform(26, 52))
            qty_lam = 2.4
            lines_range = (2, 5)
            return_prob = 0.095
        else:  # Hibernating
            first_day = int(rng.integers(0, int(total_days * 0.55)))
            last_ceiling = min(total_days - int(rng.integers(140, 420)), total_days - 120)
            last_ceiling = max(last_ceiling, first_day + 5)
            mean_gap = float(rng.uniform(65, 130))
            qty_lam = 1.3
            lines_range = (1, 3)
            return_prob = 0.11

        # Generate order dates from first_day to last_ceiling
        order_days = [first_day]
        cur_day = first_day
        while True:
            gap = max(5, int(rng.exponential(mean_gap)))
            cur_day += gap
            if cur_day > last_ceiling:
                break
            order_days.append(cur_day)

        # Ensure high-value/churn patterns have realistic density
        if arch in ("Champion", "Loyal", "AtRisk") and len(order_days) < 3 and last_ceiling - first_day > 60:
            extra = np.linspace(first_day + 15, last_ceiling - 10, num=3, dtype=int)
            order_days = sorted(set(order_days + extra.tolist()))

        # Ensure recent order for active archetypes so snapshot recency stays crisp
        if arch in ("Champion", "New") and order_days[-1] < total_days - 40:
            order_days.append(last_ceiling)

        kept_any = False
        for day_offset in order_days:
            order_ts = start_date + pd.Timedelta(
                days=int(day_offset),
                hours=int(rng.integers(7, 23)),
                minutes=int(rng.integers(0, 60)),
            )
            # Seasonal skip/boost factor (always keep at least one order per customer)
            if kept_any and rng.random() > min(1.0, 0.85 * _seasonal_multiplier(order_ts.month)):
                if len(order_days) > 2:
                    continue
            kept_any = True

            invoice_counter += 1
            invoice_no = f"INV{invoice_counter}"
            n_lines = int(rng.integers(lines_range[0], lines_range[1] + 1))
            sku_indices = rng.choice(len(PRODUCT_CATALOG), size=n_lines, replace=False)

            for s_idx in sku_indices:
                qty = int(max(1, rng.poisson(qty_lam)))
                base_price = float(catalog_prices[s_idx])
                # Slight realistic price variation (promos / price updates)
                unit_price = round(base_price * float(rng.uniform(0.92, 1.08)), 2)

                records.append(
                    {
                        "InvoiceNo": invoice_no,
                        "StockCode": catalog_codes[s_idx],
                        "Description": catalog_descs[s_idx],
                        "Category": catalog_cats[s_idx],
                        "Quantity": qty,
                        "InvoiceDate": order_ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "UnitPrice": unit_price,
                        "CustomerID": cust_id,
                        "Country": country,
                    }
                )

                # Realistic returns/cancellations (logged 3-20 days later with negative Quantity)
                if rng.random() < return_prob:
                    ret_ts = order_ts + pd.Timedelta(days=int(rng.integers(3, 21)), hours=int(rng.integers(1, 12)))
                    if ret_ts <= end_date:
                        ret_qty = -int(rng.integers(1, qty + 1))
                        records.append(
                            {
                                "InvoiceNo": f"C{invoice_counter}",
                                "StockCode": catalog_codes[s_idx],
                                "Description": catalog_descs[s_idx],
                                "Category": catalog_cats[s_idx],
                                "Quantity": ret_qty,
                                "InvoiceDate": ret_ts.strftime("%Y-%m-%d %H:%M:%S"),
                                "UnitPrice": unit_price,
                                "CustomerID": cust_id,
                                "Country": country,
                            }
                        )

    df = pd.DataFrame(records)

    # --- Inject Realistic Data Anomalies ---
    n_base = len(df)

    # 1. Missing CustomerID (~4.2% of rows, keeping at least 1 positive row per customer)
    first_pos_idx = df[df["Quantity"] > 0].groupby("CustomerID").head(1).index
    eligible_missing = df.index.difference(first_pos_idx)
    missing_idx = rng.choice(eligible_missing, size=min(int(n_base * 0.042), len(eligible_missing)), replace=False)
    df.loc[missing_idx, "CustomerID"] = np.nan

    # 2. Invalid / zero or negative unit prices (~0.4% of rows)
    eligible_bad_price = df.index.difference(first_pos_idx)
    bad_price_idx = rng.choice(eligible_bad_price, size=min(int(n_base * 0.004), len(eligible_bad_price)), replace=False)
    df.loc[bad_price_idx, "UnitPrice"] = rng.choice([0.0, -5.0], size=len(bad_price_idx), p=[0.85, 0.15])

    # 3. Standalone cancellation/return anomalies with negative quantities (~1.2%)
    extra_ret_idx = rng.choice(df[df["Quantity"] > 0].index, size=int(n_base * 0.012), replace=False)
    extra_returns = df.loc[extra_ret_idx].copy()
    extra_returns["InvoiceNo"] = "C" + extra_returns["InvoiceNo"].str.replace("INV", "", regex=False)
    extra_returns["Quantity"] = -extra_returns["Quantity"]

    # 4. Duplicate invoice lines (~2.5% exact duplicates)
    dup_idx = rng.choice(df.index, size=int(n_base * 0.025), replace=False)
    duplicates = df.loc[dup_idx].copy()

    df_messy = pd.concat([df, extra_returns, duplicates], ignore_index=True)
    # Shuffle slightly so duplicates and returns are interspersed naturally
    df_messy = df_messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_messy.to_csv(output_path, index=False)
    return df_messy


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic messy e-commerce transactions.")
    parser.add_argument("--customers", type=int, default=5000, help="Number of unique customers")
    parser.add_argument("--months", type=int, default=24, help="Months of transaction history")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", type=Path, default=RAW_DATA_PATH, help="Output CSV path")
    args = parser.parse_args()

    df = generate_synthetic_transactions(
        n_customers=args.customers,
        months=args.months,
        seed=args.seed,
        output_path=args.output,
    )
    print(f"Generated {len(df):,} raw rows across {df['CustomerID'].nunique():,} non-null customers -> {args.output}")
    print(
        f"Anomalies included | Missing CustomerID: {df['CustomerID'].isna().sum():,} | "
        f"Returns (Qty < 0): {(df['Quantity'] < 0).sum():,} | "
        f"Exact Duplicates: {df.duplicated().sum():,} | "
        f"Invalid UnitPrice <= 0: {(df['UnitPrice'] <= 0).sum():,}"
    )


if __name__ == "__main__":
    main()

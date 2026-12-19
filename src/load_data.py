"""Phase 1: load the raw Olist CSVs into a SQLite database and report data quality.

Run:  python -m src.load_data
"""
import sqlite3

import pandas as pd

from src.config import DB_PATH, RAW_DIR

# table name in SQLite -> (csv file, date columns to parse)
TABLES = {
    "orders": ("olist_orders_dataset.csv", [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]),
    "order_items": ("olist_order_items_dataset.csv", ["shipping_limit_date"]),
    "payments": ("olist_order_payments_dataset.csv", []),
    "customers": ("olist_customers_dataset.csv", []),
    "products": ("olist_products_dataset.csv", []),
    "reviews": ("olist_order_reviews_dataset.csv", ["review_creation_date", "review_answer_timestamp"]),
    "category_translation": ("product_category_name_translation.csv", []),
}

# Natural keys used for the duplicate check (geolocation and sellers are not needed for this project)
KEYS = {
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "payments": ["order_id", "payment_sequential"],
    "customers": ["customer_id"],
    "products": ["product_id"],
    "reviews": ["review_id", "order_id"],
    "category_translation": ["product_category_name"],
}


def read_table(name: str) -> pd.DataFrame:
    file, date_cols = TABLES[name]
    df = pd.read_csv(RAW_DIR / file)
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def quality_report(name: str, df: pd.DataFrame) -> dict:
    """Rows, duplicate keys and missing values per table."""
    missing = df.isna().sum()
    return {
        "table": name,
        "rows": len(df),
        "duplicate_keys": int(df.duplicated(subset=KEYS[name]).sum()),
        "columns_with_missing": {c: int(n) for c, n in missing.items() if n > 0},
    }


def build_database() -> list[dict]:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Put the Olist CSVs in {RAW_DIR} first (see README).")
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    with sqlite3.connect(DB_PATH) as con:
        for name in TABLES:
            df = read_table(name)
            reports.append(quality_report(name, df))
            # Store timestamps as ISO text so SQLite date functions work on them
            for col in TABLES[name][1]:
                df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            df.to_sql(name, con, if_exists="replace", index=False)
        con.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_orders_id ON orders(order_id);
            CREATE INDEX IF NOT EXISTS idx_orders_purchase ON orders(order_purchase_timestamp);
            CREATE INDEX IF NOT EXISTS idx_items_order ON order_items(order_id);
            CREATE INDEX IF NOT EXISTS idx_pay_order ON payments(order_id);
            CREATE INDEX IF NOT EXISTS idx_rev_order ON reviews(order_id);
            CREATE INDEX IF NOT EXISTS idx_cust_id ON customers(customer_id);
            """
        )
    return reports


if __name__ == "__main__":
    for r in build_database():
        print(f"{r['table']:<22} rows={r['rows']:>7}  duplicate_keys={r['duplicate_keys']}")
        for col, n in r["columns_with_missing"].items():
            print(f"    missing {col}: {n}")
    print(f"\nDatabase written to {DB_PATH}")

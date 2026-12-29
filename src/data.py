"""Load Online Retail II, build the order-line table, and label cancellations.

The label is deliberately simple and the README says what that costs: a line is
"cancelled" when the same customer cancels the same item within 90 days of the
order. A later repeat order of that item that is itself cancelled also counts,
which is a false positive the README names.
"""
from __future__ import annotations

import pandas as pd

RAW = "data/raw/online_retail_II.xlsx"
CANCEL_WINDOW_DAYS = 90


def load_raw(path: str = RAW) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    df = df.rename(columns={
        "Customer ID": "customer_id", "Invoice": "invoice", "StockCode": "stock_code",
        "InvoiceDate": "ts", "Price": "price", "Quantity": "quantity", "Country": "country",
    })
    df = df.dropna(subset=["customer_id"])
    df["customer_id"] = df["customer_id"].astype(int)
    df["stock_code"] = df["stock_code"].astype(str).str.upper().str.strip()
    df["is_cancel"] = df["invoice"].astype(str).str.startswith("C")
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def build_orders(df: pd.DataFrame, window_days: int = CANCEL_WINDOW_DAYS) -> pd.DataFrame:
    """Order lines only, with a boolean label. Cancellation rows are dropped."""
    orders = df[(~df["is_cancel"]) & (df["quantity"] > 0) & (df["price"] > 0)].copy()
    cancels = df[df["is_cancel"] & (df["quantity"] < 0)].copy()

    # earliest cancellation after the order, same customer and item, inside the window
    key = ["customer_id", "stock_code"]
    orders = orders.sort_values("ts")
    cancels = cancels.sort_values("ts")
    merged = pd.merge_asof(
        orders[key + ["ts"]].assign(_row=range(len(orders))).sort_values("ts"),
        cancels[key + ["ts"]].rename(columns={"ts": "cancel_ts"}).sort_values("cancel_ts"),
        left_on="ts", right_on="cancel_ts", by=key, direction="forward",
        tolerance=pd.Timedelta(days=window_days),
    )
    orders["label"] = merged.sort_values("_row")["cancel_ts"].notna().values
    return orders.reset_index(drop=True)

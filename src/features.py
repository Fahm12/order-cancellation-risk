"""Features that are known at the moment the order line is taken.

Every history feature is built from rows strictly earlier than the line itself,
so the model never sees the outcome it is predicting. tests/test_pipeline.py
checks that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOP_COUNTRIES = 8


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values("ts").copy()

    d["line_total"] = d["quantity"] * d["price"]
    d["hour"] = d["ts"].dt.hour
    d["weekday"] = d["ts"].dt.weekday
    d["month"] = d["ts"].dt.month
    d["is_weekend"] = (d["weekday"] >= 5).astype(int)
    d["log_quantity"] = np.log1p(d["quantity"])
    d["log_line_total"] = np.log1p(d["line_total"].clip(lower=0))

    invoice = d.groupby("invoice").agg(invoice_lines=("stock_code", "size"),
                                       invoice_total=("line_total", "sum"))
    d = d.join(invoice, on="invoice")

    # customer history, strictly before this row
    grp = d.groupby("customer_id", sort=False)
    d["customer_prior_lines"] = grp.cumcount()
    d["customer_prior_cancels"] = grp["label"].apply(lambda s: s.shift(1).fillna(0).cumsum()).reset_index(level=0, drop=True).sort_index()
    d["customer_prior_rate"] = grp["label"].apply(lambda s: s.shift(1).expanding().mean()).reset_index(level=0, drop=True).sort_index()
    d["customer_prior_rate"] = d["customer_prior_rate"].fillna(0.0)
    first_ts = grp["ts"].transform("min")
    d["customer_tenure_days"] = (d["ts"] - first_ts).dt.total_seconds() / 86400
    d["customer_is_new"] = (d["customer_prior_lines"] == 0).astype(int)

    # item history, strictly before this row
    igt = d.groupby("stock_code", sort=False)
    d["item_prior_sales"] = igt.cumcount()
    d["item_prior_rate"] = igt["label"].apply(lambda s: s.shift(1).expanding().mean()).reset_index(level=0, drop=True).sort_index()
    d["item_prior_rate"] = d["item_prior_rate"].fillna(0.0)

    top = d["country"].value_counts().head(TOP_COUNTRIES).index
    d["country_group"] = np.where(d["country"].isin(top), d["country"], "other")
    return d.reset_index(drop=True)


NUMERIC = [
    "log_quantity", "price", "log_line_total", "hour", "weekday", "month", "is_weekend",
    "invoice_lines", "invoice_total", "customer_prior_lines", "customer_prior_cancels",
    "customer_prior_rate", "customer_tenure_days", "customer_is_new",
    "item_prior_sales", "item_prior_rate",
]

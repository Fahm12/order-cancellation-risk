import numpy as np
import pandas as pd

from src.data import build_orders, CANCEL_WINDOW_DAYS
from src.features import build
from src.train import precision_at


def toy():
    rows = [
        ("1000", "2010-01-01 09:00", 1, "A", 10, 2.0, "United Kingdom", False),
        ("C1000", "2010-01-11 09:00", 1, "A", -10, 2.0, "United Kingdom", True),
        ("1001", "2010-01-01 10:00", 2, "B", 5, 3.0, "France", False),
        ("1002", "2010-07-20 10:00", 2, "B", 5, 3.0, "France", False),
        ("C1002", "2010-07-25 10:00", 2, "B", -5, 3.0, "France", True),
    ]
    df = pd.DataFrame(rows, columns=["invoice", "ts", "customer_id", "stock_code", "quantity", "price", "country", "is_cancel"])
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def test_label_is_the_next_cancellation_inside_the_window():
    orders = build_orders(toy())
    assert orders["label"].tolist() == [True, False, True]
    assert CANCEL_WINDOW_DAYS == 90


def test_cancellation_rows_are_not_in_the_order_table():
    orders = build_orders(toy())
    assert not orders["invoice"].astype(str).str.startswith("C").any()


def test_history_never_uses_the_rows_own_label():
    orders = build_orders(toy())
    d = build(orders)
    first = d.iloc[0]
    assert first["customer_prior_cancels"] == 0
    assert first["customer_prior_lines"] == 0
    assert first["item_prior_sales"] == 0
    # customer 1 never orders again in this toy, so nothing to check there;
    # customer 2's second line must see the first line and not its own outcome
    cust2 = d[d["customer_id"] == 2].sort_values("ts")
    assert cust2.iloc[1]["customer_prior_lines"] == 1
    assert cust2.iloc[1]["customer_prior_rate"] == 0.0
    assert cust2.iloc[1]["item_prior_sales"] == 1


def test_prior_rate_reflects_earlier_cancellations_only():
    d = build(build_orders(toy()))
    cust2 = d[d["customer_id"] == 2].sort_values("ts")
    assert cust2.iloc[1]["customer_prior_lines"] == 1
    assert cust2.iloc[1]["customer_prior_rate"] == 0.0


def test_precision_at_takes_the_top_fraction():
    scores = np.array([0.9, 0.8, 0.1, 0.05])
    y = np.array([1, 0, 0, 0])
    assert precision_at(scores, y, 0.25) == 1.0
    assert precision_at(scores, y, 1.0) == 0.25


def test_features_are_finite():
    d = build(build_orders(toy()))
    for col in ["log_line_total", "customer_tenure_days", "item_prior_rate"]:
        assert np.isfinite(d[col]).all()

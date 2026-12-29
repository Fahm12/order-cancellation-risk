"""Train and backtest the cancellation model. Prints the numbers the README quotes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

from src.data import load_raw, build_orders
from src.features import build, NUMERIC

SPLIT = "2011-06-01"
TOP_FRACTION = 0.10


def precision_at(scores: np.ndarray, y: np.ndarray, fraction: float) -> float:
    k = max(1, int(len(scores) * fraction))
    idx = np.argsort(-scores)[:k]
    return float(y[idx].mean())


def export_model(pipeline: Pipeline, path: Path) -> None:
    """Export the linear model so the demo page can score a line in the browser."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    scaler = pre.named_transformers_["num"]
    encoder = pre.named_transformers_["cat"]
    countries = list(encoder.categories_[0])
    n_num = len(NUMERIC)
    payload = {
        "features": NUMERIC,
        "mean": [round(float(v), 6) for v in scaler.mean_],
        "scale": [round(float(v), 6) for v in scaler.scale_],
        "coef": [round(float(v), 6) for v in clf.coef_[0][:n_num]],
        "countries": countries,
        "country_coef": {c: round(float(v), 6) for c, v in zip(countries, clf.coef_[0][n_num:])},
        "intercept": round(float(clf.intercept_[0]), 6),
        "note": "logistic regression, trained on lines before 2011-06-01",
    }
    path.write_text(json.dumps(payload, indent=2))


def main() -> int:
    raw = Path("data/orders.pkl")
    if raw.exists():
        orders = pd.read_pickle(raw)
    else:
        orders = build_orders(load_raw())
    d = build(orders)

    train = d[d["ts"] < SPLIT]
    test = d[d["ts"] >= SPLIT]
    X_tr, y_tr = train[NUMERIC + ["country_group"]], train["label"].astype(int)
    X_te, y_te = test[NUMERIC + ["country_group"]], test["label"].astype(int)

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["country_group"]),
    ])
    logit = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])
    logit.fit(X_tr, y_tr)
    p_logit = logit.predict_proba(X_te)[:, 1]

    boost = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0)
    boost.fit(pd.get_dummies(X_tr, columns=["country_group"]), y_tr)
    p_boost = boost.predict_proba(pd.get_dummies(X_te, columns=["country_group"]).reindex(
        columns=pd.get_dummies(X_tr, columns=["country_group"]).columns, fill_value=0))[:, 1]

    base = float(y_te.mean())
    rule_score = test["customer_prior_cancels"].to_numpy()
    results = {
        "split": SPLIT,
        "train_lines": int(len(train)), "test_lines": int(len(test)),
        "train_rate": round(float(y_tr.mean()), 4), "test_rate": round(base, 4),
        "top_fraction": TOP_FRACTION,
        "base_rate": round(base, 4),
        "rule_prior_cancels": {
            "auc": round(float(roc_auc_score(y_te, rule_score)), 4),
            "precision_at_10pct": round(precision_at(rule_score, y_te.to_numpy(), TOP_FRACTION), 4),
        },
        "logistic": {
            "auc": round(float(roc_auc_score(y_te, p_logit)), 4),
            "average_precision": round(float(average_precision_score(y_te, p_logit)), 4),
            "precision_at_10pct": round(precision_at(p_logit, y_te.to_numpy(), TOP_FRACTION), 4),
        },
        "boosting": {
            "auc": round(float(roc_auc_score(y_te, p_boost)), 4),
            "average_precision": round(float(average_precision_score(y_te, p_boost)), 4),
            "precision_at_10pct": round(precision_at(p_boost, y_te.to_numpy(), TOP_FRACTION), 4),
        },
    }
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps(results, indent=2))
    export_model(logit, Path("docs/model.json"))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

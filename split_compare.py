"""Same features, two splits: random and by time."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.features import build, NUMERIC

orders = pd.read_pickle("data/orders.pkl")
d = build(orders)
X = d[NUMERIC + ["country_group"]]; y = d["label"].astype(int)

def fit_eval(train_idx, test_idx):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), ["country_group"])])
    m = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])
    m.fit(X.iloc[train_idx], y.iloc[train_idx])
    p = m.predict_proba(X.iloc[test_idx])[:, 1]
    return roc_auc_score(y.iloc[test_idx], p)

n = len(d)
rng = np.random.default_rng(0)
perm = rng.permutation(n)
cut = int(n * 0.7)
random_auc = fit_eval(perm[:cut], perm[cut:])

ts = d["ts"].to_numpy()
cutoff = np.sort(ts)[int(n * 0.7)]
time_auc = fit_eval(np.where(ts < cutoff)[0], np.where(ts >= cutoff)[0])

print(f"random split AUC  {random_auc:.4f}")
print(f"time split AUC    {time_auc:.4f}")
print(f"gap               {random_auc - time_auc:.4f}")

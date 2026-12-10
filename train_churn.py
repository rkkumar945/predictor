"""Customer churn model: feature engineering, training, evaluation and scoring.
Usage: python train_churn.py --data data/online_retail_II.csv --out outputs
Churn = no purchase in the 90 days after the snapshot date.
"""
import argparse, os
import numpy as np
import pandas as pd

FEATURES = ["recency_days", "tenure_days", "frequency", "monetary", "avg_order_value",
            "orders_last_90d", "spend_last_90d", "distinct_products", "units",
            "cancelled_orders", "cancel_rate", "days_between_orders", "is_uk"]
LOG_COLS = [c for c in FEATURES if c not in ("cancel_rate", "is_uk")]
LABELS = {
    "recency_days": "Days since last purchase", "tenure_days": "Customer tenure (days)",
    "frequency": "Total orders", "monetary": "Total spend", "avg_order_value": "Average order value",
    "orders_last_90d": "Orders in last 90 days", "spend_last_90d": "Spend in last 90 days",
    "distinct_products": "Distinct products bought", "units": "Total units bought",
    "cancelled_orders": "Cancelled orders", "cancel_rate": "Cancellation rate",
    "days_between_orders": "Avg days between orders", "is_uk": "UK customer"}


def load(path):
    raw = pd.read_csv(path, dtype={"Invoice": str, "StockCode": str})
    raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"], format="mixed")
    raw = raw[raw["Customer ID"].notna()].copy()
    raw["customer_id"] = raw["Customer ID"].astype("int64").astype(str)
    raw["is_cancel"] = raw["Invoice"].str.startswith("C")
    raw["revenue"] = raw["Quantity"] * raw["Price"]
    sales = raw[(~raw["is_cancel"]) & (raw["Quantity"] > 0) & (raw["Price"] > 0)]
    return sales, raw[raw["is_cancel"]]


def build_features(sales, cancels, as_of):
    s = sales[sales["InvoiceDate"] <= as_of]
    c = cancels[cancels["InvoiceDate"] <= as_of]
    inv = s.groupby(["customer_id", "Invoice"]).agg(dt=("InvoiceDate", "max"), rev=("revenue", "sum")).reset_index()
    g = inv.groupby("customer_id")
    f = pd.DataFrame({
        "recency_days": (as_of - g["dt"].max()).dt.days,
        "tenure_days": (as_of - g["dt"].min()).dt.days,
        "frequency": g["Invoice"].nunique(),
        "monetary": g["rev"].sum(),
        "avg_order_value": g["rev"].mean(),
    })
    recent = inv[inv["dt"] > as_of - pd.Timedelta(days=90)].groupby("customer_id")
    f["orders_last_90d"] = recent["Invoice"].nunique()
    f["spend_last_90d"] = recent["rev"].sum()
    gl = s.groupby("customer_id")
    f["distinct_products"] = gl["StockCode"].nunique()
    f["units"] = gl["Quantity"].sum()
    f["cancelled_orders"] = c.groupby("customer_id")["Invoice"].nunique()
    f["country"] = gl["Country"].agg(lambda x: x.mode().iat[0])
    f["is_uk"] = (f["country"] == "United Kingdom").astype(int)
    f = f.fillna({"orders_last_90d": 0, "spend_last_90d": 0, "cancelled_orders": 0})
    f["cancel_rate"] = f["cancelled_orders"] / (f["frequency"] + f["cancelled_orders"])
    f["days_between_orders"] = np.where(f["frequency"] > 1, f["tenure_days"] / (f["frequency"] - 1), f["tenure_days"])
    return f


def transform(df):
    X = df[FEATURES].astype(float).copy()
    for c in LOG_COLS:
        X[c] = np.log1p(X[c].clip(lower=0))
    return X


def fit_logreg(X, y, l2=0.1, lr=0.1, iters=4000):
    w, b = np.zeros(X.shape[1]), 0.0
    pos = y.mean()
    sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))  # class-balanced weights
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = sw * (p - y)
        w -= lr * (X.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return w, b


def proba(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))


def metrics(y, pred, prob=None):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    auc = np.nan
    if prob is not None:
        r = pd.Series(prob).rank().values
        npos = (y == 1).sum(); nneg = len(y) - npos
        auc = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, f1=f1, specificity=spec,
                balanced_accuracy=(rec + spec) / 2, roc_auc=auc, tp=tp, fp=fp, fn=fn, tn=tn)


def fmt(c, v):
    if c in ("monetary", "avg_order_value", "spend_last_90d"):
        return f"\u00a3{v:,.0f}"
    if c == "cancel_rate":
        return f"{v:.0%}"
    if c == "is_uk":
        return "Yes" if v == 1 else "No"
    return f"{v:,.0f}"


def main(data, out):
    os.makedirs(out, exist_ok=True)
    sales, cancels = load(data)
    end_date = sales["InvoiceDate"].max()
    cutoff = end_date - pd.Timedelta(days=90)

    train = build_features(sales, cancels, cutoff)
    future = set(sales.loc[sales["InvoiceDate"] > cutoff, "customer_id"])
    train["churned"] = (~train.index.isin(future)).astype(int)

    X = transform(train); y = train["churned"].values
    idx = np.random.default_rng(42).permutation(len(X)); n = len(idx)
    tr, va, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
    mu, sd = X.iloc[tr].mean(), X.iloc[tr].std().replace(0, 1)
    Z = ((X - mu) / sd).values

    w, b = fit_logreg(Z[tr], y[tr])
    p_va = proba(Z[va], w, b)
    grid = np.arange(0.2, 0.81, 0.01)
    thr = float(grid[int(np.argmax([metrics(y[va], (p_va >= t).astype(int))["f1"] for t in grid]))])

    p_te = proba(Z[te], w, b); y_te = y[te]
    mm = pd.DataFrame([
        {"model": "Logistic regression (tuned threshold)", **metrics(y_te, (p_te >= thr).astype(int), p_te), "threshold": thr},
        {"model": "Logistic regression (0.5 threshold)", **metrics(y_te, (p_te >= .5).astype(int), p_te), "threshold": .5},
        {"model": "Baseline: no purchase in last 90 days", **metrics(y_te, (train["orders_last_90d"].values[te] == 0).astype(int))},
        {"model": "Baseline: predict everyone churns", **metrics(y_te, np.ones_like(y_te))},
    ])
    mm.to_csv(f"{out}/model_metrics.csv", index=False)

    fi = pd.DataFrame({"feature": [LABELS[c] for c in FEATURES], "coefficient": w})
    fi["direction"] = np.where(w > 0, "Increases churn risk", "Reduces churn risk")
    fi["abs_importance"] = np.abs(w)
    fi.sort_values("abs_importance", ascending=False).to_csv(f"{out}/feature_importance.csv", index=False)

    score = build_features(sales, cancels, end_date)
    Zs = ((transform(score) - mu) / sd).values
    probs = proba(Zs, w, b); contrib = Zs * w
    rows = []
    for i, cid in enumerate(score.index):
        for rank, j in enumerate(np.argsort(-np.abs(contrib[i]))[:3], 1):
            c = FEATURES[j]
            rows.append({"customer_id": cid, "reason_rank": rank, "feature": LABELS[c],
                         "value": fmt(c, score.iloc[i][c]), "impact": float(contrib[i, j]),
                         "effect": "Increases churn risk" if contrib[i, j] > 0 else "Reduces churn risk"})
    reasons = pd.DataFrame(rows)
    reasons.to_csv(f"{out}/churn_reasons.csv", index=False)

    pred = score.reset_index()[["customer_id", "country", "recency_days", "frequency", "monetary",
                                "orders_last_90d", "spend_last_90d", "tenure_days", "cancel_rate"]].copy()
    pred["churn_probability"] = probs.round(4)
    pred["prediction"] = np.where(probs >= thr, "Will churn", "Will stay")
    pred["risk_level"] = pd.cut(probs, [-1, .33, .66, 2], labels=["Low", "Medium", "High"]).astype(str)
    pred.to_csv(f"{out}/churn_predictions.csv", index=False)
    print(mm.round(3).to_string())
    print(f"Threshold {thr:.2f}; scored {len(pred)} customers as of {end_date}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/online_retail_II.csv")
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    main(a.data, a.out)

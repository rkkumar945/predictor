"""Churn predictor web app. Run: streamlit run app.py  (after python train_churn.py)"""
import pandas as pd
import streamlit as st

OUT = "outputs"
st.set_page_config(page_title="Customer churn predictor", layout="wide")


@st.cache_data
def load():
    p = pd.read_csv(f"{OUT}/churn_predictions.csv", dtype={"customer_id": str})
    r = pd.read_csv(f"{OUT}/churn_reasons.csv", dtype={"customer_id": str})
    m = pd.read_csv(f"{OUT}/model_metrics.csv")
    f = pd.read_csv(f"{OUT}/feature_importance.csv")
    return p, r, m, f


preds, reasons, metrics, fi = load()
st.title("Customer churn predictor")
st.caption("Churn = no purchase in the next 90 days after the last date in the data.")

st.header("Customer lookup / \u0917\u094d\u0930\u093e\u0939\u0915 \u0916\u094b\u091c\u0947\u0902")
cid = st.text_input("Enter Customer ID", placeholder="e.g. 12346").strip().removesuffix(".0")
if cid:
    row = preds[preds["customer_id"] == cid]
    if row.empty:
        st.warning(f"Customer ID {cid} not found among {len(preds)} scored customers.")
    else:
        c = row.iloc[0]
        churn = c["prediction"] == "Will churn"
        (st.error if churn else st.success)(
            f"**{c['prediction']}** \u00b7 churn probability {c['churn_probability']:.1%} \u00b7 risk {c['risk_level']}")
        cols = st.columns(4)
        cols[0].metric("Days since last purchase", int(c["recency_days"]))
        cols[1].metric("Total orders", int(c["frequency"]))
        cols[2].metric("Total spend", f"\u00a3{c['monetary']:,.0f}")
        cols[3].metric("Orders last 90d", int(c["orders_last_90d"]))
        st.subheader("Why? / \u092e\u0949\u0921\u0932 \u0928\u0947 \u0910\u0938\u093e \u0915\u094d\u092f\u094b\u0902 \u0915\u0939\u093e")
        for _, r in reasons[reasons["customer_id"] == cid].sort_values("reason_rank").iterrows():
            icon = "\U0001F534" if r["impact"] > 0 else "\U0001F7E2"
            st.write(f"{icon} **{r['feature']}** = {r['value']} \u2014 {r['effect']} ({r['impact']:+.2f} log-odds)")

st.header("Model quality \u2014 beyond accuracy")
m = metrics.iloc[0]
k = st.columns(7)
for col, (name, key) in zip(k, [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("Accuracy", "accuracy"),
                                ("Balanced acc.", "balanced_accuracy"), ("Specificity", "specificity"), ("ROC AUC", "roc_auc")]):
    col.metric(name, f"{m[key]:.3f}" if key == "roc_auc" else f"{m[key]:.1%}")
st.caption(f"{m['model']}, threshold {m['threshold']:.2f}")
c1, c2 = st.columns([1, 2])
c1.subheader("Confusion matrix")
c1.table(pd.DataFrame({"Predicted churn": [int(m.tp), int(m.fp)], "Predicted stay": [int(m.fn), int(m.tn)]},
                      index=["Actually churned", "Actually stayed"]))
c2.subheader("Model comparison")
c2.dataframe(metrics[["model", "precision", "recall", "f1", "accuracy", "balanced_accuracy", "roc_auc"]].round(3), hide_index=True)

st.header("Feature importance")
st.bar_chart(fi.set_index("feature")["abs_importance"].sort_values())

// Original Hex Generative app source. Runs only inside Hex (uses app/_data.js and Hex components).
import "app/app.css";
import { React, render, useHexData, useHexConfig, useHexUiState } from "app/_data.js";
import { DataTable } from "app/components/DataTable.js";
import { CartesianChart } from "app/components/CartesianChart.js";

var h = React.createElement;
var pct = (v) => (v == null || isNaN(v) ? "–" : (v * 100).toFixed(1) + "%");
var num = (v, d) => (v == null || isNaN(v) ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d || 0 }));

var normId = (v) => String(v == null ? "" : v).trim().replace(/\.0+$/, "");

function Lookup({ preds, reasons, loading }) {
  const { useState, useMemo } = React;
  const cfg = useHexConfig();
  const [draft, setDraft] = useState(cfg.customer ? String(cfg.customer) : "");
  const cid = draft;
  React.useEffect(() => { if (cfg.customer) setDraft(String(cfg.customer)); }, [cfg.customer]);
  const byId = useMemo(() => {
    const m = {};
    preds.forEach((r) => (m[normId(r.customer_id)] = r));
    return m;
  }, [preds]);
  const examples = useMemo(() => {
    const s = [...preds].sort((a, b) => b.churn_probability - a.churn_probability);
    return [s[0], s[Math.floor(s.length / 2)], s[s.length - 1]].filter(Boolean);
  }, [preds]);
  const key = normId(cid);
  const c = byId[key];
  const rs = reasons.filter((r) => normId(r.customer_id) === key).sort((a, b) => a.reason_rank - b.reason_rank);
  const maxImp = Math.max(0.0001, ...rs.map((r) => Math.abs(r.impact)));
  const churn = c && c.prediction === "Will churn";
  const go = (v) => setDraft(v);

  return h("section", { className: "card", "data-testid": "lookup" },
    h("h2", null, "Customer lookup / ग्राहक खोजें"),
    h("div", { className: "row" },
      h("input", { className: "inp", value: draft, placeholder: "Enter Customer ID, e.g. 12346", onChange: (e) => setDraft(e.target.value), onKeyDown: (e) => { if (e.key === "Enter") { e.preventDefault(); setDraft(normId(e.currentTarget.value)); } } }),
      h("button", { className: "btn", type: "button", onClick: () => setDraft(normId(draft)) }, "Predict")),
    loading && h("p", { className: "muted" }, "Loading customer predictions…"),
    h("div", { className: "muted small" }, "Try: ",
      examples.map((e) => h("a", { key: e.customer_id, className: "chip", onClick: () => go(String(e.customer_id)) }, String(e.customer_id) + " (" + pct(e.churn_probability) + ")"))),
    !loading && key && !c && h("p", { className: "warn" }, `Customer ID "${key}" not found among ${preds.length} scored customers.`),
    c && h("div", { className: "result" },
      h("div", { className: "verdict " + (churn ? "bad" : "good") },
        h("div", { className: "big" }, churn ? "Will churn ⚠️" : "Will stay ✅"),
        h("div", null, `Churn probability: ${pct(c.churn_probability)} · Risk: ${c.risk_level}`),
        h("div", { className: "muted small" }, `Customer ${c.customer_id} · ${c.country} · threshold 34%`)),
      h("div", { className: "facts" },
        [["Days since last purchase", num(c.recency_days)], ["Total orders", num(c.frequency)], ["Total spend", "£" + num(c.monetary)],
         ["Orders last 90d", num(c.orders_last_90d)], ["Spend last 90d", "£" + num(c.spend_last_90d)], ["Tenure (days)", num(c.tenure_days)],
         ["Cancel rate", pct(c.cancel_rate)]].map(([l, v]) => h("div", { key: l, className: "fact" }, h("div", { className: "muted small" }, l), h("div", { className: "fv" }, v)))),
      h("h3", null, "Why? / मॉडल ने ऐसा क्यों कहा"),
      rs.length === 0 ? h("p", { className: "muted" }, "No reasons available.") :
      rs.map((r) => h("div", { key: r.reason_rank, className: "reason" },
        h("div", { className: "rl" }, h("b", null, r.feature), h("span", { className: "muted" }, ` = ${r.value}`)),
        h("div", { className: "bar" }, h("div", { className: r.impact > 0 ? "fill bad" : "fill good", style: { width: (Math.abs(r.impact) / maxImp) * 100 + "%" } })),
        h("div", { className: "small " + (r.impact > 0 ? "tbad" : "tgood") }, `${r.effect} (${r.impact > 0 ? "+" : ""}${r.impact.toFixed(2)} log-odds)`)))));
}

function Metrics({ metrics }) {
  const m = metrics[0];
  if (!m) return null;
  const cards = [["Precision", m.precision, "Of predicted churners, how many really churned"], ["Recall", m.recall, "Of real churners, how many we caught"],
    ["F1 score", m.f1, "Balance of precision & recall"], ["Accuracy", m.accuracy, "Overall correct"], ["Balanced accuracy", m.balanced_accuracy, "Avg of recall & specificity"],
    ["Specificity", m.specificity, "Stayers correctly identified"], ["ROC AUC", m.roc_auc, "Ranking quality (0.5 = random)"]];
  return h("section", { className: "card", "data-testid": "metrics" },
    h("h2", null, "Model quality — beyond accuracy"),
    h("p", { className: "muted small" }, `${m.model}, decision threshold ${Number(m.threshold).toFixed(2)}, evaluated on held-out validation customers.`),
    h("div", { className: "kpis" }, cards.map(([l, v, d]) => h("div", { key: l, className: "kpi" },
      h("div", { className: "muted small" }, l), h("div", { className: "kv" }, l === "ROC AUC" ? Number(v).toFixed(3) : pct(v)), h("div", { className: "muted tiny" }, d)))),
    h("div", { className: "two" },
      h("div", null, h("h3", null, "Confusion matrix"),
        h("table", { className: "cm" },
          h("thead", null, h("tr", null, h("th"), h("th", null, "Predicted churn"), h("th", null, "Predicted stay"))),
          h("tbody", null,
            h("tr", null, h("th", null, "Actually churned"), h("td", { className: "ok" }, `TP ${num(m.tp)}`), h("td", { className: "ko" }, `FN ${num(m.fn)}`)),
            h("tr", null, h("th", null, "Actually stayed"), h("td", { className: "ko" }, `FP ${num(m.fp)}`), h("td", { className: "ok" }, `TN ${num(m.tn)}`))))),
      h("div", null, h("h3", null, "Model comparison"),
        h(DataTable, { data: metrics, density: "compact", title: "model-comparison", columns: [
          { key: "model", label: "Model" }, { key: "precision", label: "Precision", format: "percent" }, { key: "recall", label: "Recall", format: "percent" },
          { key: "f1", label: "F1", format: "percent" }, { key: "accuracy", label: "Accuracy", format: "percent" },
          { key: "balanced_accuracy", label: "Bal. acc.", format: "percent" }, { key: "roc_auc", label: "ROC AUC", format: "decimal" }] }))));
}

function App() {
  const p = useHexData("01a25be8-329a-7752-b3d4-1ebe8208fd0c");
  const r = useHexData("01a25be8-3a0a-7352-b153-36283781e8e2");
  const m = useHexData("01a25be8-41bc-773a-a19d-2e378720aa93");
  const f = useHexData("01a25be8-4850-73c2-99b8-74c9ae25f756");
  return h("div", { className: "app-container" },
    h("h1", null, "Customer churn predictor"),
    h("p", { className: "muted" }, "Churn = no purchase in the next 90 days after 4 Dec 2011. Enter a customer ID to see the prediction and the reasons behind it."),
    p.status === "ERRORED" ? h("div", { className: "card warn" }, "Predictions failed to load.") : h(Lookup, { preds: p.rows || [], reasons: r.rows || [], loading: !p.hasData }),
    m.hasData && h(Metrics, { metrics: m.rows }),
    f.hasData && h("section", { className: "card", "data-testid": "importance" },
      h("h2", null, "Feature importance (model-wide)"),
      h("div", { style: { height: 420 } }, h(CartesianChart, { instanceId: "feature-importance", data: f.rows, title: "Absolute coefficient by feature", baseAxisField: "feature", valueAxisField: "abs_importance",
        orientation: "horizontal", markMode: "grouped-bar", dataLabelsVisible: true, valueAxisTitle: "Importance (|Coefficient|)", baseAxisTitle: "Feature", valueAxisNumericFormat: ".2f" }))));
}

render(h(App));

"""Streamlit dashboard: results, data insights, live prediction and monitoring.

Run from the project root:  streamlit run dashboard/app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# make "src" importable when streamlit starts this file
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bank_marketing import config  # noqa: E402
from src.bank_marketing.monitor import (  # noqa: E402
    compute_drift,
    drift_status,
    load_logged_inputs,
    log_prediction,
)
from src.bank_marketing.predict import Predictor  # noqa: E402

st.set_page_config(page_title="Bank Marketing AI", page_icon="🏦", layout="wide")


# ---------- helper functions ----------
def read_json(path):
    """Read a json file, or return None if it does not exist yet."""
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_resource
def get_predictor():
    """Load the model once (cached between clicks)."""
    return Predictor()


# ---------- load saved results ----------
metadata = read_json(config.METADATA_FILE)
metrics = read_json(config.METRICS_FILE)
analysis = read_json(config.ANALYSIS_FILE)
reference = read_json(config.REFERENCE_FILE)

st.title("🏦 Bank Marketing Response Prediction")
st.caption("B143 AI Studio · predicts whether a customer will say yes to a term deposit offer")

if not (metadata and metrics and analysis):
    st.error("No results found yet. Run `python -m src.bank_marketing.train` first, then refresh.")
    st.stop()

final = metrics["final_test"]
tab_overview, tab_data, tab_model, tab_fair, tab_predict, tab_monitor = st.tabs(
    ["Overview", "Data insights", "Model performance", "Responsible AI", "Try a prediction", "Monitoring"]
)

# ---------- tab 1: overview ----------
with tab_overview:
    st.subheader("Final model (scored once on the untouched test set)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC", final["roc_auc"])
    c2.metric("PR-AUC", final["pr_auc"])
    c3.metric("Recall", final["recall"])
    c4.metric("Precision", final["precision"])
    c5.metric("Threshold", final["threshold"])
    st.write(
        f"**Model:** `{metadata['model_name']}` · **version:** `{metadata['model_version']}` · "
        f"**rows used:** {metadata['rows']:,} · **data hash:** `{metadata['data_hash']}`"
    )

    st.subheader("Model comparison (3-5 fold cross-validation on the training set)")
    comparison = pd.DataFrame(metrics["cv_comparison"]).T
    left, right = st.columns([1, 1])
    left.dataframe(comparison, use_container_width=True)
    right.bar_chart(comparison)
    st.caption(
        "The baseline always predicts the average yes rate, so its ROC-AUC is 0.5. "
        "The best model is chosen by PR-AUC because only a small share of customers say yes."
    )

    st.subheader("Baseline vs final model on the test set")
    st.dataframe(
        pd.DataFrame({"baseline": metrics["baseline_test"], "final model": final}),
        use_container_width=True,
    )

# ---------- tab 2: data insights ----------
with tab_data:
    eda = analysis["eda"]
    st.subheader("Target balance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{eda['rows']:,}")
    c2.metric("Said yes", f"{eda['class_counts']['yes']:,}")
    c3.metric("Yes rate", f"{eda['yes_rate']:.1%}")
    st.caption("Classes are imbalanced, so accuracy is misleading. We use ROC-AUC, PR-AUC and a cost-based threshold.")

    st.subheader("Yes rate by column")
    column = st.selectbox("Choose a column", list(eda["yes_rate_by_category"].keys()), index=7)
    rates = pd.Series(eda["yes_rate_by_category"][column]).sort_values()
    st.bar_chart(rates)
    st.caption("Look for groups with a clearly higher or lower yes rate than the overall average.")

    st.subheader("Interest rate (euribor3m) for yes vs no customers")
    hist = pd.DataFrame(
        {"no": eda["euribor_hist"]["no"], "yes": eda["euribor_hist"]["yes"]},
        index=eda["euribor_hist"]["bins"],
    )
    st.line_chart(hist)

    st.subheader("Average of numeric columns")
    st.dataframe(pd.DataFrame(eda["numeric_means"]), use_container_width=True)

    st.subheader("Why `duration` is NOT used (data leakage)")
    dc = eda["duration_check"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg call (no)", f"{dc['avg_seconds_no']:.0f}s")
    c2.metric("Avg call (yes)", f"{dc['avg_seconds_yes']:.0f}s")
    c3.metric("Yes rate, calls < 60s", f"{dc['yes_rate_under_60s']:.1%}")
    c4.metric("Yes rate, calls > 600s", f"{dc['yes_rate_over_600s']:.1%}")
    st.info("Call length is only known after the call ends, so it cannot help us decide whom to call. Using it would leak the answer.")

# ---------- tab 3: model performance ----------
with tab_model:
    st.subheader("Evaluation plots (test set)")
    plot_file = config.REPORTS_DIR / "evaluation_plots.png"
    if plot_file.exists():
        st.image(str(plot_file))

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion counts")
        st.dataframe(
            pd.DataFrame(
                [[final["tn"], final["fp"]], [final["fn"], final["tp"]]],
                index=["Actual no", "Actual yes"],
                columns=["Predicted no", "Predicted yes"],
            )
        )
        st.subheader("Business cost by threshold")
        cost = pd.DataFrame(analysis["cost_curve"]).set_index("threshold")
        st.line_chart(cost)
        st.caption(
            f"Cost = wasted calls x {config.COST_FALSE_POSITIVE} + missed buyers x "
            f"{config.COST_FALSE_NEGATIVE} (assumption). The chosen threshold is {final['threshold']}."
        )
    with right:
        st.subheader("Cumulative gains")
        gains = pd.DataFrame(analysis["gains"]).set_index("customers_called_pct")
        gains["random calling"] = gains.index
        st.line_chart(gains)
        st.caption("Calling the top-ranked customers first finds far more buyers than calling at random.")

        st.subheader("Top features (permutation importance)")
        importance = pd.Series(analysis["importance"]).head(10)
        st.bar_chart(importance)

# ---------- tab 4: responsible AI ----------
with tab_fair:
    st.subheader("Performance by age group (test set)")
    ages = pd.DataFrame(analysis["age_groups"]).set_index("age_group")
    st.dataframe(ages, use_container_width=True)
    st.bar_chart(ages[["actual_yes_rate", "predicted_contact_rate", "recall"]])
    st.caption(
        "Big gaps in recall or contact rate between groups would be a fairness warning. "
        "Small groups give less stable numbers."
    )
    st.markdown(
        "**Other responsible-AI notes:** the model only supports a human marketing decision; "
        "`duration` is excluded to avoid leakage; data is from 2008-2010 and one bank, so "
        "results may not transfer; predictions are logged for audit and drift monitoring."
    )

# ---------- tab 5: live prediction ----------
with tab_predict:
    st.subheader("Score one customer")
    options = {col: sorted(values.keys()) for col, values in reference["categorical"].items()}

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("age", 17, 100, 35)
        job = c1.selectbox("job", options["job"])
        marital = c1.selectbox("marital", options["marital"])
        education = c1.selectbox("education", options["education"])
        default = c1.selectbox("default (credit in default)", options["default"])
        housing = c2.selectbox("housing loan", options["housing"])
        loan = c2.selectbox("personal loan", options["loan"])
        contact = c2.selectbox("contact type", options["contact"])
        month = c2.selectbox("month", options["month"], index=options["month"].index("may"))
        day_of_week = c2.selectbox("day of week", options["day_of_week"])
        campaign = c3.number_input("campaign (contacts this campaign)", 1, 100, 2)
        pdays = c3.number_input("pdays (999 = never contacted)", 0, 999, 999)
        previous = c3.number_input("previous (earlier contacts)", 0, 100, 0)
        poutcome = c3.selectbox("previous outcome", options["poutcome"], index=options["poutcome"].index("nonexistent"))
        c4, c5, c6, c7, c8 = st.columns(5)
        emp_var_rate = c4.number_input("emp_var_rate", value=1.1)
        cons_price_idx = c5.number_input("cons_price_idx", value=93.994)
        cons_conf_idx = c6.number_input("cons_conf_idx", value=-36.4)
        euribor3m = c7.number_input("euribor3m", value=4.857)
        nr_employed = c8.number_input("nr_employed", value=5191.0)
        submitted = st.form_submit_button("Predict")

    if submitted:
        record = {
            "age": int(age), "job": job, "marital": marital, "education": education,
            "default": default, "housing": housing, "loan": loan, "contact": contact,
            "month": month, "day_of_week": day_of_week, "campaign": int(campaign),
            "pdays": int(pdays), "previous": int(previous), "poutcome": poutcome,
            "emp_var_rate": emp_var_rate, "cons_price_idx": cons_price_idx,
            "cons_conf_idx": cons_conf_idx, "euribor3m": euribor3m, "nr_employed": nr_employed,
        }
        predictor = get_predictor()
        result = predictor.predict_one(record)
        log_prediction(record, result["probability"], result["decision"], result["model_version"])

        st.metric("Probability of yes", f"{result['probability']:.1%}")
        st.progress(min(result["probability"], 1.0))
        if result["decision"] == "contact":
            st.success(f"Decision: CONTACT (probability is above the {result['threshold']} threshold)")
        else:
            st.warning(f"Decision: DO NOT CONTACT (probability is below the {result['threshold']} threshold)")

# ---------- tab 6: monitoring ----------
with tab_monitor:
    st.subheader("Logged predictions and data drift")
    inputs, outputs = load_logged_inputs()
    if len(inputs) == 0:
        st.info("No predictions logged yet. Use the 'Try a prediction' tab or the API, then come back.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Predictions logged", len(inputs))
        c2.metric("Average probability", f"{outputs['probability'].mean():.3f}")
        c3.metric("Share contacted", f"{(outputs['decision'] == 'contact').mean():.1%}")
        st.line_chart(outputs["probability"])

        if len(inputs) < 30:
            st.warning("Fewer than 30 predictions: drift numbers (PSI) are very noisy. Log more predictions.")
        drift = compute_drift(inputs, reference)
        table = pd.DataFrame({"PSI": drift})
        table["status"] = table["PSI"].apply(drift_status)
        table = table.sort_values("PSI", ascending=False)
        st.dataframe(table, use_container_width=True)
        st.bar_chart(table["PSI"])
        st.caption("PSI below 0.1 = OK, 0.1 to 0.25 = watch, above 0.25 = alert (consider retraining).")

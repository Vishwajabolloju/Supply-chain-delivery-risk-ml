import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DataCo Delivery Predictor", page_icon="📦", layout="centered")
st.title("📦 Supply Chain Delivery & Risk Predictor")
st.write("Predict **estimated delivery days** and **late-delivery risk** before an order ships.")

MODEL_DIR = "."


@st.cache_resource
def load_models():
    reg_bundle = joblib.load(f"{MODEL_DIR}/step5_best_regressor.joblib")
    clf_bundle = joblib.load(f"{MODEL_DIR}/step6_best_classifier.joblib")
    return reg_bundle, clf_bundle


try:
    reg_bundle, clf_bundle = load_models()
    reg_model = reg_bundle["model"] if isinstance(reg_bundle, dict) and "model" in reg_bundle else reg_bundle
    clf_model = clf_bundle["model"] if isinstance(clf_bundle, dict) and "model" in clf_bundle else clf_bundle
    feature_names = (
        list(reg_bundle["feature_names"])
        if isinstance(reg_bundle, dict) and "feature_names" in reg_bundle
        else list(getattr(reg_model, "feature_names_in_", []))
    )
except Exception as e:
    st.error(f"Could not load model files from `{MODEL_DIR}`: {e}")
    st.stop()
    

if not feature_names:
    st.error("Feature names were not found inside the saved model bundle.")
    st.stop()

st.subheader("Enter Order Details")

col1, col2 = st.columns(2)
with col1:
    shipping_mode = st.selectbox(
        "Shipping Mode",
        ["Standard Class", "Second Class", "First Class", "Same Day"],
    )
    scheduled_days = st.number_input("Scheduled Shipping Days", min_value=0, max_value=10, value=4)
    hist_transit = st.number_input(
        "Historical Avg Transit Days", min_value=0.0, max_value=10.0, value=3.5, step=0.1
    )

with col2:
    hist_late_rate = st.slider("Historical Late Rate (Route/Group)", 0.0, 1.0, 0.55, 0.01)
    order_status = st.selectbox("Order Status", ["COMPLETE", "CLOSED", "PENDING", "CANCELED", "PROCESSING"])
    order_month = st.slider("Order Month", 1, 12, 6)

input_row = pd.DataFrame(0.0, index=[0], columns=feature_names)

field_map = {
    "Days for shipment (scheduled)": float(scheduled_days),
    "hist_transit_days": float(hist_transit),
    "hist_late_rate": float(hist_late_rate),
    "order_month": float(order_month),
}
for col, val in field_map.items():
    if col in input_row.columns:
        input_row[col] = val

for one_hot_col in (f"Shipping Mode_{shipping_mode}", f"Order Status_{order_status}"):
    if one_hot_col in input_row.columns:
        input_row[one_hot_col] = 1.0

if st.button("Predict Delivery & Risk", type="primary"):
    eta_days = float(reg_model.predict(input_row)[0])
    late_prob = float(clf_model.predict_proba(input_row)[0, 1])
    on_time_prob = 1.0 - late_prob

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Estimated Delivery Time", f"{eta_days:.2f} days")
    m2.metric("Late Delivery Risk", f"{late_prob * 100:.1f}%")

    if late_prob >= 0.50:
        st.error(f"High risk of late delivery ({late_prob * 100:.1f}% late vs {on_time_prob * 100:.1f}% on-time).")
    else:
        st.success(f"Low/Moderate risk of late delivery ({on_time_prob * 100:.1f}% on-time vs {late_prob * 100:.1f}% late).")

    reg_name = reg_bundle.get("name", type(reg_model).__name__) if isinstance(reg_bundle, dict) else type(reg_model).__name__
    clf_name = clf_bundle.get("name", type(clf_model).__name__) if isinstance(clf_bundle, dict) else type(clf_model).__name__
    st.caption(f"Models: {reg_name} (ETA) · {clf_name} (Risk)")
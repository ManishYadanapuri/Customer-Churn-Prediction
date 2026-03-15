import streamlit as st
import joblib
import numpy as np

# ── Load saved model & scaler ─────────────────────────────
model  = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')

# ── Page Config ───────────────────────────────────────────
st.set_page_config(page_title="Churn Predictor", page_icon="🔮", layout="centered")

st.title("🔮 Customer Churn Predictor")
st.markdown("Fill in the customer details below to predict if they will churn.")
st.divider()

# ── Input Form ────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    gender          = st.selectbox("Gender",           ["Male", "Female"])
    senior          = st.selectbox("Senior Citizen",   ["No", "Yes"])
    partner         = st.selectbox("Partner",          ["No", "Yes"])
    dependents      = st.selectbox("Dependents",       ["No", "Yes"])
    tenure          = st.slider("Tenure (months)",     0, 72, 12)
    phone           = st.selectbox("Phone Service",    ["No", "Yes"])
    multiple_lines  = st.selectbox("Multiple Lines",   ["No", "Yes"])
    internet        = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    online_sec      = st.selectbox("Online Security",  ["No", "Yes"])
    online_bkp      = st.selectbox("Online Backup",    ["No", "Yes"])
    device_prot     = st.selectbox("Device Protection",["No", "Yes"])
    tech_support    = st.selectbox("Tech Support",     ["No", "Yes"])
    streaming_tv    = st.selectbox("Streaming TV",     ["No", "Yes"])
    streaming_mov   = st.selectbox("Streaming Movies", ["No", "Yes"])
    contract        = st.selectbox("Contract",         ["Month-to-month", "One year", "Two year"])
    payment         = st.selectbox("Payment Method",   ["Electronic check", "Mailed check",
                                                        "Bank transfer", "Credit card"])

st.divider()
monthly_charges = st.number_input("Monthly Charges ($)",  min_value=0.0, max_value=200.0, value=65.0)
total_charges   = st.number_input("Total Charges ($)",    min_value=0.0, max_value=10000.0, value=500.0)
paperless       = st.selectbox("Paperless Billing", ["No", "Yes"])

st.divider()

# ── Encode Inputs (same way as training) ─────────────────
def encode(val, options): return options.index(val)

input_data = np.array([[
    encode(gender,         ["Female", "Male"]),
    1 if senior == "Yes" else 0,
    encode(partner,        ["No", "Yes"]),
    encode(dependents,     ["No", "Yes"]),
    tenure,
    encode(phone,          ["No", "Yes"]),
    encode(multiple_lines, ["No", "Yes"]),
    encode(internet,       ["DSL", "Fiber optic", "No"]),
    encode(online_sec,     ["No", "Yes"]),
    encode(online_bkp,     ["No", "Yes"]),
    encode(device_prot,    ["No", "Yes"]),
    encode(tech_support,   ["No", "Yes"]),
    encode(streaming_tv,   ["No", "Yes"]),
    encode(streaming_mov,  ["No", "Yes"]),
    encode(contract,       ["Month-to-month", "One year", "Two year"]),
    encode(paperless,      ["No", "Yes"]),
    encode(payment,        ["Bank transfer", "Credit card",
                            "Electronic check", "Mailed check"]),
    monthly_charges,
    total_charges
]])

# ── Scale & Predict ───────────────────────────────────────
input_scaled = scaler.transform(input_data)

# ── Predict Button ────────────────────────────────────────
if st.button("🔮 Predict Churn", use_container_width=True):
    prob  = model.predict_proba(input_scaled)[0][1]
    label = model.predict(input_scaled)[0]

    st.divider()
    if label == 1:
        st.error(f"⚠️ This customer is **LIKELY TO CHURN**")
    else:
        st.success(f"✅ This customer is **LIKELY TO STAY**")

    st.metric(label="Churn Probability", value=f"{prob:.1%}")
    st.progress(float(prob))

    # ── Advice ───────────────────────────────────────────
    st.subheader("💡 Suggested Action")
    if prob > 0.7:
        st.warning("🚨 High Risk — Offer discount or upgrade plan immediately!")
    elif prob > 0.4:
        st.warning("🟡 Medium Risk — Send retention email or loyalty reward.")
    else:
        st.info("🟢 Low Risk — Customer is stable. No action needed.")
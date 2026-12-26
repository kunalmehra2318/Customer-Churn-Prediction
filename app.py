from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
model = joblib.load(ROOT / "models" / "churn_model.joblib")
df = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")

st.title("Customer Churn Predictor")

customer = {
    "tenure": st.slider("Months as a customer", 0, 72, 12),
    "MonthlyCharges": st.number_input("Monthly charges", 0.0, 200.0, 70.0),
}
customer["TotalCharges"] = st.number_input(
    "Total charges", 0.0, 10000.0, customer["tenure"] * customer["MonthlyCharges"]
)

internet_extras = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]

for col in df.columns.drop(["customerID", "Churn", *customer]):
    options = sorted(df[col].unique().tolist())
    if col == "MultipleLines":
        if customer["PhoneService"] == "No":
            options = ["No phone service"]
        else:
            options = ["No", "Yes"]
    if col in internet_extras:
        if customer["InternetService"] == "No":
            options = ["No internet service"]
        else:
            options = ["No", "Yes"]
    customer[col] = st.selectbox(col, options)

if st.button("Predict"):
    score = model.predict_proba(pd.DataFrame([customer]))[0, 1]
    st.metric("Churn risk score (0 to 100)", round(score * 100))
    if score >= 0.5:
        st.error("Likely to churn")
    else:
        st.success("Likely to stay")
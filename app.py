from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

model = joblib.load(Path(__file__).parent / "models" / "churn_model.joblib")

# Get the dropdown choices from the saved model
prepare = model.named_steps["prepare"]
columns = prepare.transformers_[1][2]
values = prepare.named_transformers_["cat"].categories_
choices = {col: vals.tolist() for col, vals in zip(columns, values)}

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊")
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

for col, options in choices.items():
    if col == "MultipleLines":
        options = ["No phone service"] if customer["PhoneService"] == "No" else ["No", "Yes"]
    if col in internet_extras:
        options = ["No internet service"] if customer["InternetService"] == "No" else ["No", "Yes"]
    customer[col] = st.selectbox(col, options)

if st.button("Predict"):
    score = model.predict_proba(pd.DataFrame([customer]))[0, 1]
    st.metric("Churn risk score (0 to 100)", round(score * 100))
    if score >= 0.5:
        st.error("Likely to churn")
    else:
        st.success("Likely to stay")
st.markdown('Made with :heart: by **Kunal** and **Nimeeksha**')

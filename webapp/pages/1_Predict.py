import streamlit as st
import pandas as pd
import requests
import os
import json

API_URL = os.getenv("API_URL", "http://api:8000")

st.title("Loan Default Prediction")
tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])

with tab1:
    st.header("Single Loan Application")

    with st.form("single_prediction_form"):
        loan_amnt = st.number_input("Loan Amount", min_value=0)
        annual_inc = st.number_input("Annual Income", min_value=0)
        int_rate = st.slider("Interest Rate (%)", min_value=0.0, max_value=100.0, step=0.1)
        dti = st.slider("Debt-to-Income Ratio", min_value=0.0, max_value=100.0, step=0.1)
        term = st.selectbox("Loan Term", options=[36, 60])

        submit_button = st.form_submit_button(label="Predict")

    if submit_button:
        payload = {
            "features": [
                {"loan_amnt": loan_amnt, "annual_inc": annual_inc, "term": term, "int_rate": int_rate, "dti": dti}
            ]
        }
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)

            if response.status_code == 200:
                st.toast("Prediction successful!")
                result_data = response.json()
                pred = result_data["predictions"][0]
                label = "Fully Paid" if pred["prediction"] == 1 else "Default"
                if pred["prediction"] == 1:
                    st.success(f"Prediction: **{label}**")
                else:
                    st.error(f"Prediction: **{label}**")
                result_df = pd.DataFrame(result_data["predictions"])
                st.dataframe(result_df)
            else:
                st.error(f"API Error: {response.status_code} - {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Could not reach the API. Is the model service running?")

with tab2:
    st.header("Batch Loan Applications")
    uploaded_file = st.file_uploader("Upload CSV file for batch inference", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.dataframe(df.head())

        required = {"loan_amnt", "term", "int_rate", "annual_inc", "dti"}
        if not required.issubset(df.columns):
            st.error(f"CSV must contain columns: {required}")
        elif st.button("Predict Batch"):
            features = json.loads(df[list(required)].to_json(orient="records"))
            payload = {"features": features}

            try:
                response = requests.post(f"{API_URL}/predict", json=payload, timeout=30)

                if response.status_code == 200:
                    st.toast("Batch prediction successful!")
                    result_data = response.json()
                    result_df = pd.DataFrame(result_data["predictions"])
                    st.dataframe(result_df)
                else:
                    st.error(f"API Error: {response.status_code} - {response.text}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Backend server is currently offline or unreachable. "
                    "Please ensure the FastAPI server is running."
                )

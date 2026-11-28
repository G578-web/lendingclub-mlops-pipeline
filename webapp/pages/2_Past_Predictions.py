import os
from datetime import date, datetime, timedelta

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://api:8000")

st.title("Past Predictions")

col1, col2, col3 = st.columns(3)

with col1:
    start_date = st.date_input("Start date", value=date.today() - timedelta(days=30))
with col2:
    end_date = st.date_input("End date", value=date.today())
with col3:
    source = st.selectbox("Source", ["all", "webapp", "scheduled"])

if st.button("Fetch Predictions"):
    params = {
        "source": source,
        "limit": 100,
    }
    if start_date:
        params["start_date"] = datetime.combine(start_date, datetime.min.time()).isoformat()
    if end_date:
        params["end_date"] = datetime.combine(end_date, datetime.max.time()).isoformat()

    try:
        resp = requests.get(f"{API_URL}/past-predictions", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        preds = data["predictions"]
        if preds:
            st.dataframe(pd.DataFrame(preds))
        else:
            st.info("No predictions found for the selected filters.")
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the API. Is the model service running?")
    except requests.exceptions.RequestException as e:
        st.error(f"API error: {e}")

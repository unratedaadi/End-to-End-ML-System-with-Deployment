"""A thin, locally runnable Streamlit prediction interface."""

import requests
import streamlit as st

st.set_page_config(page_title="Adult Income Predictor", page_icon="📈")
st.title("Adult Income Predictor")
st.caption("Portfolio demonstration only — not for real-world eligibility decisions.")
api_url = st.sidebar.text_input("API URL", "http://localhost:8000")
with st.form("prediction"):
    age = st.slider("Age", 17, 100, 35)
    education = st.selectbox("Education", ["Bachelors", "HS-grad", "Masters", "Some-college", "Assoc-voc"])
    education_num = st.number_input("Education years", 1, 16, 13)
    hours = st.slider("Hours per week", 1, 100, 40)
    payload = {
        "age": age, "workclass": st.selectbox("Work class", ["Private", "Self-emp-not-inc", "State-gov"]),
        "education": education, "education_num": education_num,
        "marital_status": st.selectbox("Marital status", ["Never-married", "Married-civ-spouse", "Divorced"]),
        "occupation": st.selectbox("Occupation", ["Prof-specialty", "Exec-managerial", "Sales", "Craft-repair"]),
        "relationship": st.selectbox("Relationship", ["Not-in-family", "Husband", "Own-child"]),
        "capital_gain": st.number_input("Capital gain", min_value=0, value=0),
        "capital_loss": st.number_input("Capital loss", min_value=0, value=0),
        "hours_per_week": hours, "native_country": "United-States",
    }
    submitted = st.form_submit_button("Predict")
if submitted:
    response = requests.post(f"{api_url}/predict", json=payload, timeout=10)
    if response.ok:
        result = response.json()
        st.metric("Probability of income above $50K", f"{result['probability_over_50k']:.1%}")
    else:
        st.error(response.json().get("detail", response.text))

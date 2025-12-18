import streamlit as st
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "models/xgb.joblib"
PDF_PATH = "results/Loan_Eligibility_Report.pdf"

model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Loan Eligibility Advisor", layout="centered")

st.title("AI Powered Loan Eligibility Advisor")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
employment = st.selectbox("Employment Type", ["Salaried", "Self Employed"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

dependents = st.number_input("Dependents", min_value=0, step=1)
app_income = st.number_input("Applicant Income", min_value=0)
co_income = st.number_input("Co-applicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
loan_term = st.number_input("Loan Amount Term (months)", min_value=12, value=360)
credit_history = st.selectbox("Credit History", [1, 0])

if st.button("Check Eligibility"):
    total_income = app_income + co_income
    loan_to_income = loan_amount / (total_income + 1e-6)
    income_per_dependent = total_income / (dependents if dependents > 0 else 1)
    loan_per_term = loan_amount / loan_term

    input_data = {
        "Gender": gender,
        "Married": married,
        "Education": education,
        "Employment Type": employment,
        "Property Area": property_area,
        "Dependents": dependents,
        "Applicant Income": app_income,
        "Co-applicant Income": co_income,
        "Loan Amount": loan_amount,
        "Loan Amount Term": loan_term,
        "Credit History": credit_history,
        "total_income": total_income,
        "loan_amount_num": loan_amount,
        "loan_term": loan_term,
        "loan_to_income": loan_to_income,
        "income_per_dependent": income_per_dependent,
        "loan_per_term": loan_per_term,
        "log_total_income": np.log1p(total_income),
        "log_loan_amount": np.log1p(loan_amount)
    }

    df = pd.DataFrame([input_data])
    prob = model.predict_proba(df)[0, 1]

    if prob >= 0.5:
        st.success(f"Loan Approved (Probability: {prob:.2f})")
    else:
        st.error(f"Loan Rejected (Probability: {prob:.2f})")

st.divider()

st.subheader("Download Project Report")

with open(PDF_PATH, "rb") as f:
    st.download_button(
        label="Download PDF Report",
        data=f,
        file_name="Loan_Eligibility_Report.pdf",
        mime="application/pdf"
    )

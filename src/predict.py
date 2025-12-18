import joblib
import pandas as pd
import numpy as np

MODEL_PATH = "models/xgb.joblib"

def load_model(path=MODEL_PATH):
    return joblib.load(path)

def predict_single(input_dict, threshold=0.5):
    model = load_model()
    df = pd.DataFrame([input_dict])
    prob = model.predict_proba(df)[0, 1]
    prediction = 1 if prob >= threshold else 0
    decision = "Approved" if prediction == 1 else "Rejected"
    return {
        "probability": float(prob),
        "prediction": int(prediction),
        "decision": decision
    }

if __name__ == "__main__":
    sample_input = {
        "Gender": "Male",
        "Married": "Yes",
        "Education": "Graduate",
        "Employment Type": "Salaried",
        "Property Area": "Urban",
        "Dependents": 1,
        "Applicant Income": 50000,
        "Co-applicant Income": 10000,
        "Loan Amount": 200000,
        "Loan Amount Term": 360,
        "Credit History": 1,
        "total_income": 60000,
        "loan_amount_num": 200000,
        "loan_term": 360,
        "loan_to_income": 3.33,
        "income_per_dependent": 60000,
        "loan_per_term": 555.55,
        "log_total_income": np.log1p(60000),
        "log_loan_amount": np.log1p(200000)
    }

    result = predict_single(sample_input)
    print(result)

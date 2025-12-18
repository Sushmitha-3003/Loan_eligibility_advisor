# src/preprocess.py

import os
import pandas as pd
import numpy as np

INPUT_PATH = "data/Loan_Eligibility_Data_4000_Dependents_0_2.csv"
OUTPUT_PATH = "data/processed/loan_processed.csv"
RANDOM_STATE = 42

def load_raw(path=INPUT_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw CSV not found at {path}")
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df

def find_and_rename_target(df):
    candidates = [c for c in df.columns if ('loan' in c.lower() and 'status' in c.lower()) or 'target' in c.lower()]
    if candidates:
        df = df.rename(columns={candidates[0]: "loan_status"})
    else:
        if "Loan Status (Target)" in df.columns:
            df = df.rename(columns={"Loan Status (Target)": "loan_status"})
    if "loan_status" not in df.columns:
        raise ValueError("Unable to find target column. Check CSV column names.")
    return df

def map_target_to_numeric(df):
    vals = df["loan_status"].dropna().unique().tolist()
    mapping = {}
    for v in vals:
        s = str(v).strip().lower()
        if s in ("y","yes","approved","a","1","true","approve"):
            mapping[v] = 1
        elif s in ("n","no","rejected","r","0","false","reject"):
            mapping[v] = 0
        else:
            mapping[v] = v
    df["loan_status"] = df["loan_status"].map(mapping)
   
    df["loan_status"] = pd.to_numeric(df["loan_status"], errors="coerce").fillna(0).astype(int)
    return df

def clean_and_normalize_strings(df):
    
    if "Applicant ID" in df.columns:
        df = df.drop(columns=["Applicant ID"])
    
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
        if c.lower() == "gender":
            df[c] = df[c].replace({"M":"Male","F":"Female","male":"Male","female":"Female"})
        if c.lower() == "married":
            df[c] = df[c].replace({"Y":"Yes","N":"No","y":"Yes","n":"No"})
       
    return df

def numericize_and_engineer(df):
    # Numeric conversions
    df["Applicant Income"] = pd.to_numeric(df.get("Applicant Income", 0), errors="coerce").fillna(0)
    df["Co-applicant Income"] = pd.to_numeric(df.get("Co-applicant Income", 0), errors="coerce").fillna(0)
    df["Loan Amount"] = pd.to_numeric(df.get("Loan Amount", 0), errors="coerce").fillna(0)
    df["Loan Amount Term"] = pd.to_numeric(df.get("Loan Amount Term", 360), errors="coerce").fillna(360)
    
    if "Dependents" in df.columns:
        df["Dependents"] = df["Dependents"].astype(str).str.replace("+","", regex=False)
        df["Dependents"] = pd.to_numeric(df["Dependents"], errors="coerce").fillna(0).astype(int)
    else:
        df["Dependents"] = 0

    # Engineered features
    df["total_income"] = df["Applicant Income"] + df["Co-applicant Income"]
    df["loan_amount_num"] = df["Loan Amount"]  
    df["loan_term"] = df["Loan Amount Term"].fillna(360)
    df["loan_to_income"] = df["loan_amount_num"] / (df["total_income"] + 1e-6)
    
    df["income_per_dependent"] = df["total_income"] / (df["Dependents"].replace(0,1))
    df["loan_per_term"] = df["loan_amount_num"] / (df["loan_term"] + 1e-6)
    df["log_total_income"] = np.log1p(df["total_income"])
    df["log_loan_amount"] = np.log1p(df["loan_amount_num"])
    return df

def impute_missing(df):
    
    for c in df.select_dtypes(include=[np.number]).columns:
        df[c] = df[c].fillna(df[c].median())
    for c in df.select_dtypes(include=["object"]).columns:
        mode = df[c].mode(dropna=True)
        df[c] = df[c].fillna(mode[0] if not mode.empty else "Unknown")
    return df

def select_columns_and_save(df, out_path=OUTPUT_PATH):
    categorical_keep = [c for c in ["Gender","Married","Education","Employment Type","Property Area"] if c in df.columns]
    numeric_keep = [c for c in ["Dependents","Applicant Income","Co-applicant Income","Loan Amount","Loan Amount Term","Credit History"] if c in df.columns]
    engineered = [c for c in ["total_income","loan_amount_num","loan_term","loan_to_income","income_per_dependent","loan_per_term","log_total_income","log_loan_amount"] if c in df.columns]
    cols = categorical_keep + numeric_keep + engineered + ["loan_status"]
    if not set(cols).issubset(set(df.columns)):
        final_df = df.copy()
    else:
        final_df = df[cols].copy()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    final_df.to_csv(out_path, index=False)
    print(f"Saved processed CSV -> {out_path} (shape {final_df.shape})")
    return final_df

def main():
    print("Loading raw data...")
    df = load_raw()
    print("Finding and renaming target...")
    df = find_and_rename_target(df)
    print("Mapping target to numeric...")
    df = map_target_to_numeric(df)
    print("Cleaning string columns...")
    df = clean_and_normalize_strings(df)
    print("Numeric conversions and engineering features...")
    df = numericize_and_engineer(df)
    print("Imputing missing values...")
    df = impute_missing(df)
    print("Selecting columns and saving processed CSV...")
    processed = select_columns_and_save(df)
    print("Done.")

if __name__ == "__main__":
    main()

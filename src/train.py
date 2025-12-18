# src/train.py
"""
Training script .

Saves:
- models/best_model.joblib
- results/metrics.json
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report
from sklearn.utils import check_random_state


try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

DATA_PATH = "data/processed/loan_processed.csv"
MODEL_OUT = "models/best_model.joblib"
METRICS_OUT = "results/metrics.json"
RANDOM_STATE = 42

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed CSV not found at {path}. Run src/preprocess.py first.")
    df = pd.read_csv(path)
    if "loan_status" not in df.columns:
        raise ValueError("Target 'loan_status' not found in processed CSV.")
    return df

def build_preprocessor(X: pd.DataFrame):
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    
    numeric_cols = [c for c in numeric_cols if c != "loan_status"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preproc = ColumnTransformer(transformers=[
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols)
    ], remainder="drop")

    return preproc, numeric_cols, categorical_cols

def evaluate_model(model, X_test, y_test):
    probs = model.predict_proba(X_test)[:,1]
    preds = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "f1": float(f1_score(y_test, preds)),
        "classification_report": classification_report(y_test, preds, output_dict=True)
    }

def train_all():
    print("Loading data...")
    df = load_data()
    X = df.drop(columns=["loan_status"])
    y = df["loan_status"].astype(int)

    print("Building preprocessor...")
    preproc, numeric_cols, categorical_cols = build_preprocessor(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    models_to_try = {}

    models_to_try["logistic"] = {
        "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "param_grid": {"clf__C": [0.01, 0.1, 1.0]}
    }
    models_to_try["rf"] = {
        "estimator": RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        "param_grid": {"clf__n_estimators": [100,200], "clf__max_depth": [6,12,None]}
    }
    if HAS_XGB:
        models_to_try["xgb"] = {
            "estimator": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE),
            
            "param_dist": {
                "clf__n_estimators": [100,200,400],
                "clf__max_depth": [3,4,6],
                "clf__learning_rate": [0.01,0.03,0.05,0.1],
                "clf__subsample": [0.6,0.8,1.0],
                "clf__colsample_bytree": [0.6,0.8,1.0]
            }
        }
    else:
        print("XGBoost not available — skipping XGBoost training. Install xgboost to enable it.")

    results = {}
    best_model = None
    best_score = -np.inf
    best_name = None

    for name, cfg in models_to_try.items():
        print(f"\n--- Training {name} ---")
        estimator = cfg["estimator"]

        
        if HAS_SMOTE:
            
            smote = SMOTE(random_state=RANDOM_STATE)
            pipe = ImbPipeline(steps=[("preproc", preproc), ("smote", smote), ("clf", estimator)])
        else:
            pipe = Pipeline(steps=[("preproc", preproc), ("clf", estimator)])

        if name == "xgb" and HAS_XGB:
            
            param_dist = cfg.get("param_dist", None)
            if param_dist:
                n_iter = min(30, sum(len(v) for v in param_dist.values()))  # heuristic
                rs = RandomizedSearchCV(pipe, param_distributions=param_dist, n_iter=25,
                                        scoring="roc_auc", cv=3, n_jobs=-1, random_state=RANDOM_STATE, verbose=1)
                rs.fit(X_train, y_train)
                trained = rs.best_estimator_
                print(f"{name} best params: {rs.best_params_}")
            else:
                trained = pipe.fit(X_train, y_train)
        else:
            # Grid search for logistic & rf
            param_grid = cfg.get("param_grid", None)
            if param_grid:
                gs = GridSearchCV(pipe, param_grid=param_grid, scoring="roc_auc", cv=3, n_jobs=-1, verbose=1)
                gs.fit(X_train, y_train)
                trained = gs.best_estimator_
                print(f"{name} best params: {gs.best_params_}")
            else:
                trained = pipe.fit(X_train, y_train)

        metrics = evaluate_model(trained, X_test, y_test)
        results[name] = metrics
        print(f"{name} -> ROC AUC: {metrics['roc_auc']:.4f}, Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")

        if metrics["roc_auc"] > best_score:
            best_score = metrics["roc_auc"]
            best_model = trained
            best_name = name

    # Save 
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(best_model, MODEL_OUT)
    print(f"\nSaved best model ({best_name}) to {MODEL_OUT} with ROC AUC = {best_score:.4f}")

    # Save metrics
    os.makedirs(os.path.dirname(METRICS_OUT), exist_ok=True)
    summary = {"best_model": best_name, "best_roc_auc": best_score, "results": results}
    with open(METRICS_OUT, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics to {METRICS_OUT}")

if __name__ == "__main__":
    train_all()

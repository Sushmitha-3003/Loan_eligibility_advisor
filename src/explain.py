import joblib
import pandas as pd
import shap
import numpy as np

MODEL_PATH = "models/xgb.joblib"
DATA_PATH = "data/processed/loan_processed.csv"

model = joblib.load(MODEL_PATH)
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["loan_status"])

preprocessor = model.named_steps["preproc"]
classifier = model.named_steps["clf"]

X_transformed = preprocessor.transform(X)

explainer = shap.TreeExplainer(classifier)
shap_values = explainer.shap_values(X_transformed)

feature_names_num = preprocessor.transformers_[0][2]
ohe = preprocessor.transformers_[1][1].named_steps["ohe"]
cat_cols = preprocessor.transformers_[1][2]
feature_names_cat = ohe.get_feature_names_out(cat_cols)

feature_names = list(feature_names_num) + list(feature_names_cat)

shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    plot_type="bar"
)

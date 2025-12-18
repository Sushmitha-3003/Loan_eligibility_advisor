from fpdf import FPDF
import json
import pandas as pd
import joblib
import os

METRICS_PATH = "results/metrics.json"
MODEL_PATH = "models/best_model.joblib"
DATA_PATH = "data/processed/loan_processed.csv"
OUTPUT_PATH = "results/Loan_Eligibility_Report.pdf"

metrics = json.load(open(METRICS_PATH))
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

pdf = FPDF()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)

pdf.set_font("Arial", "B", 16)
pdf.cell(0, 10, "AI Powered Loan Eligibility Advisor", ln=True)

pdf.ln(5)
pdf.set_font("Arial", "", 12)
pdf.multi_cell(0, 8, "This report summarizes the dataset, preprocessing, model training, evaluation results, and final conclusions of the Loan Eligibility Prediction project.")

pdf.ln(5)
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "Dataset Overview", ln=True)

pdf.set_font("Arial", "", 12)
pdf.multi_cell(0, 8, f"Total Records: {df.shape[0]}\nTotal Features: {df.shape[1]-1}\nTarget Variable: loan_status")

pdf.ln(5)
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "Model Performance Summary", ln=True)

for model_name, values in metrics["results"].items():
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, f"Model: {model_name}", ln=True)
    pdf.set_font("Arial", "", 12)
    pdf.multi_cell(
        0,
        8,
        f"Accuracy: {values['metrics']['accuracy']:.4f}\n"
        f"ROC AUC: {values['metrics']['roc_auc']:.4f}\n"
        f"F1 Score: {values['metrics']['f1']:.4f}"
    )
    pdf.ln(2)

pdf.ln(5)
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "Best Model Selected", ln=True)

pdf.set_font("Arial", "", 12)
pdf.multi_cell(
    0,
    8,
    f"The best performing model based on ROC AUC is: {metrics['best_model']}.\n"
    "This model was saved and used for prediction and deployment."
)

pdf.ln(5)
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "Conclusion", ln=True)

pdf.set_font("Arial", "", 12)
pdf.multi_cell(
    0,
    8,
    "The AI-powered system successfully predicts loan eligibility using machine learning. "
    "Feature engineering and model optimization significantly improved performance. "
    "This solution can assist financial institutions in faster and more reliable loan approval decisions."
)

os.makedirs("results", exist_ok=True)
pdf.output(OUTPUT_PATH)

print("PDF report generated at:", OUTPUT_PATH)

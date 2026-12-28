import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Create folders if they don't exist
os.makedirs("./test", exist_ok=True)
os.makedirs("./log", exist_ok=True)

# Load saved objects
model = joblib.load("./models/xgboot_stroke/stroke_model.pkl")
ct = joblib.load("./models/xgboot_stroke/column_transformer.pkl")
sc = joblib.load("./models/xgboot_stroke/scaler.pkl")

if os.path.exists("./models/xgboot_stroke/threshold.pkl"):
    saved_threshold = joblib.load("./models/xgboot_stroke/threshold.pkl")
else:
    saved_threshold = 0.05


def load_dataset(file_name):
    """Load .csv or .xlsx / .xls based on file extension"""
    ext = os.path.splitext(file_name)[1].lower()
    if ext == ".csv":
        return pd.read_csv(file_name)
    elif ext in [".xlsx", ".xls"]:
        return pd.read_excel(file_name)
    else:
        raise ValueError("File must be .csv, .xlsx, or .xls")


def predict_data(dataset, threshold=saved_threshold):
    df = dataset.copy()

    # Remove id / stroke if present
    df = df.drop(columns=["id"], errors="ignore")
    y_true = df["stroke"].values if "stroke" in df.columns else None
    df = df.drop(columns=["stroke"], errors="ignore")

    # Preprocessing (same as training)
    X = df.values
    X_1 = np.array(ct.transform(X))
    X_scaled = sc.transform(X_1)

    # Prediction using the chosen threshold
    proba = model.predict_proba(X_scaled)[:, 1]
    pred = (proba >= threshold).astype(int)

    df["stroke_probability"] = proba
    df["predicted_stroke"] = pred
    return df, y_true


# user input 
file_name = input("Enter dataset file name (.csv / .xlsx): ").strip()
threshold_use = 0.05   # change if needed

# 1. Load data
new_df = load_dataset(file_name)
result, y_true = predict_data(new_df, threshold=threshold_use)

print(result[["predicted_stroke", "stroke_probability"]].head())

# 2. Save result to ./test with <date>_<filename>
date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
base_name = os.path.splitext(os.path.basename(file_name))[0]
test_output_path = f"./test/{date_str}_{base_name}.csv"
result.to_csv(test_output_path, index=False)
print("Saved test result to:", test_output_path)

# 3. Save evaluation + drift log to ./log
# Evaluation needs true labels (stroke). If not present, metrics stay blank.
if y_true is not None:
    tn, fp, fn, tp = confusion_matrix(y_true, result["predicted_stroke"]).ravel()
    acc = accuracy_score(y_true, result["predicted_stroke"])
    prec = precision_score(y_true, result["predicted_stroke"], zero_division=0)
    rec = recall_score(y_true, result["predicted_stroke"], zero_division=0)
    f1 = f1_score(y_true, result["predicted_stroke"], zero_division=0)
else:
    tn = fp = fn = tp = acc = prec = rec = f1 = np.nan

# Simple data drift record: mean of stroke_probability in new data vs. log history
drift_mean_prob = result["stroke_probability"].mean()

log_row = {
    "file_name": f"{date_str}_{base_name}.csv",
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn,
    "accuracy": acc,
    "precision": prec,
    "recall": rec,
    "F1": f1,
    "date": date_str,
    "mean_stroke_prob": drift_mean_prob   # for data drift monitoring
}

log_path = "./log/evaluation_log.csv"
log_df = pd.DataFrame([log_row])

# Append to existing log if exists, else create new
if os.path.exists(log_path):
    old = pd.read_csv(log_path)
    pd.concat([old, log_df], ignore_index=True).to_csv(log_path, index=False)
else:
    log_df.to_csv(log_path, index=False)

print("Saved log to:", log_path)
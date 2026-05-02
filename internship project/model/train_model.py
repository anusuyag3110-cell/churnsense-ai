"""
=============================================================
  Customer Churn Prediction — Model Training Script
  Author: Data Science Project
  Description:
    - Loads Telco Customer Churn dataset
    - Performs EDA (visualizations)
    - Preprocesses data
    - Trains multiple ML models
    - Evaluates and saves best model
=============================================================
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 0. Setup output directories
# ─────────────────────────────────────────────
os.makedirs("plots", exist_ok=True)
print("=" * 60)
print("  Customer Churn Prediction — Model Training")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
print("\n[1/6] Loading dataset...")

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

try:
    df = pd.read_csv(DATASET_URL)
    print(f"  [OK] Dataset loaded from URL. Shape: {df.shape}")
except Exception:
    # Fallback: generate synthetic data if URL fails
    print("  [WARN] URL failed. Generating synthetic dataset...")
    np.random.seed(42)
    n = 2000
    contracts = np.random.choice(["Month-to-month", "One year", "Two year"],
                                  n, p=[0.55, 0.25, 0.20])
    internet = np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    payment = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.35, 0.20, 0.23, 0.22]
    )
    df = pd.DataFrame({
        "customerID": [f"CUST{i:04d}" for i in range(n)],
        "gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.randint(0, 2, n),
        "Partner": np.random.choice(["Yes", "No"], n),
        "Dependents": np.random.choice(["Yes", "No"], n),
        "tenure": np.random.randint(1, 73, n),
        "PhoneService": np.random.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService": internet,
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract": contracts,
        "PaperlessBilling": np.random.choice(["Yes", "No"], n, p=[0.6, 0.4]),
        "PaymentMethod": payment,
        "MonthlyCharges": np.round(np.random.uniform(18, 118, n), 2),
        "TotalCharges": np.round(np.random.uniform(18, 8000, n), 2).astype(str),
        "Churn": np.random.choice(["Yes", "No"], n, p=[0.265, 0.735]),
    })
    print(f"  [OK] Synthetic dataset created. Shape: {df.shape}")

# ─────────────────────────────────────────────
# 2. Data Cleaning & Preprocessing
# ─────────────────────────────────────────────
print("\n[2/6] Cleaning and preprocessing data...")

# Drop customerID (not a feature)
df.drop(columns=["customerID"], inplace=True)

# Fix TotalCharges: convert to numeric, fill blanks with median
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Drop any remaining rows with NaN
before = len(df)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"  [OK] Dropped {before - len(df)} rows with missing values. Remaining rows: {len(df)}")

# Encode target variable
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

print(f"  [OK] Missing values after cleaning: {df.isnull().sum().sum()}")
print(f"  [OK] Churn distribution:\n{df['Churn'].value_counts()}")

# Identify categorical columns (excluding target)
cat_cols = df.select_dtypes(include="object").columns.tolist()
num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Churn"]

print(f"  [OK] Categorical columns: {cat_cols}")
print(f"  [OK] Numerical columns: {num_cols}")

# Label encode categorical columns
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Split features and target
X = df.drop(columns=["Churn"])
y = df["Churn"]

# Scale numerical features
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  [OK] Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────
print("\n[3/6] Generating EDA plots...")

# Use a clean style
sns.set_theme(style="darkgrid", palette="muted")
COLORS = ["#7C3AED", "#06B6D4"]

# --- Plot 1: Churn Count ---
fig, ax = plt.subplots(figsize=(7, 5))
churn_counts = df["Churn"].value_counts()
bars = ax.bar(["Not Churn", "Churn"], churn_counts.values, color=COLORS, width=0.5, edgecolor="white")
for bar, val in zip(bars, churn_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
            str(val), ha="center", va="bottom", fontsize=13, fontweight="bold")
ax.set_title("Churn Distribution", fontsize=16, fontweight="bold", pad=15)
ax.set_ylabel("Count", fontsize=12)
ax.set_xlabel("Churn Status", fontsize=12)
plt.tight_layout()
plt.savefig("plots/churn_distribution.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/churn_distribution.png")

# --- Plot 2: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(14, 10))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/correlation_heatmap.png")

# --- Plot 3: Tenure Distribution by Churn ---
fig, ax = plt.subplots(figsize=(9, 5))
for label, color in zip([0, 1], COLORS):
    subset = df[df["Churn"] == label]["tenure"]
    ax.hist(subset, bins=30, alpha=0.7, color=color, label=("Not Churn" if label == 0 else "Churn"))
ax.set_title("Tenure Distribution by Churn", fontsize=15, fontweight="bold")
ax.set_xlabel("Tenure (scaled)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("plots/tenure_distribution.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/tenure_distribution.png")

# --- Plot 4: Monthly Charges Distribution by Churn ---
fig, ax = plt.subplots(figsize=(9, 5))
for label, color in zip([0, 1], COLORS):
    subset = df[df["Churn"] == label]["MonthlyCharges"]
    ax.hist(subset, bins=30, alpha=0.7, color=color, label=("Not Churn" if label == 0 else "Churn"))
ax.set_title("Monthly Charges Distribution by Churn", fontsize=15, fontweight="bold")
ax.set_xlabel("Monthly Charges (scaled)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("plots/monthly_charges_distribution.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/monthly_charges_distribution.png")

# --- Plot 5: Churn by Contract Type ---
orig_contract_col = label_encoders["Contract"].inverse_transform(df["Contract"])
fig, ax = plt.subplots(figsize=(8, 5))
contract_churn = pd.DataFrame({"Contract": orig_contract_col, "Churn": df["Churn"]})
contract_churn_pct = (
    contract_churn.groupby("Contract")["Churn"]
    .mean()
    .sort_values(ascending=False) * 100
)
bars = ax.bar(contract_churn_pct.index, contract_churn_pct.values,
              color=COLORS[0], edgecolor="white", width=0.5)
for bar, val in zip(bars, contract_churn_pct.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Churn Rate by Contract Type", fontsize=15, fontweight="bold")
ax.set_xlabel("Contract Type", fontsize=12)
ax.set_ylabel("Churn Rate (%)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/churn_by_contract.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/churn_by_contract.png")

# ─────────────────────────────────────────────
# 4. Model Training
# ─────────────────────────────────────────────
print("\n[4/6] Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   random_state=42, n_jobs=-1),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "model":     model,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "cm":        confusion_matrix(y_test, y_pred),
    }
    print(f"  [OK] Trained: {name}")

# ─────────────────────────────────────────────
# 5. Evaluation & Best Model Selection
# ─────────────────────────────────────────────
print("\n[5/6] Evaluating models...")

print("\n" + "─" * 70)
print(f"  {'Model':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8}")
print("─" * 70)
best_f1, best_name = 0, ""
for name, r in results.items():
    print(f"  {name:<25} {r['accuracy']:>9.4f} {r['precision']:>10.4f} "
          f"{r['recall']:>8.4f} {r['f1']:>8.4f}")
    if r["f1"] > best_f1:
        best_f1, best_name = r["f1"], name
print("─" * 70)
print(f"\n  [BEST] Best Model: {best_name}  (F1 = {best_f1:.4f})\n")

best_model = results[best_name]["model"]

# Detailed report for best model
y_pred_best = best_model.predict(X_test)
print("  Classification Report —", best_name)
print(classification_report(y_test, y_pred_best, target_names=["Not Churn", "Churn"]))

# --- Confusion Matrix Plot ---
fig, ax = plt.subplots(figsize=(6, 5))
cm = results[best_name]["cm"]
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax,
            xticklabels=["Not Churn", "Churn"],
            yticklabels=["Not Churn", "Churn"],
            linewidths=1, linecolor="white")
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("Actual", fontsize=12)
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()
print("  [OK] Saved: plots/confusion_matrix.png")

# --- Feature Importance (only for tree-based models) ---
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
    feat_df = feat_df.sort_values("Importance", ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_df)))
    ax.barh(feat_df["Feature"], feat_df["Importance"], color=colors, edgecolor="white")
    ax.set_title(f"Feature Importance — {best_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance Score", fontsize=12)
    plt.tight_layout()
    plt.savefig("plots/feature_importance.png", dpi=150)
    plt.close()
    print("  [OK] Saved: plots/feature_importance.png")

# ─────────────────────────────────────────────
# 6. Save Model Artifacts
# ─────────────────────────────────────────────
print("\n[6/6] Saving model artifacts...")

with open("churn_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
print("  [OK] Saved: churn_model.pkl")

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("  [OK] Saved: scaler.pkl")

with open("label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)
print("  [OK] Saved: label_encoders.pkl")

# Save feature column order (critical for correct prediction)
with open("feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)
print("  [OK] Saved: feature_columns.pkl")

# Save numerical column names for scaler
with open("num_cols.pkl", "wb") as f:
    pickle.dump(num_cols, f)
print("  [OK] Saved: num_cols.pkl")

print("\n" + "=" * 60)
print("  [DONE] Training complete! All artifacts saved.")
print("  -> Run the Flask backend next: cd ../backend && python app.py")
print("=" * 60 + "\n")

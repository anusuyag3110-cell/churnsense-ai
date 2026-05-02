"""
=============================================================
  Customer Churn Prediction — Flask Backend API
  Endpoint: POST /predict
  Input:  JSON with customer features
  Output: prediction, probability, risk level, churn reasons
=============================================================
"""

import os
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS

# ─────────────────────────────────────────────
# Initialize Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow cross-origin requests from frontend

# ─────────────────────────────────────────────
# Load model artifacts (trained in model/train_model.py)
# ─────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "model")

def load_artifact(filename):
    """Load a pickle file from the model directory."""
    path = os.path.join(MODEL_DIR, filename)
    with open(path, "rb") as f:
        return pickle.load(f)

try:
    model          = load_artifact("churn_model.pkl")
    scaler         = load_artifact("scaler.pkl")
    label_encoders = load_artifact("label_encoders.pkl")
    feature_cols   = load_artifact("feature_columns.pkl")
    num_cols       = load_artifact("num_cols.pkl")
    print("✅ All model artifacts loaded successfully.")
except FileNotFoundError as e:
    print(f"❌ Error loading model artifacts: {e}")
    print("   Run: cd model && python train_model.py")
    model = None

# ─────────────────────────────────────────────
# Feature list accepted by the API
# ─────────────────────────────────────────────
EXPECTED_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges"
]

# Categorical fields and their valid values
CAT_FIELDS = {
    "gender":            ["Female", "Male"],
    "Partner":           ["No", "Yes"],
    "Dependents":        ["No", "Yes"],
    "PhoneService":      ["No", "Yes"],
    "MultipleLines":     ["No", "No phone service", "Yes"],
    "InternetService":   ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":    ["No", "No internet service", "Yes"],
    "OnlineBackup":      ["No", "No internet service", "Yes"],
    "DeviceProtection":  ["No", "No internet service", "Yes"],
    "TechSupport":       ["No", "No internet service", "Yes"],
    "StreamingTV":       ["No", "No internet service", "Yes"],
    "StreamingMovies":   ["No", "No internet service", "Yes"],
    "Contract":          ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling":  ["No", "Yes"],
    "PaymentMethod":     [
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check"
    ],
}

# ─────────────────────────────────────────────
# Helper: Generate churn reasons
# ─────────────────────────────────────────────
def get_churn_reasons(data: dict, probability: float) -> list:
    """
    Return a human-readable list of risk factors based on customer data.
    These rules are derived from domain knowledge + feature importance.
    """
    reasons = []

    if data.get("Contract") == "Month-to-month":
        reasons.append("📋 Month-to-month contract — easiest to cancel")

    monthly = float(data.get("MonthlyCharges", 0))
    if monthly > 70:
        reasons.append(f"💰 High monthly charges (${monthly:.0f}) — billing pressure")

    tenure = int(data.get("tenure", 0))
    if tenure < 12:
        reasons.append(f"⏱ Very new customer (tenure: {tenure} months) — low loyalty")

    if data.get("InternetService") == "Fiber optic":
        reasons.append("🌐 Fiber optic service — often associated with higher churn")

    if data.get("TechSupport") in ["No", "No internet service"]:
        reasons.append("🔧 No tech support — unresolved issues increase churn risk")

    if data.get("OnlineSecurity") in ["No", "No internet service"]:
        reasons.append("🔒 No online security — lower perceived value")

    if data.get("PaymentMethod") == "Electronic check":
        reasons.append("💳 Electronic check payment — common among churned customers")

    if data.get("SeniorCitizen") in [1, "1", True, "Yes"]:
        reasons.append("👴 Senior citizen — price sensitivity is higher")

    if not reasons:
        reasons.append("✅ Customer profile looks stable — low churn indicators")

    return reasons[:4]  # return top 4 reasons

# ─────────────────────────────────────────────
# Route: Health Check
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({
        "status": "running",
        "message": "Customer Churn Prediction API is live 🚀",
        "endpoint": "POST /predict"
    })

# ─────────────────────────────────────────────
# Route: Predict Churn
# ─────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts JSON with customer details.
    Returns churn prediction, probability, risk level, and reasons.
    """
    # Check model is loaded
    if model is None:
        return jsonify({"error": "Model not loaded. Run train_model.py first."}), 500

    # Parse request JSON
    data = request.get_json(force=True, silent=True)
    if data is None:
        return jsonify({"error": "Invalid JSON payload."}), 400

    # Validate required fields
    missing = [f for f in EXPECTED_FIELDS if f not in data]
    if missing:
        return jsonify({
            "error": f"Missing fields: {missing}",
            "required_fields": EXPECTED_FIELDS
        }), 400

    try:
        # ── Build a single-row DataFrame matching training schema ──
        import pandas as pd
        row = {}

        for field in EXPECTED_FIELDS:
            val = data[field]

            # Encode categorical columns
            if field in CAT_FIELDS:
                le = label_encoders.get(field)
                if le is None:
                    return jsonify({"error": f"No encoder found for field: {field}"}), 500
                if val not in CAT_FIELDS[field]:
                    return jsonify({
                        "error": f"Invalid value '{val}' for field '{field}'.",
                        "valid_values": CAT_FIELDS[field]
                    }), 400
                row[field] = int(le.transform([val])[0])
            else:
                row[field] = float(val)  # numeric field

        # Convert to DataFrame in correct column order
        input_df = pd.DataFrame([row])[feature_cols]

        # Scale numerical columns
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        # Predict
        prediction    = int(model.predict(input_df)[0])
        proba         = model.predict_proba(input_df)[0]
        churn_prob    = float(proba[1])  # probability of Churn class

        # Risk level
        if churn_prob >= 0.70:
            risk = "High"
        elif churn_prob >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        # Churn reasons
        reasons = get_churn_reasons(data, churn_prob)

        return jsonify({
            "prediction":   "Churn" if prediction == 1 else "Not Churn",
            "churn":        bool(prediction),
            "probability":  round(churn_prob * 100, 2),   # as percentage
            "risk_level":   risk,
            "churn_reasons": reasons
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ─────────────────────────────────────────────
# Run server
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🚀 Customer Churn Prediction API")
    print("  → http://127.0.0.1:5000/predict  (POST)")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)

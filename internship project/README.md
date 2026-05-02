# 📡 ChurnSense AI — Customer Churn Prediction Project

> **Final Year Data Science Project** | ML + Flask API + Premium Frontend UI

---

## 📁 Project Structure

```
internship project/
├── model/
│   ├── train_model.py          ← ML training script (EDA + models)
│   ├── churn_model.pkl         ← Saved Random Forest model
│   ├── scaler.pkl              ← Feature scaler
│   ├── label_encoders.pkl      ← Categorical encoders
│   ├── feature_columns.pkl     ← Column order for prediction
│   ├── num_cols.pkl            ← Numerical column names
│   ├── plots/                  ← EDA charts (PNG)
│   └── requirements_model.txt  ← Training dependencies
│
├── backend/
│   ├── app.py                  ← Flask REST API
│   └── requirements.txt        ← Backend dependencies
│
└── frontend/
    ├── index.html              ← Main UI
    ├── style.css               ← Premium dark-mode styling
    └── script.js               ← API integration + animations
```

---

## ⚙️ Step-by-Step Setup & Run Instructions

### Prerequisites
- Python 3.8 or higher installed
- `pip` package manager
- A modern web browser (Chrome, Edge, Firefox)

---

### Step 1 — Train the Machine Learning Model

```bash
# Navigate to the model folder
cd "internship project/model"

# Install Python dependencies
pip install -r requirements_model.txt

# Run the training script
python train_model.py
```

**What this does:**
- Downloads the IBM Telco Customer Churn dataset automatically
- Cleans and preprocesses the data
- Generates 6 EDA plots saved in the `plots/` folder
- Trains Logistic Regression, Decision Tree, and Random Forest
- Prints a comparison table with Accuracy, Precision, Recall, F1
- Selects the best model (usually Random Forest)
- Saves `churn_model.pkl`, `scaler.pkl`, `label_encoders.pkl`, etc.

**Expected output:**
```
✅ Best Model: Random Forest  (F1 = 0.6xxx)
✅ Training complete! All artifacts saved.
```

---

### Step 2 — Start the Flask Backend API

```bash
# Navigate to the backend folder
cd "internship project/backend"

# Install backend dependencies
pip install -r requirements.txt

# Run the Flask server
python app.py
```

**Expected output:**
```
✅ All model artifacts loaded successfully.
🚀 Customer Churn Prediction API
→ http://127.0.0.1:5000/predict  (POST)
```

> ⚠️ Keep this terminal window open while using the frontend.

---

### Step 3 — Open the Frontend UI

```bash
# Open the HTML file directly in your browser
# Method 1: Double-click frontend/index.html
# Method 2: In your terminal:
start "internship project/frontend/index.html"
```

You will see the **ChurnSense AI** dashboard. Fill in the form and click **Predict Churn**.

---

## 🧪 Testing the API with curl

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 427.5
  }'
```

**Expected response:**
```json
{
  "prediction": "Churn",
  "churn": true,
  "probability": 82.4,
  "risk_level": "High",
  "churn_reasons": [
    "📋 Month-to-month contract — easiest to cancel",
    "💰 High monthly charges ($86) — billing pressure",
    "⏱ Very new customer (tenure: 5 months) — low loyalty",
    "🌐 Fiber optic service — often associated with higher churn"
  ]
}
```

---

## 📊 EDA Plots Generated

| Plot File | Description |
|---|---|
| `churn_distribution.png` | Bar chart of Churn vs Not Churn counts |
| `correlation_heatmap.png` | Heatmap of feature correlations |
| `tenure_distribution.png` | Histogram — tenure by churn status |
| `monthly_charges_distribution.png` | Histogram — monthly charges by churn |
| `churn_by_contract.png` | Churn rate per contract type |
| `confusion_matrix.png` | Confusion matrix for best model |
| `feature_importance.png` | Top 15 important features (Random Forest) |

---

## 🤖 Models Compared

| Model | Description |
|---|---|
| Logistic Regression | Simple linear classifier, good baseline |
| Decision Tree | Tree-based model, easy to interpret |
| **Random Forest ✓** | Ensemble of 200 trees — best performer |

**Evaluation Metrics Used:**
- **Accuracy** — Overall correct predictions
- **Precision** — Of predicted churns, how many really churned
- **Recall** — Of real churns, how many did we catch
- **F1-Score** — Balance of Precision and Recall (primary metric)
- **Confusion Matrix** — True/False Positives and Negatives

---

## 🔌 API Reference

### `GET /`
Health check.

**Response:**
```json
{ "status": "running", "message": "Customer Churn Prediction API is live 🚀" }
```

### `POST /predict`
Predict customer churn.

**Input JSON Fields:**

| Field | Type | Example |
|---|---|---|
| gender | string | `"Male"` / `"Female"` |
| SeniorCitizen | int | `0` or `1` |
| Partner | string | `"Yes"` / `"No"` |
| Dependents | string | `"Yes"` / `"No"` |
| tenure | int | `24` |
| PhoneService | string | `"Yes"` / `"No"` |
| MultipleLines | string | `"Yes"` / `"No"` / `"No phone service"` |
| InternetService | string | `"DSL"` / `"Fiber optic"` / `"No"` |
| OnlineSecurity | string | `"Yes"` / `"No"` / `"No internet service"` |
| OnlineBackup | string | `"Yes"` / `"No"` / `"No internet service"` |
| DeviceProtection | string | `"Yes"` / `"No"` / `"No internet service"` |
| TechSupport | string | `"Yes"` / `"No"` / `"No internet service"` |
| StreamingTV | string | `"Yes"` / `"No"` / `"No internet service"` |
| StreamingMovies | string | `"Yes"` / `"No"` / `"No internet service"` |
| Contract | string | `"Month-to-month"` / `"One year"` / `"Two year"` |
| PaperlessBilling | string | `"Yes"` / `"No"` |
| PaymentMethod | string | `"Electronic check"` etc. |
| MonthlyCharges | float | `65.50` |
| TotalCharges | float | `1575.20` |

---

## ❓ Troubleshooting

| Problem | Solution |
|---|---|
| `FileNotFoundError: churn_model.pkl` | Run `python train_model.py` first |
| `Cannot reach Flask server` | Make sure `python app.py` is running |
| `CORS error` in browser | Flask-CORS is installed — check `requirements.txt` |
| Dataset download fails | Script falls back to a synthetic dataset automatically |
| Port 5000 already in use | Change `port=5000` to `port=5001` in `app.py` and update `API_URL` in `script.js` |

---

## 🧠 Key Insights from EDA

1. **Month-to-month customers** churn at ~43% — far higher than yearly contracts
2. **Fiber optic** internet users churn more than DSL users
3. **High monthly charges** (>$70) correlate strongly with churn
4. **Low tenure** (< 12 months) customers are the highest risk group
5. **Electronic check** payment method is more common among churned customers

---

*Built for educational purposes — Final Year Data Science Project*

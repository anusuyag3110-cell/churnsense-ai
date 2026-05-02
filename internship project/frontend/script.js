/**
 * ChurnSense AI — Frontend Script
 * ─────────────────────────────────────────────────────────
 * Connects the HTML form to the Flask /predict API.
 * Handles loading states, animated results, probability ring,
 * risk badges, and churn reason cards.
 * ─────────────────────────────────────────────────────────
 */

// ── API Endpoint (change port if needed) ──
const API_URL = "http://127.0.0.1:5000/predict";

// ── DOM References ──
const form          = document.getElementById("churnForm");
const predictBtn    = document.getElementById("predictBtn");
const resetBtn      = document.getElementById("resetBtn");
const retryBtn      = document.getElementById("retryBtn");

const resultIdle    = document.getElementById("resultIdle");
const resultLoading = document.getElementById("resultLoading");
const resultOutput  = document.getElementById("resultOutput");
const resultError   = document.getElementById("resultError");
const errorMessage  = document.getElementById("errorMessage");

const verdictCard   = document.getElementById("verdictCard");
const verdictIcon   = document.getElementById("verdictIcon");
const verdictLabel  = document.getElementById("verdictLabel");
const riskBadge     = document.getElementById("riskBadge");
const ringFill      = document.getElementById("ringFill");
const probValue     = document.getElementById("probValue");
const probBarFill   = document.getElementById("probBarFill");
const reasonsList   = document.getElementById("reasonsList");
const actionCard    = document.getElementById("actionCard");

// ── Ring math (circumference for r=50) ──
const RING_CIRCUMFERENCE = 2 * Math.PI * 50; // ≈ 314.16

/**
 * showPanel — hide all result states then show only the target
 * @param {"idle"|"loading"|"output"|"error"} which
 */
function showPanel(which) {
  resultIdle.hidden    = (which !== "idle");
  resultLoading.hidden = (which !== "loading");
  resultOutput.hidden  = (which !== "output");
  resultError.hidden   = (which !== "error");
}

/**
 * Animate the SVG probability ring from 0 → target %
 * @param {number} pct  0–100
 */
function animateRing(pct) {
  const offset = RING_CIRCUMFERENCE * (1 - pct / 100);
  // Small delay so the CSS transition fires after element is visible
  setTimeout(() => {
    ringFill.style.strokeDashoffset = offset;
    probValue.textContent = pct.toFixed(1) + "%";
    probBarFill.style.width = pct + "%";
  }, 80);
}

/**
 * Reset ring to zero (called before each new prediction)
 */
function resetRing() {
  ringFill.style.strokeDashoffset = RING_CIRCUMFERENCE;
  probValue.textContent = "0%";
  probBarFill.style.width = "0%";
}

/**
 * Render the prediction result into the UI
 * @param {Object} data  — response from Flask API
 */
function renderResult(data) {
  const isChurn  = data.churn;
  const prob     = data.probability;      // 0–100
  const risk     = data.risk_level;       // "High" | "Medium" | "Low"
  const reasons  = data.churn_reasons;   // string[]

  // ── Verdict Card class ──
  verdictCard.className = "verdict-card glass-card " +
    (isChurn ? "verdict-churn" : "verdict-nochurn");

  // ── Icon & Label ──
  verdictIcon.textContent  = isChurn ? "🚨" : "✅";
  verdictLabel.textContent = isChurn ? "Will Churn" : "Not Churning";

  // ── Risk Badge ──
  riskBadge.textContent  = risk + " Risk";
  riskBadge.className    = "risk-badge risk-" + risk.toLowerCase();

  // ── Probability Ring ──
  resetRing();
  animateRing(prob);

  // ── Churn Reasons ──
  reasonsList.innerHTML = "";
  reasons.forEach(reason => {
    const li = document.createElement("li");
    li.textContent = reason;
    reasonsList.appendChild(li);
  });

  // ── Action Recommendation ──
  let actionHTML = "";
  if (isChurn) {
    actionHTML = `
      <div class="action-title">💡 Retention Recommendation</div>
      <p>This customer shows <strong style="color:#f87171">${risk.toLowerCase()} churn risk</strong> (${prob.toFixed(1)}%).
         Consider offering:</p>
      <ul style="margin-top:0.6rem; padding-left:1.2rem; color:#9b9bb8; font-size:0.82rem; line-height:1.8">
        <li>📦 Discounted contract upgrade (Month → Year)</li>
        <li>🎁 Loyalty reward or bill credit</li>
        <li>📞 Proactive customer success outreach</li>
        <li>🔒 Free security/tech-support bundle for 3 months</li>
      </ul>`;
  } else {
    actionHTML = `
      <div class="action-title">🎉 Customer is Stable</div>
      <p>This customer has <strong style="color:#4ade80">low churn risk</strong> (${prob.toFixed(1)}%).
         Keep them engaged with:</p>
      <ul style="margin-top:0.6rem; padding-left:1.2rem; color:#9b9bb8; font-size:0.82rem; line-height:1.8">
        <li>⭐ Loyalty points or referral programmes</li>
        <li>📈 Upsell premium services (Streaming, Backup)</li>
        <li>🤝 Annual review call to build long-term trust</li>
      </ul>`;
  }
  actionCard.innerHTML = actionHTML;
}

/**
 * Collect all form values into a plain JS object
 * matching the fields expected by the Flask API.
 */
function collectFormData() {
  const fd = new FormData(form);
  const data = {};

  // String / select fields
  const stringFields = [
    "gender", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
  ];
  stringFields.forEach(f => { data[f] = fd.get(f); });

  // Numeric / integer fields
  data["SeniorCitizen"]   = parseInt(fd.get("SeniorCitizen"), 10);
  data["tenure"]          = parseInt(fd.get("tenure"), 10);
  data["MonthlyCharges"]  = parseFloat(fd.get("MonthlyCharges"));
  data["TotalCharges"]    = parseFloat(fd.get("TotalCharges"));

  return data;
}

/**
 * Validate the form before submission.
 * Returns an error string or null if valid.
 * @param {Object} data
 */
function validateData(data) {
  for (const [key, val] of Object.entries(data)) {
    if (val === "" || val === null || val === undefined || Number.isNaN(val)) {
      return `Please fill in the field: "${key}"`;
    }
  }
  if (data.MonthlyCharges <= 0) return "Monthly Charges must be greater than 0.";
  if (data.TotalCharges   <= 0) return "Total Charges must be greater than 0.";
  return null;
}

// ── Form Submit Handler ──
form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const data = collectFormData();
  const validationError = validateData(data);

  if (validationError) {
    alert("⚠ " + validationError);
    return;
  }

  // Show loading
  predictBtn.disabled = true;
  showPanel("loading");

  try {
    const response = await fetch(API_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(data),
    });

    const result = await response.json();

    if (!response.ok) {
      // API returned an error (4xx / 5xx)
      throw new Error(result.error || `Server error: ${response.status}`);
    }

    // Render results
    renderResult(result);
    showPanel("output");

  } catch (err) {
    console.error("Prediction error:", err);
    errorMessage.textContent = err.message.includes("Failed to fetch")
      ? "Cannot reach the Flask server. Make sure it is running on port 5000."
      : err.message;
    showPanel("error");
  } finally {
    predictBtn.disabled = false;
  }
});

// ── Reset Button ──
resetBtn.addEventListener("click", () => {
  form.reset();
  // Reset tenure display
  document.getElementById("tenureDisplay").textContent = "12 months";
  document.getElementById("tenure").value = 12;
  showPanel("idle");
  window.scrollTo({ top: 0, behavior: "smooth" });
});

// ── Retry Button ──
retryBtn.addEventListener("click", () => {
  showPanel("idle");
  form.scrollIntoView({ behavior: "smooth" });
});

// ── Auto-fill TotalCharges from tenure × monthly (helpful hint) ──
function autoFillTotal() {
  const tenure  = parseFloat(document.getElementById("tenure").value)  || 0;
  const monthly = parseFloat(document.getElementById("MonthlyCharges").value) || 0;
  if (tenure > 0 && monthly > 0) {
    const totalEl = document.getElementById("TotalCharges");
    if (!totalEl.value) {
      totalEl.value = (tenure * monthly).toFixed(2);
    }
  }
}
document.getElementById("MonthlyCharges").addEventListener("blur", autoFillTotal);
document.getElementById("tenure").addEventListener("change", autoFillTotal);

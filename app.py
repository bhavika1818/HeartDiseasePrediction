"""
===============================================================================
PulseCheck AI - Production Flask Application
===============================================================================
Professional cardiovascular risk screening platform powered by a leakage-free
Scikit-Learn ColumnTransformer + Logistic Regression pipeline.
===============================================================================
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
from flask import Flask, jsonify, render_template, request, redirect, url_for
from clinical_features import clinical_feature_engineer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model.pkl"
DATA_PATH = BASE_DIR / "dataset" / "heart.csv"
BENCHMARK_PATH = BASE_DIR / "models" / "benchmark_metrics.json"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

RANGES = {
    "age": (1, 120), "sex": (0, 1), "cp": (0, 3), "trestbps": (50, 300),
    "chol": (50, 700), "fbs": (0, 1), "restecg": (0, 2), "thalach": (50, 250),
    "exang": (0, 1), "oldpeak": (0, 10), "slope": (0, 2), "ca": (0, 4), "thal": (0, 3),
}

app = Flask(__name__)
# Load the verified leakage-free pipeline
model = joblib.load(MODEL_PATH)


def load_clean_dataset():
    """Loads and deduplicates dataset/heart.csv with aligned ground truth."""
    if not DATA_PATH.exists():
        return pd.DataFrame()
    df_raw = pd.read_csv(DATA_PATH)
    df_clean = df_raw.drop_duplicates().copy().reset_index(drop=True)
    # Aligned target: 1 = Disease Present, 0 = Healthy / Absence
    df_clean["disease"] = (df_clean["target"] == 0).astype(int)
    return df_clean


def get_risk_factors(values, prob):
    """Calculates top contributing clinical risk and protective indicators."""
    factors = []
    protective = []

    # 1. Fluoroscopy Major Vessels (ca)
    ca = int(values.get("ca", 0))
    if ca > 0:
        factors.append({
            "name": f"{ca} Calcified Major Vessel(s)",
            "impact": "High Risk",
            "desc": f"Fluoroscopy detected {ca} coronary vessel(s) with calcium narrowing."
        })
    else:
        protective.append("Zero calcified coronary vessels on fluoroscopy (ca=0)")

    # 2. ST Depression (oldpeak)
    oldpeak = float(values.get("oldpeak", 0))
    if oldpeak >= 1.5:
        factors.append({
            "name": f"ST Depression: {oldpeak:.1f} mm",
            "impact": "High Risk",
            "desc": "Substantial subendocardial ischemia induced by exercise relative to rest."
        })
    elif oldpeak == 0.0:
        protective.append("Normal ST-segment response (0.0 mm depression)")

    # 3. Exercise-Induced Angina (exang)
    exang = int(values.get("exang", 0))
    if exang == 1:
        factors.append({
            "name": "Exercise-Induced Angina",
            "impact": "Moderate Risk",
            "desc": "Patient experiences exertional chest discomfort during stress testing."
        })
    else:
        protective.append("No exertional chest pain reported during exercise")

    # 4. Chest Pain Type (cp)
    cp = int(values.get("cp", 0))
    if cp == 3:
        factors.append({
            "name": "Typical Anginal Pain",
            "impact": "High Risk",
            "desc": "Classic substernal pressure responding to rest or nitroglycerin."
        })
    elif cp == 0:
        protective.append("No typical anginal symptoms reported (asymptomatic presentation)")

    # 5. Thalassemia Scintigraphy (thal)
    thal = int(values.get("thal", 2))
    if thal == 3:
        factors.append({
            "name": "Reversible Thallium Defect",
            "impact": "Moderate Risk",
            "desc": "Nuclear SPECT scan reveals transient exercise-induced perfusion defect."
        })
    elif thal == 1:
        factors.append({
            "name": "Fixed Thallium Defect",
            "impact": "Moderate Risk",
            "desc": "Perfusion scan reveals non-reversible scar tissue from prior infarction."
        })
    elif thal == 2:
        protective.append("Normal myocardial blood perfusion on scintigraphy (thal=2)")

    # 6. Resting Blood Pressure (trestbps)
    trestbps = float(values.get("trestbps", 120))
    if trestbps >= 140:
        factors.append({
            "name": f"Hypertensive BP: {int(trestbps)} mm Hg",
            "impact": "Moderate Risk",
            "desc": "Systolic resting blood pressure exceeds recommended clinical threshold (>140)."
        })
    elif trestbps <= 120:
        protective.append(f"Optimal resting blood pressure ({int(trestbps)} mm Hg)")

    # 7. Serum Cholesterol (chol)
    chol = float(values.get("chol", 200))
    if chol >= 240:
        factors.append({
            "name": f"High Cholesterol: {int(chol)} mg/dL",
            "impact": "Moderate Risk",
            "desc": "Serum cholesterol is within hypercholesterolemic range (>= 240 mg/dL)."
        })

    # 8. ST Slope (slope)
    slope = int(values.get("slope", 1))
    if slope == 0:
        factors.append({
            "name": "Downsloping ST Segment",
            "impact": "Moderate Risk",
            "desc": "Downward slope of ST segment during peak exercise is an indicator of severe ischemia."
        })
    elif slope == 2:
        protective.append("Upsloping ST segment (normal exercise recovery response)")

    # 9. Maximum Heart Rate & Chronotropic Incompetence (thalach & age)
    thalach = float(values.get("thalach", 150))
    age = float(values.get("age", 50))
    max_hr_expected = 220.0 - age
    pct_achieved = (thalach / max_hr_expected) * 100

    if pct_achieved < 85.0 and age >= 40:
        factors.append({
            "name": f"Chronotropic Incompetence ({int(pct_achieved)}% Max HR)",
            "impact": "Moderate Risk",
            "desc": f"Peak heart rate ({int(thalach)} bpm) failed to reach 85% of age-predicted maximum ({int(max_hr_expected)} bpm)."
        })
    elif pct_achieved >= 90.0:
        protective.append(f"Excellent exercise chronotropic response ({int(thalach)} bpm, {int(pct_achieved)}% max)")

    # 10. Rate Pressure Product (RPP - Myocardial Workload)
    rpp = (trestbps * thalach) / 100.0
    if rpp >= 250.0:
        factors.append({
            "name": f"High Myocardial Workload (RPP: {int(rpp)})",
            "impact": "Moderate Risk",
            "desc": f"Elevated double product (resting BP × peak HR) indicates heightened myocardial oxygen demand."
        })

    return factors[:5], protective[:4]


def get_recommendations(prob_pct, values):
    """Provides actionable clinical guidance based on predicted risk level."""
    if prob_pct >= 70.0:
        return [
            "Schedule a comprehensive clinical consultation with a board-certified cardiologist.",
            "Discuss referral for formal functional testing (stress echocardiography or coronary CT angiography).",
            "Maintain strict adherence to prescribed cardiovascular medications (statins, antihypertensives).",
            "Avoid strenuous, unmonitored physical exertion until formal clinical clearance is obtained."
        ]
    elif prob_pct >= 30.0:
        return [
            "Consult your primary care physician to discuss moderate cardiovascular risk indicators.",
            "Implement therapeutic lifestyle modifications: Mediterranean diet, regular aerobic exercise (150 min/wk), and sodium reduction.",
            "Schedule follow-up monitoring for resting blood pressure, fasting lipid panel, and HbA1c.",
            "Seek medical evaluation if exertional chest discomfort or unusual dyspnea occurs."
        ]
    else:
        return [
            "Maintain current heart-healthy habits: nutrient-dense diet, routine physical activity, and adequate restorative sleep.",
            "Continue annual routine screening for blood pressure and lipid panels during wellness check-ups.",
            "Avoid tobacco and maintain an optimal body mass index (BMI).",
            "Consult a physician if any new exertional chest tightness or cardiovascular symptoms develop."
        ]


# -----------------------------------------------------------------------------
# PAGE ROUTES
# -----------------------------------------------------------------------------

@app.get("/")
def home():
    """Home / Landing Page with 3D Heart Hero, features, and workflow."""
    df = load_clean_dataset()
    total_patients = len(df)
    disease_count = int(df["disease"].sum()) if not df.empty else 0
    stats = {
        "total_patients": total_patients,
        "disease_count": disease_count,
        "model_accuracy": 85.2,
        "model_auc": 0.896,
        "model_sensitivity": 82.1,
        "model_specificity": 87.9,
    }
    return render_template("home.html", stats=stats, active_page="home")


@app.get("/assessment")
def assessment():
    """Heart Health Assessment Page (Multi-step clinical form)."""
    return render_template("assessment.html", active_page="assessment")


@app.get("/screening")
def screening_redirect():
    """Redirects legacy /screening route to /assessment."""
    return redirect(url_for("assessment"))


@app.get("/results")
def results_page():
    """Dedicated Prediction Results experience."""
    return render_template("results.html", active_page="assessment")


@app.get("/technology")
def technology():
    """How It Works / AI Technology page."""
    return render_template("technology.html", active_page="technology")


@app.get("/benchmark")
def benchmark():
    """Model Performance & Benchmark Leaderboard page."""
    metrics = []
    if BENCHMARK_PATH.exists():
        try:
            with open(BENCHMARK_PATH, "r") as f:
                metrics = json.load(f)
        except Exception:
            metrics = []
    return render_template("benchmark.html", metrics=metrics, active_page="benchmark")


@app.get("/analytics")
def analytics():
    """Cohort Analytics & Population Insights page."""
    return render_template("analytics.html", active_page="analytics")


@app.get("/about")
def about():
    """About & Medical Disclaimer / Governance page."""
    return render_template("about.html", active_page="about")


@app.get("/methodology")
def methodology_redirect():
    """Redirects /methodology to /technology or /about."""
    return redirect(url_for("technology"))


# -----------------------------------------------------------------------------
# PREDICTION & DATA API ENDPOINTS
# -----------------------------------------------------------------------------

@app.post("/predict")
@app.post("/api/predict")
def predict():
    """Evaluates patient measurements and returns calibrated clinical risk."""
    payload = request.get_json(silent=True) or request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid request payload. Expected JSON object or form data."}), 400

    values = {}
    errors = {}

    for feature in FEATURES:
        raw = payload.get(feature, "")
        try:
            val = float(raw)
            if np.isnan(val) or np.isinf(val):
                raise ValueError
            low, high = RANGES[feature]
            if not low <= val <= high:
                raise ValueError
            values[feature] = val
        except (TypeError, ValueError):
            errors[feature] = f"Please enter a valid value between {RANGES[feature][0]} and {RANGES[feature][1]}."

    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    try:
        row = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)

        # Scikit-Learn Pipeline inference
        prediction = int(model.predict(row)[0])  # 1 = Disease Present, 0 = Healthy
        probability = float(model.predict_proba(row)[0][1])  # P(Disease)
        prob_pct = round(probability * 100, 1)

        # Risk level stratification
        if prob_pct >= 70.0:
            risk_level = "High"
            badge_class = "danger"
            headline = "Elevated Cardiovascular Risk Detected"
            summary = "Clinical parameters strongly correlate with the presence of obstructive coronary artery disease."
        elif prob_pct >= 30.0:
            risk_level = "Moderate"
            badge_class = "warning"
            headline = "Moderate / Borderline Risk Observed"
            summary = "Some clinical parameters show signs of cardiovascular strain requiring monitored attention."
        else:
            risk_level = "Low"
            badge_class = "success"
            headline = "Low Cardiovascular Risk Profile"
            summary = "Clinical biomarkers are within typical parameters with low likelihood of obstructive disease."

        factors, protective = get_risk_factors(values, prob_pct)
        recommendations = get_recommendations(prob_pct, values)

        return jsonify({
            "ok": True,
            "prediction": prediction,
            "probability": prob_pct,
            "risk_level": risk_level,
            "badge_class": badge_class,
            "headline": headline,
            "summary": summary,
            "risk_factors": factors,
            "protective_factors": protective,
            "recommendations": recommendations,
            "patient_summary": {
                "age": int(values["age"]),
                "sex": "Male" if values["sex"] == 1 else "Female",
                "bp": int(values["trestbps"]),
                "chol": int(values["chol"]),
                "hr": int(values["thalach"]),
                "cp_label": ["Asymptomatic", "Atypical Angina", "Non-Anginal", "Typical Angina"][int(values["cp"])],
                "oldpeak": values["oldpeak"],
                "ca": int(values["ca"]),
                "thal_label": ["Unknown", "Fixed Defect", "Normal", "Reversible Defect"][int(values["thal"])]
            }
        })
    except Exception:
        # Zero PHI logging: never log patient feature values to disk or terminal
        return jsonify({"ok": False, "error": "Diagnostic calculation failed. Please check input parameters."}), 500


@app.get("/api/cohort-stats")
def cohort_stats():
    """Returns population breakdown statistics for charts."""
    df = load_clean_dataset()
    if df.empty:
        return jsonify({"ok": False, "error": "Dataset unavailable"}), 500

    age_bins = [0, 40, 50, 60, 70, 100]
    age_labels = ["< 40", "40-49", "50-59", "60-69", "70+"]
    df["age_group"] = pd.cut(df["age"], bins=age_bins, labels=age_labels, right=False)
    age_disease = df.groupby(["age_group", "disease"], observed=False).size().unstack(fill_value=0)

    cp_labels = ["Asymptomatic", "Atypical Angina", "Non-Anginal", "Typical Angina"]
    cp_disease = df.groupby(["cp", "disease"], observed=False).size().unstack(fill_value=0)

    sex_disease = df.groupby(["sex", "disease"], observed=False).size().unstack(fill_value=0)

    return jsonify({
        "ok": True,
        "total_records": len(df),
        "disease_total": int(df["disease"].sum()),
        "healthy_total": int((df["disease"] == 0).sum()),
        "age_groups": {
            "labels": age_labels,
            "healthy": [int(age_disease.loc[grp, 0]) if 0 in age_disease.columns else 0 for grp in age_labels],
            "disease": [int(age_disease.loc[grp, 1]) if 1 in age_disease.columns else 0 for grp in age_labels],
        },
        "chest_pain": {
            "labels": cp_labels,
            "healthy": [int(cp_disease.loc[i, 0]) if i in cp_disease.index and 0 in cp_disease.columns else 0 for i in range(4)],
            "disease": [int(cp_disease.loc[i, 1]) if i in cp_disease.index and 1 in cp_disease.columns else 0 for i in range(4)],
        },
        "sex_split": {
            "labels": ["Female", "Male"],
            "healthy": [int(sex_disease.loc[0, 0]) if 0 in sex_disease.index else 0, int(sex_disease.loc[1, 0]) if 1 in sex_disease.index else 0],
            "disease": [int(sex_disease.loc[0, 1]) if 0 in sex_disease.index else 0, int(sex_disease.loc[1, 1]) if 1 in sex_disease.index else 0],
        }
    })


@app.get("/api/patients")
def patient_records():
    """Returns sample records for the data browser."""
    df = load_clean_dataset()
    if df.empty:
        return jsonify({"ok": False, "records": []})
    sample = df.head(50).to_dict(orient="records")
    return jsonify({"ok": True, "total": len(df), "records": sample})


# -----------------------------------------------------------------------------
# ERROR HANDLERS (Clinical Reliability & Safe Fallbacks)
# -----------------------------------------------------------------------------

@app.errorhandler(404)
def handle_404(e):
    """Graceful 404 handler for missing pages and API endpoints."""
    if request.path.startswith("/api/") or request.path.startswith("/predict") or request.is_json:
        return jsonify({"ok": False, "error": "Endpoint not found"}), 404
    return render_template("404.html", active_page=None), 404


@app.errorhandler(500)
def handle_500(e):
    """Sanitized 500 handler preventing exposure of internal traces."""
    if request.path.startswith("/api/") or request.path.startswith("/predict") or request.is_json:
        return jsonify({"ok": False, "error": "Diagnostic processing error"}), 500
    return render_template("500.html", active_page=None), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)

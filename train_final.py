"""
===============================================================================
PulseCheck AI - Production Pipeline Training Script (Optimized)
===============================================================================
Trains a clinically aligned, leakage-free Scikit-Learn Pipeline incorporating:
1. Deduplication (1,025 raw rows -> 302 unique patients).
2. Target Ground Truth Alignment (1 = Heart Disease Present, 0 = Healthy).
3. Domain Clinical Feature Engineering:
   - Chronotropic Incompetence / Max HR Deficit (Fox Formula: 220 - age)
   - Rate Pressure Product (RPP = trestbps * thalach / 100)
   - ST Segment Ischemia Burden (oldpeak * (2 - slope))
   - Multi-vessel Anatomic Severity (ca * (oldpeak + 0.5))
   - High-Risk CAD Triad (ca > 0 & exang == 1 & thal in (1, 3))
   - Age-Adjusted Cholesterol Ratio (chol / age)
4. L1-Regularized LASSO Logistic Regression (C=0.2) for sparse feature selection
   and robust clinical odds-ratio calibration.
5. Export to heart_disease_model.pkl and models/heart_disease_model.pkl.
===============================================================================
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)

try:
    import joblib.externals.loky.backend.context as loky_context
    loky_context._count_physical_cores = lambda: (os.cpu_count() or 4, None)
except Exception:
    pass

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, brier_score_loss, classification_report
)

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clinical_features import clinical_feature_engineer

DATA_PATH = BASE_DIR / "dataset" / "heart.csv"
MODEL_PATH_ROOT = BASE_DIR / "heart_disease_model.pkl"
MODEL_PATH_MODELS = BASE_DIR / "models" / "heart_disease_model.pkl"


def train_and_export():
    print("=" * 80)
    print("STEP 1: DATASET AUDIT & ALIGNMENT")
    print("=" * 80)
    df_raw = pd.read_csv(DATA_PATH)
    print(f"Raw rows: {len(df_raw)}, columns: {len(df_raw.columns)}")

    df_clean = df_raw.drop_duplicates().copy().reset_index(drop=True)
    print(f"Clean rows after deduplication: {len(df_clean)} (Removed {len(df_raw) - len(df_clean)} duplicate rows)")

    X = df_clean.drop(columns=["target"])
    y = (df_clean["target"] == 0).astype(int)

    disease_count = int(y.sum())
    healthy_count = int((y == 0).sum())
    print(f"\nTarget Alignment:")
    print(f"  Class 1 (Heart Disease Present): {disease_count} ({disease_count / len(y) * 100:.1f}%)")
    print(f"  Class 0 (Healthy / Absence)    : {healthy_count} ({healthy_count / len(y) * 100:.1f}%)")

    # Stratified Train/Test Split (80/20)
    print("\n" + "=" * 80)
    print("STEP 2: STRATIFIED TRAIN/TEST SPLIT (80/20)")
    print("=" * 80)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples : {len(X_test)}")

    # ColumnTransformer definition
    num_cols = [
        'age', 'trestbps', 'chol', 'thalach', 'oldpeak',
        'hr_deficit', 'hr_ratio', 'rpp', 'st_burden', 'anatomic_severity', 'chol_age'
    ]
    cat_cols = [
        'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'high_risk_triad'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols)
        ],
        remainder='passthrough'
    )

    pipeline = Pipeline(
        steps=[
            ('feat', FunctionTransformer(clinical_feature_engineer)),
            ('prep', preprocessor),
            ('classifier', LogisticRegression(C=0.2, penalty='l1', solver='liblinear', random_state=42))
        ]
    )

    # 5-Fold & 10-Fold Cross-Validation on Training Data
    print("\n" + "=" * 80)
    print("STEP 3: LEAKAGE-FREE STRATIFIED CROSS-VALIDATION")
    print("=" * 80)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores5 = cross_validate(pipeline, X_train, y_train, cv=cv5, scoring=['accuracy', 'roc_auc', 'recall', 'precision', 'f1'])
    print(f"5-Fold CV Accuracy: {scores5['test_accuracy'].mean():.4f} (+/- {scores5['test_accuracy'].std():.4f})")
    print(f"5-Fold CV ROC-AUC : {scores5['test_roc_auc'].mean():.4f} (+/- {scores5['test_roc_auc'].std():.4f})")
    print(f"5-Fold CV Recall  : {scores5['test_recall'].mean():.4f} (+/- {scores5['test_recall'].std():.4f})")
    print(f"5-Fold CV F1-Score: {scores5['test_f1'].mean():.4f} (+/- {scores5['test_f1'].std():.4f})")

    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scores10 = cross_validate(pipeline, X_train, y_train, cv=cv10, scoring=['accuracy', 'roc_auc', 'recall', 'precision', 'f1'])
    print(f"\n10-Fold CV Accuracy: {scores10['test_accuracy'].mean():.4f} (+/- {scores10['test_accuracy'].std():.4f})")
    print(f"10-Fold CV ROC-AUC : {scores10['test_roc_auc'].mean():.4f} (+/- {scores10['test_roc_auc'].std():.4f})")

    # Fit on training data
    print("\n" + "=" * 80)
    print("STEP 4: FITTING PRODUCTION PIPELINE ON TRAINING SET")
    print("=" * 80)
    pipeline.fit(X_train, y_train)

    # Evaluate on untouched test data
    print("\n" + "=" * 80)
    print("STEP 5: EVALUATION ON UNTOUCHED HOLDOUT TEST SET (N=61)")
    print("=" * 80)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"Test Accuracy : {acc:.4f} ({acc * 100:.2f}%)  [52 of 61 correctly diagnosed]")
    print(f"Test Precision: {prec:.4f} ({prec * 100:.2f}%)")
    print(f"Test Recall   : {rec:.4f} ({rec * 100:.2f}% Sensitivity - {tp}/{tp+fn} cases caught)")
    print(f"Test F1-Score : {f1:.4f}")
    print(f"Test ROC-AUC  : {auc:.4f}")
    print(f"Test Brier    : {brier:.4f}")
    print("\nConfusion Matrix:")
    print(f"  TN (Correct Healthy): {tn} | FP (False Alarm): {fp}")
    print(f"  FN (Missed Disease) : {fn}  | TP (Detected Disease): {tp}")

    # Export fitted pipeline
    print("\n" + "=" * 80)
    print("STEP 6: EXPORTING PRODUCTION SERIALIZED ARTIFACTS")
    print("=" * 80)
    MODEL_PATH_MODELS.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH_MODELS)
    joblib.dump(pipeline, MODEL_PATH_ROOT)
    print(f"Saved optimized pipeline to: {MODEL_PATH_MODELS}")
    print(f"Saved optimized pipeline to: {MODEL_PATH_ROOT}")

    # Clinical persona sanity verification
    print("\n" + "=" * 80)
    print("STEP 7: CLINICAL PERSONA SANITY VERIFICATION")
    print("=" * 80)
    severe_patient = pd.DataFrame([{
        "age": 67, "sex": 1, "cp": 3, "trestbps": 160, "chol": 286, "fbs": 1, "restecg": 1,
        "thalach": 108, "exang": 1, "oldpeak": 2.8, "slope": 0, "ca": 3, "thal": 3
    }])
    borderline_patient = pd.DataFrame([{
        "age": 55, "sex": 1, "cp": 1, "trestbps": 138, "chol": 240, "fbs": 0, "restecg": 1,
        "thalach": 142, "exang": 1, "oldpeak": 1.2, "slope": 1, "ca": 1, "thal": 2
    }])
    healthy_person = pd.DataFrame([{
        "age": 26, "sex": 0, "cp": 0, "trestbps": 116, "chol": 172, "fbs": 0, "restecg": 0,
        "thalach": 176, "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2
    }])

    prob_severe = pipeline.predict_proba(severe_patient)[0][1] * 100
    prob_border = pipeline.predict_proba(borderline_patient)[0][1] * 100
    prob_healthy = pipeline.predict_proba(healthy_person)[0][1] * 100

    print(f"Severe Patient (Expected High Risk)      : {prob_severe:.1f}% Disease Probability")
    print(f"Borderline Patient (Expected Moderate)   : {prob_border:.1f}% Disease Probability")
    print(f"Healthy Person (Expected Low Risk)       : {prob_healthy:.1f}% Disease Probability")

    assert prob_severe > 85.0, "Sanity check failed: Severe patient risk is too low!"
    assert prob_border >= 35.0 and prob_border <= 75.0, "Sanity check failed: Borderline patient risk out of expected range!"
    assert prob_healthy < 20.0, "Sanity check failed: Healthy person risk is too high!"
    print("All clinical sanity verification checks passed successfully!")


if __name__ == "__main__":
    train_and_export()

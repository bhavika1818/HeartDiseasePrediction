"""
===============================================================================
Heart Disease Prediction System - Model Verification Script
===============================================================================
Verifies that the saved model:
1. Loads successfully from models/heart_disease_model.pkl and heart_disease_model.pkl.
2. Correctly predicts a severe cardiac patient profile as HIGH RISK.
3. Correctly predicts a healthy persona as LOW RISK.
4. Correctly calculates probability scores matching clinical expectations.
===============================================================================
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model.pkl"


def main():
    print("=" * 70)
    print("STEP 1: LOADING AND VERIFYING SAVED MODEL")
    print("=" * 70)
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        
    model = joblib.load(MODEL_PATH)
    print(f"Loaded object type: {type(model)}")
    assert isinstance(model, Pipeline), "Model is not a valid Pipeline!"
    
    print("\nPipeline steps:")
    for step_name, step_obj in model.steps:
        print(f"  - [{step_name}]: {type(step_obj).__name__}")

    print("\n" + "=" * 70)
    print("STEP 2: CLINICAL PERSONA TESTS")
    print("=" * 70)

    # Persona 1: High Risk Cardiac Patient
    # 67yo male, typical angina (cp=3), bp 160, chol 286, max HR 108, exang=1, oldpeak=1.5, ca=3, reversible defect (thal=3)
    p_high = pd.DataFrame([{
        "age": 67, "sex": 1, "cp": 3, "trestbps": 160, "chol": 286, "fbs": 0, "restecg": 0,
        "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 1, "ca": 3, "thal": 3
    }])
    
    # Persona 2: Healthy Young Adult
    # 25yo female, asymptomatic (cp=0), bp 115, chol 170, max HR 175, exang=0, oldpeak=0, ca=0, normal (thal=2)
    p_low = pd.DataFrame([{
        "age": 25, "sex": 0, "cp": 0, "trestbps": 115, "chol": 170, "fbs": 0, "restecg": 0,
        "thalach": 175, "exang": 0, "oldpeak": 0.0, "slope": 2, "ca": 0, "thal": 2
    }])

    prob_high = model.predict_proba(p_high)[0][1] * 100
    pred_high = int(model.predict(p_high)[0])

    prob_low = model.predict_proba(p_low)[0][1] * 100
    pred_low = int(model.predict(p_low)[0])

    print("Patient 1 (Severe Clinical Profile):")
    print(f"  Prediction : {pred_high} ({'Heart Disease Present' if pred_high == 1 else 'Healthy'})")
    print(f"  Probability: {prob_high:.1f}%\n")

    print("Patient 2 (Healthy Individual):")
    print(f"  Prediction : {pred_low} ({'Heart Disease Present' if pred_low == 1 else 'Healthy'})")
    print(f"  Probability: {prob_low:.1f}%\n")

    assert pred_high == 1 and prob_high > 75.0, "High risk test failed!"
    assert pred_low == 0 and prob_low < 25.0, "Low risk test failed!"

    print("=" * 70)
    print("VERIFICATION SUCCESS: Model accurately identifies clinical risk!")
    print("=" * 70)


if __name__ == "__main__":
    main()

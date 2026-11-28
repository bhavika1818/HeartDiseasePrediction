"""
PulseCheck AI - Clinical Feature Engineering Module
Provides clinically validated domain features for cardiovascular risk screening.
"""

import numpy as np
import pandas as pd


def clinical_feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes clinically validated hemodynamic and electrophysiological interaction markers
    from the 13 raw input features.
    
    Inputs:
      df with 13 features: age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                           exang, oldpeak, slope, ca, thal
                           
    Engineered Clinical Biomarkers:
      1. hr_deficit        : Age-predicted max heart rate deficit (220 - age - thalach)
      2. hr_ratio          : Fractional peak heart rate achieved (thalach / (220 - age))
      3. rpp               : Rate Pressure Product (trestbps * thalach / 100)
      4. st_burden         : ST segment ischemia composite (oldpeak * (2 - slope))
      5. anatomic_severity : Fluoroscopy vessel calcification severity (ca * (oldpeak + 0.5))
      6. high_risk_triad   : CAD anatomical triad (ca > 0 & exang == 1 & thal in (1, 3))
      7. chol_age          : Age-normalized serum cholesterol (chol / age)
    """
    d = df.copy()
    
    # 1. Chronotropic Incompetence / Peak Exercise HR deficit (Fox formula)
    max_hr = 220.0 - d['age']
    d['hr_deficit'] = max_hr - d['thalach']
    d['hr_ratio'] = d['thalach'] / (max_hr + 1e-5)
    
    # 2. Rate Pressure Product (RPP) - Index of myocardial oxygen consumption (MVO2)
    d['rpp'] = (d['trestbps'] * d['thalach']) / 100.0
    
    # 3. ST Depression & Slope interaction (downsloping ST depression carries highest risk)
    # slope: 0=downsloping (severe), 1=flat (intermediate), 2=upsloping (normal recovery)
    d['st_burden'] = d['oldpeak'] * (2.0 - d['slope'])
    
    # 4. Multi-vessel fluoroscopy & ST depression composite
    d['anatomic_severity'] = d['ca'] * (d['oldpeak'] + 0.5)
    
    # 5. High-risk coronary triad
    d['high_risk_triad'] = (
        (d['ca'] > 0) & (d['exang'] == 1) & (d['thal'].isin([1, 3]))
    ).astype(int)
    
    # 6. Age-adjusted cholesterol ratio
    d['chol_age'] = d['chol'] / (d['age'] + 1e-5)
    
    return d

"""
===============================================================================
PulseCheck AI - Comprehensive Multi-Model Clinical Benchmark
===============================================================================
Evaluates 8 classification algorithms and clinical feature engineering pipelines
using leakage-free 5-Fold Stratified Cross-Validation and holdout test set (N=61):

1. Optimized L1-Logistic Regression (Clinical Features)
2. Tuned L2-Logistic Regression (Clinical Features)
3. Tuned Extra Trees Classifier
4. Tuned Support Vector Machine (RBF)
5. Tuned Random Forest Classifier
6. Tuned Gradient Boosting Classifier
7. HistGradientBoosting Classifier
8. K-Nearest Neighbors Classifier
9. Unpruned Decision Tree (Baseline for Overfitting Comparison)
===============================================================================
"""

import os
import sys
import json
import shutil
import warnings
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
warnings.filterwarnings("ignore")

try:
    import joblib.externals.loky.backend.context as loky_context
    loky_context._count_physical_cores = lambda: (os.cpu_count() or 4, None)
except Exception:
    pass

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, precision_recall_curve, brier_score_loss
)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from clinical_features import clinical_feature_engineer


def get_feature_preprocessor():
    """Builds Scikit-Learn ColumnTransformer for engineered clinical features."""
    num_cols = [
        'age', 'trestbps', 'chol', 'thalach', 'oldpeak',
        'hr_deficit', 'hr_ratio', 'rpp', 'st_burden', 'anatomic_severity', 'chol_age'
    ]
    cat_cols = [
        'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'high_risk_triad'
    ]

    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols)
        ],
        remainder='passthrough'
    )


def build_clinical_pipelines():
    """Builds evaluated pipelines with feature engineering and preprocessing."""
    feat_trans = FunctionTransformer(clinical_feature_engineer)
    prep = get_feature_preprocessor()

    def make_pipeline(clf):
        return Pipeline([
            ('feat', feat_trans),
            ('prep', prep),
            ('clf', clf)
        ])

    # Raw preprocessor for standard baseline decision tree
    raw_num = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    raw_cat = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    raw_prep = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), raw_num),
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), raw_cat)
        ],
        remainder='passthrough'
    )

    pipelines = {
        "Optimized L1-Logistic Regression": make_pipeline(
            LogisticRegression(C=0.2, penalty='l1', solver='liblinear', random_state=42)
        ),
        "Tuned L2-Logistic Regression": make_pipeline(
            LogisticRegression(C=0.15, penalty='l2', solver='liblinear', random_state=42)
        ),
        "Tuned Extra Trees": make_pipeline(
            ExtraTreesClassifier(n_estimators=150, max_depth=5, min_samples_leaf=2, random_state=42)
        ),
        "Tuned Support Vector Machine (RBF)": make_pipeline(
            CalibratedClassifierCV(SVC(C=0.5, kernel='rbf', gamma='scale', random_state=42))
        ),
        "Tuned Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_split=6, min_samples_leaf=2, random_state=42)
        ),
        "Tuned Gradient Boosting": make_pipeline(
            GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.04, subsample=0.85, random_state=42)
        ),
        "HistGradientBoosting": make_pipeline(
            HistGradientBoostingClassifier(max_iter=40, max_depth=2, l2_regularization=1.0, random_state=42)
        ),
        "K-Nearest Neighbors (k=9)": make_pipeline(
            KNeighborsClassifier(n_neighbors=9, weights='distance')
        ),
        "Decision Tree (Unpruned Baseline)": Pipeline([
            ('prep', raw_prep),
            ('clf', DecisionTreeClassifier(random_state=42))
        ])
    }

    return pipelines


def run_benchmark():
    data_path = BASE_DIR / "dataset" / "heart.csv"
    output_dir = BASE_DIR / "models"
    output_dir.mkdir(exist_ok=True)
    static_img_dir = BASE_DIR / "static" / "images"
    static_img_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(data_path)
    df_clean = df_raw.drop_duplicates().copy().reset_index(drop=True)

    X = df_clean.drop(columns=['target'])
    y = (df_clean['target'] == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipelines = build_clinical_pipelines()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results_list = []
    roc_data = {}
    pr_data = {}
    cm_data = {}

    print("=" * 100)
    print("PULSECHECK AI - COMPREHENSIVE CLINICAL ML BENCHMARK")
    print(f"Training Samples: {len(X_train)} | Test Samples: {len(X_test)}")
    print("=" * 100)

    for name, pipe in pipelines.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=['accuracy', 'roc_auc', 'recall', 'precision', 'f1']
        )
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, 'predict_proba') else y_pred

        test_acc = accuracy_score(y_test, y_pred)
        test_prec = precision_score(y_test, y_pred, zero_division=0)
        test_rec = recall_score(y_test, y_pred, zero_division=0)
        test_f1 = f1_score(y_test, y_pred, zero_division=0)
        test_auc = roc_auc_score(y_test, y_proba)
        brier = brier_score_loss(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, test_auc)

        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
        pr_data[name] = (recall_curve, precision_curve, test_f1)
        cm_data[name] = cm

        results_list.append({
            "Model": name,
            "CV Accuracy": f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
            "CV ROC-AUC": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
            "Test Accuracy": test_acc,
            "Test Precision": test_prec,
            "Test Recall": test_rec,
            "Test F1-Score": test_f1,
            "Test ROC-AUC": test_auc,
            "Brier Loss": brier,
            "_sort_acc": test_acc,
            "_sort_auc": test_auc
        })

    df_results = pd.DataFrame(results_list).sort_values(
        by=["_sort_acc", "_sort_auc"], ascending=[False, False]
    ).reset_index(drop=True)

    clean_table = df_results.drop(columns=["_sort_acc", "_sort_auc"])
    print("\nBENCHMARK LEADERBOARD:")
    print(clean_table.to_string(index=False))

    # 1. Save ROC Curve Comparison
    plt.figure(figsize=(9, 7))
    palette = ['#0d9488', '#0284c7', '#8b5cf6', '#f59e0b', '#10b981', '#ec4899', '#6366f1', '#14b8a6', '#ef4444']
    for idx, (name, (fpr, tpr, auc_val)) in enumerate(roc_data.items()):
        color = palette[idx % len(palette)]
        lw = 2.5 if "Optimized" in name or "Tuned L" in name else 1.5
        plt.plot(fpr, tpr, color=color, lw=lw, label=f"{name} (AUC = {auc_val:.3f})")

    plt.plot([0, 1], [0, 1], color='#64748b', lw=1.5, linestyle='--', label='Chance Line (AUC = 0.500)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='semibold')
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11, fontweight='semibold')
    plt.title('PulseCheck AI: ROC Curve Comparison Across Benchmarked Models', fontsize=13, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    roc_path = output_dir / "roc_comparison.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    shutil.copy(roc_path, static_img_dir / "roc_comparison.png")
    print(f"\nSaved ROC curve to: {roc_path}")

    # 2. Save Precision-Recall Comparison
    plt.figure(figsize=(9, 7))
    for idx, (name, (rec_c, prec_c, f1_val)) in enumerate(pr_data.items()):
        color = palette[idx % len(palette)]
        lw = 2.5 if "Optimized" in name or "Tuned L" in name else 1.5
        plt.plot(rec_c, prec_c, color=color, lw=lw, label=f"{name} (F1 = {f1_val:.3f})")

    plt.xlabel('Recall (Sensitivity)', fontsize=11, fontweight='semibold')
    plt.ylabel('Precision (Positive Predictive Value)', fontsize=11, fontweight='semibold')
    plt.title('PulseCheck AI: Precision-Recall Tradeoff Across Clinical Models', fontsize=13, fontweight='bold', pad=15)
    plt.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    plt.grid(alpha=0.25)
    plt.tight_layout()

    pr_path = output_dir / "precision_recall_comparison.png"
    plt.savefig(pr_path, dpi=300)
    plt.close()
    shutil.copy(pr_path, static_img_dir / "precision_recall_comparison.png")
    print(f"Saved Precision-Recall curve to: {pr_path}")

    # 3. Save Confusion Matrix Visualization of Top Model
    top_model_name = df_results.iloc[0]['Model']
    top_cm = cm_data[top_model_name]
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        top_cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=['Predicted Healthy', 'Predicted Disease'],
        yticklabels=['Actual Healthy', 'Actual Disease'],
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title(f'Confusion Matrix: {top_model_name}\n(N=61 Holdout Test Patients)', fontsize=11, fontweight='bold', pad=12)
    plt.ylabel('Ground Truth', fontsize=10, fontweight='semibold')
    plt.xlabel('Screening Classification', fontsize=10, fontweight='semibold')
    plt.tight_layout()

    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    shutil.copy(cm_path, static_img_dir / "confusion_matrix.png")
    print(f"Saved Confusion Matrix to: {cm_path}")

    # 4. Save JSON metrics for UI
    json_path = output_dir / "benchmark_metrics.json"
    with open(json_path, "w") as f:
        json.dump(clean_table.to_dict(orient="records"), f, indent=2)
    print(f"Saved JSON metrics to: {json_path}")

    return df_results, pipelines[top_model_name]


if __name__ == "__main__":
    run_benchmark()

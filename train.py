"""
Rainfall Prediction Machine Learning Pipeline
Trains and compares multiple classification models for rainfall occurrence (Yes/No)
and a regression model for rainfall intensity (mm).
Generates performance metrics and visual plots (ROC curve, Confusion Matrix, Feature Importance).
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "2"

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance

# Set plot style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates meteorologically relevant derived features."""
    df = df.copy()
    
    # 1. Diurnal temperature swing
    df["TempRange"] = df["MaxTemp"] - df["MinTemp"]
    
    # 2. Barometric pressure trend (delta between 3pm and 9am)
    df["PressureChange"] = df["Pressure3pm"] - df["Pressure9am"]
    
    # 3. Moisture metrics
    df["HumidityAvg"] = (df["Humidity9am"] + df["Humidity3pm"]) / 2.0
    df["HumidityChange"] = df["Humidity3pm"] - df["Humidity9am"]
    
    # 4. Cloudiness average
    df["CloudAvg"] = (df["Cloud9am"] + df["Cloud3pm"]) / 2.0
    
    # 5. Afternoon warming
    df["TempChange"] = df["Temp3pm"] - df["Temp9am"]
    
    # 6. Approximate Dew Point using Magnus-Tetens formula rule of thumb
    df["DewPointApprox"] = df["Temp3pm"] - ((100.0 - df["Humidity3pm"]) / 5.0)
    
    return df


def build_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    """Constructs column transformer with scaling and one-hot encoding."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
        ]
    )
    return preprocessor


def train_and_evaluate(data_path: str = "rainfall_dataset.csv", output_dir: str = "artifacts") -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("RAIN PREDICTION MACHINE LEARNING PIPELINE")
    print("=" * 60)
    
    # 1. Load data
    if not os.path.exists(data_path):
        from generate_dataset import generate_meteorological_dataset
        print(f"Data file '{data_path}' not found. Generating realistic meteorological dataset...")
        df = generate_meteorological_dataset(n_samples=5000)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)
        
    print(f"Dataset Loaded: {df.shape[0]} samples, {df.shape[1]} raw columns.")
    
    # 2. Feature engineering
    df_feat = engineer_features(df)
    
    # Define feature groups
    categorical_cols = ["WindDir", "RainToday", "Season"]
    target_cls = "RainTomorrow"
    target_reg = "RainfallTomorrow"
    
    exclude_cols = [target_cls, target_reg]
    feature_cols = [col for col in df_feat.columns if col not in exclude_cols]
    numeric_cols = [col for col in feature_cols if col not in categorical_cols]
    
    print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
    
    X = df_feat[feature_cols]
    y_cls = df_feat[target_cls]
    y_reg = df_feat[target_reg]
    
    # Train / test split (80% train, 20% test)
    X_train, X_test, y_train_cls, y_test_cls, y_train_reg, y_test_reg = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )
    
    print(f"Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")
    print(f"Target distribution in Train (Rain=1): {y_train_cls.mean():.2%}")
    print(f"Target distribution in Test (Rain=1): {y_test_cls.mean():.2%}\n")
    
    # 3. Model Candidates
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    
    classifiers = {
        "Logistic Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=1))
        ]),
        "Hist Gradient Boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=31, random_state=42))
        ])
    }
    
    # Cross-validation & Evaluation
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("-" * 60)
    print("CLASSIFIER COMPARISON (5-Fold Stratified Cross Validation)")
    print("-" * 60)
    
    best_model_name = None
    best_auc = -1.0
    
    for name, pipe in classifiers.items():
        # Cross-validation AUC score
        cv_scores = cross_val_score(pipe, X_train, y_train_cls, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train_cls)
        
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test_cls, y_pred)
        prec = precision_score(y_test_cls, y_pred)
        rec = recall_score(y_test_cls, y_pred)
        f1 = f1_score(y_test_cls, y_pred)
        auc = roc_auc_score(y_test_cls, y_prob)
        
        results[name] = {
            "cv_auc_mean": float(np.mean(cv_scores)),
            "cv_auc_std": float(np.std(cv_scores)),
            "test_accuracy": float(acc),
            "test_precision": float(prec),
            "test_recall": float(rec),
            "test_f1": float(f1),
            "test_auc": float(auc),
            "pipeline": pipe,
            "y_pred": y_pred,
            "y_prob": y_prob
        }
        
        print(f"[{name}]")
        print(f"  CV ROC-AUC:   {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores):.4f})")
        print(f"  Test Accuracy: {acc:.4f} | Test F1: {f1:.4f} | Test ROC-AUC: {auc:.4f}")
        print(f"  Precision:     {prec:.4f} | Recall:  {rec:.4f}\n")
        
        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            
    print(f"==> Best Performing Model: {best_model_name} (ROC-AUC: {best_auc:.4f})")
    best_cls_pipeline = results[best_model_name]["pipeline"]
    
    # 4. Train Regression Model for Rainfall Amount
    print("\n" + "-" * 60)
    print("TRAINING RAINFALL AMOUNT REGRESSION MODEL")
    print("-" * 60)
    
    # Train regressor on rainy subset to estimate intensity
    rainy_mask = y_train_cls == 1
    reg_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=1))
    ])
    reg_pipeline.fit(X_train[rainy_mask], y_train_reg[rainy_mask])
    
    # Evaluate regressor on rainy test samples
    test_rainy_mask = y_test_cls == 1
    y_pred_reg = reg_pipeline.predict(X_test[test_rainy_mask])
    rmse = np.sqrt(mean_squared_error(y_test_reg[test_rainy_mask], y_pred_reg))
    r2 = r2_score(y_test_reg[test_rainy_mask], y_pred_reg)
    print(f"Rainfall Amount Regressor -> RMSE: {rmse:.2f} mm | R2: {r2:.3f}")
    
    # 5. Generate Visualizations
    print("\nGenerating evaluation charts...")
    # Plot 1: ROC Curves
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test_cls, res["y_prob"])
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {res['test_auc']:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random Chance")
    plt.title("Rainfall Prediction: ROC Curves", fontsize=14, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    roc_plot_path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(roc_plot_path, dpi=200)
    plt.close()
    
    # Plot 2: Confusion Matrix for Best Model
    best_cm = confusion_matrix(y_test_cls, results[best_model_name]["y_pred"])
    plt.figure(figsize=(6, 5))
    plt.imshow(best_cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix ({best_model_name})", fontsize=13, fontweight="bold")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["No Rain", "Rain"], fontsize=11)
    plt.yticks(tick_marks, ["No Rain", "Rain"], fontsize=11)
    
    thresh = best_cm.max() / 2.0
    for i in range(best_cm.shape[0]):
        for j in range(best_cm.shape[1]):
            plt.text(j, i, format(best_cm[i, j], "d"),
                     horizontalalignment="center",
                     color="white" if best_cm[i, j] > thresh else "black",
                     fontsize=14, fontweight="bold")
    plt.ylabel("Actual Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    cm_plot_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_plot_path, dpi=200)
    plt.close()
    
    # Plot 3: Permutation Feature Importance for Best Model
    print("Calculating permutation feature importances...")
    perm_importance = permutation_importance(
        best_cls_pipeline, X_test, y_test_cls, n_repeats=5, random_state=42, scoring="roc_auc"
    )
    sorted_importances_idx = perm_importance.importances_mean.argsort()[::-1][:10]
    
    top_features = [feature_cols[i] for i in sorted_importances_idx]
    top_importances = perm_importance.importances_mean[sorted_importances_idx]
    
    plt.figure(figsize=(9, 6))
    plt.barh(range(len(top_features)), top_importances[::-1], color="#2b5c8f", align="center")
    plt.yticks(range(len(top_features)), top_features[::-1], fontsize=11)
    plt.xlabel("Mean ROC-AUC Drop When Shuffled", fontsize=12)
    plt.title(f"Top 10 Most Important Weather Predictors ({best_model_name})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    feat_plot_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(feat_plot_path, dpi=200)
    plt.close()
    
    # 6. Save models and metadata
    model_bundle = {
        "best_model_name": best_model_name,
        "classification_pipeline": best_cls_pipeline,
        "regression_pipeline": reg_pipeline,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "metrics": {
            k: {m: res[m] for m in ["cv_auc_mean", "test_accuracy", "test_precision", "test_recall", "test_f1", "test_auc"]}
            for k, res in results.items()
        },
        "regression_metrics": {
            "rmse": float(rmse),
            "r2": float(r2)
        }
    }
    
    bundle_path = os.path.join(output_dir, "rainfall_model_bundle.joblib")
    joblib.dump(model_bundle, bundle_path)
    print(f"Saved complete model bundle to {bundle_path}")
    
    # Save metrics JSON summary
    metrics_summary_path = os.path.join(output_dir, "metrics_summary.json")
    with open(metrics_summary_path, "w") as f:
        json.dump({
            "best_model": best_model_name,
            "classifiers": model_bundle["metrics"],
            "regressor": model_bundle["regression_metrics"],
            "top_features": list(zip(top_features, [float(x) for x in top_importances]))
        }, f, indent=4)
        
    print(f"Metrics saved to {metrics_summary_path}")
    print("=" * 60)
    print("TRAINING PIPELINE COMPLETE")
    print("=" * 60)
    
    return model_bundle


if __name__ == "__main__":
    train_and_evaluate()

import os
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")


# -------------------------------------------------
# Config
# -------------------------------------------------
DATA_PATH = "baby-weights-dataset.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

ID_COLS = ["ID"]
MAIN_TARGETS = ["BWEIGHT", "PRETERM", "WEEKS"]
APP_INPUT_COLS = [
    "SEX",
    "MARITAL",
    "FAGE",
    "GAINED",
    "VISITS",
    "MAGE",
    "FEDUC",
    "MEDUC",
    "TOTALP",
    "BDEAD",
    "TERMS",
    "LOUTCOME",
    "RACEMOM",
    "RACEDAD",
    "HISPMOM",
    "HISPDAD",
    "CIGNUM",
    "DRINKNUM",
    "ANEMIA",
    "CARDIAC",
    "ACLUNG",
    "DIABETES",
    "HERPES",
    "HYDRAM",
    "HEMOGLOB",
    "HYPERCH",
    "HYPERPR",
    "ECLAMP",
    "CERVIX",
    "PINFANT",
    "RENAL",
    "RHSEN",
    "UTERINE",
]


# -------------------------------------------------
# Helpers
# -------------------------------------------------
def build_preprocessor(X: pd.DataFrame):
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def evaluate_classifier(name, model, X_test, y_test):
    y_pred = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    # ROC-AUC if probabilities are available
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob))

    print(f"\n{name} Results")
    print("-" * 40)
    for k, v in metrics.items():
        if k != "model":
            print(f"{k.upper():10s}: {v:.4f}")

    return metrics


def evaluate_regressor(name, model, X_test, y_test):
    preds = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    metrics = {
        "model": name,
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }

    print(f"\n{name} Results")
    print("-" * 40)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    return metrics


def save_json(obj, path: Path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


# -------------------------------------------------
# Load data
# -------------------------------------------------
print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print("Original shape:", df.shape)

# Drop ID columns if present
drop_existing = [c for c in ID_COLS if c in df.columns]
if drop_existing:
    df = df.drop(columns=drop_existing)

print("Shape after dropping ID columns:", df.shape)


# =================================================
# PART 1: PRETERM CLASSIFICATION
# =================================================
print("\n" + "=" * 60)
print("TRAINING PRETERM CLASSIFICATION MODELS")
print("=" * 60)

# Target = PRETERM
X_cls = df[APP_INPUT_COLS].copy()
y_cls = df["PRETERM"].copy()

# Clean target
cls_data = X_cls.copy()
cls_data["PRETERM"] = y_cls
cls_data = cls_data.dropna(subset=["PRETERM"])
X_cls = cls_data.drop(columns=["PRETERM"])
y_cls = cls_data["PRETERM"].astype(int)

preprocessor_cls = build_preprocessor(X_cls)

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls,
    y_cls,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_cls,
)

# XGBoost Classifier
xgb_cls = Pipeline(
    steps=[
        ("preprocessor", preprocessor_cls),
        (
            "classifier",
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                min_child_weight=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=(y_train_cls == 0).sum() / max((y_train_cls == 1).sum(), 1),
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining XGBoost Preterm Classifier...")
xgb_cls.fit(X_train_cls, y_train_cls)
xgb_cls_metrics = evaluate_classifier(
    "XGBoost Preterm Classifier", xgb_cls, X_test_cls, y_test_cls
)

xgb_cls_path = MODEL_DIR / "xgboost_preterm_classifier.pkl"
joblib.dump(xgb_cls, xgb_cls_path)
print(f"Saved: {xgb_cls_path}")

# Random Forest Classifier
rf_cls = Pipeline(
    steps=[
        ("preprocessor", preprocessor_cls),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining RandomForest Preterm Classifier...")
rf_cls.fit(X_train_cls, y_train_cls)
rf_cls_metrics = evaluate_classifier(
    "RandomForest Preterm Classifier", rf_cls, X_test_cls, y_test_cls
)

rf_cls_path = MODEL_DIR / "randomforest_preterm_classifier.pkl"
joblib.dump(rf_cls, rf_cls_path)
print(f"Saved: {rf_cls_path}")

classification_metrics = [xgb_cls_metrics, rf_cls_metrics]
save_json(classification_metrics, MODEL_DIR / "preterm_metrics.json")


# =================================================
# PART 2: GESTATIONAL WEEKS REGRESSION
# =================================================
print("\n" + "=" * 60)
print("TRAINING GESTATIONAL WEEKS REGRESSION MODELS")
print("=" * 60)

# Target = WEEKS
X_reg = df[APP_INPUT_COLS].copy()
y_reg = df["WEEKS"].copy()

reg_data = X_reg.copy()
reg_data["WEEKS"] = y_reg
reg_data = reg_data.dropna(subset=["WEEKS"])
X_reg = reg_data.drop(columns=["WEEKS"])
y_reg = reg_data["WEEKS"]

preprocessor_reg = build_preprocessor(X_reg)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

# XGBoost Regressor
xgb_reg = Pipeline(
    steps=[
        ("preprocessor", preprocessor_reg),
        (
            "regressor",
            XGBRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                min_child_weight=3,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=RANDOM_STATE,
                objective="reg:squarederror",
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining XGBoost Gestational Weeks Regressor...")
xgb_reg.fit(X_train_reg, y_train_reg)
xgb_reg_metrics = evaluate_regressor(
    "XGBoost Gestational Weeks Regressor", xgb_reg, X_test_reg, y_test_reg
)

xgb_reg_path = MODEL_DIR / "xgboost_gestational_weeks_regressor.pkl"
joblib.dump(xgb_reg, xgb_reg_path)
print(f"Saved: {xgb_reg_path}")

# Random Forest Regressor
rf_reg = Pipeline(
    steps=[
        ("preprocessor", preprocessor_reg),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining RandomForest Gestational Weeks Regressor...")
rf_reg.fit(X_train_reg, y_train_reg)
rf_reg_metrics = evaluate_regressor(
    "RandomForest Gestational Weeks Regressor", rf_reg, X_test_reg, y_test_reg
)

rf_reg_path = MODEL_DIR / "randomforest_gestational_weeks_regressor.pkl"
joblib.dump(rf_reg, rf_reg_path)
print(f"Saved: {rf_reg_path}")

regression_metrics = [xgb_reg_metrics, rf_reg_metrics]

# Extra Trees regressor performed best on full-pipeline RMSE during tuning.
extra_reg = Pipeline(
    steps=[
        ("preprocessor", preprocessor_reg),
        (
            "regressor",
            ExtraTreesRegressor(
                n_estimators=180,
                max_depth=18,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    ]
)

print("\nTraining ExtraTrees Gestational Weeks Regressor...")
extra_reg.fit(X_train_reg, y_train_reg)
extra_reg_metrics = evaluate_regressor(
    "ExtraTrees Gestational Weeks Regressor", extra_reg, X_test_reg, y_test_reg
)

extra_reg_path = MODEL_DIR / "extra_trees_gestational_weeks_regressor.pkl"
joblib.dump(extra_reg, extra_reg_path)
print(f"Saved: {extra_reg_path}")

regression_metrics.append(extra_reg_metrics)
save_json(regression_metrics, MODEL_DIR / "gestational_weeks_metrics.json")


# =================================================
# PART 3: MODEL REGISTRY FOR DJANGO
# =================================================
print("\n" + "=" * 60)
print("SAVING MODEL REGISTRY")
print("=" * 60)

model_registry = {
    "birth_weight_models": {
        "xgboost_ensemble": {
            "name": "Tuned XGBoost Birth Weight Ensemble",
            "files": [
                "models/xgboost_birth_weight_model.pkl",
                "models/xgboost_birth_weight_with_weeks_model.pkl",
                "models/extra_trees_gestational_weeks_regressor.pkl",
            ],
            "target": "BWEIGHT",
            "type": "ensemble",
        },
        "xgboost_direct": {
            "name": "Direct XGBoost Birth Weight Regressor",
            "file": "models/xgboost_birth_weight_model.pkl",
            "target": "BWEIGHT",
            "type": "regression",
        },
    },
    "delivery_models": {
        "preterm_xgboost": {
            "name": "XGBoost Preterm Classifier",
            "file": "models/xgboost_preterm_classifier.pkl",
            "target": "PRETERM",
            "type": "classification",
        },
        "preterm_rf": {
            "name": "RandomForest Preterm Classifier",
            "file": "models/randomforest_preterm_classifier.pkl",
            "target": "PRETERM",
            "type": "classification",
        },
        "weeks_xgboost": {
            "name": "XGBoost Gestational Weeks Regressor",
            "file": "models/xgboost_gestational_weeks_regressor.pkl",
            "target": "WEEKS",
            "type": "regression",
        },
        "weeks_rf": {
            "name": "RandomForest Gestational Weeks Regressor",
            "file": "models/randomforest_gestational_weeks_regressor.pkl",
            "target": "WEEKS",
            "type": "regression",
        },
        "weeks_extra": {
            "name": "ExtraTrees Gestational Weeks Regressor",
            "file": "models/extra_trees_gestational_weeks_regressor.pkl",
            "target": "WEEKS",
            "type": "regression",
        },
    },
}

save_json(model_registry, MODEL_DIR / "model_registry.json")
print("Saved: models/model_registry.json")

print("\nAll done.")

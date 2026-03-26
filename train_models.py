import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


DATA_PATH = "baby-weights-dataset.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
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


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )


def evaluate_regression(y_true, predictions):
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    mae = mean_absolute_error(y_true, predictions)
    r2 = r2_score(y_true, predictions)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def build_xgb_regressor(
    *,
    n_estimators: int,
    learning_rate: float,
    max_depth: int,
    min_child_weight: int,
    subsample: float,
    colsample_bytree: float,
    reg_alpha: float = 0.0,
    reg_lambda: float = 1.0,
):
    return XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        random_state=RANDOM_STATE,
        objective="reg:squarederror",
        n_jobs=1,
    )


print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Original shape: {df.shape}")

if "ID" in df.columns:
    df = df.drop(columns=["ID"])

df = df[APP_INPUT_COLS + ["WEEKS", "BWEIGHT"]].dropna(subset=["WEEKS", "BWEIGHT"])
print(f"Shape after cleanup: {df.shape}")

train_df, test_df = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
print(f"Train shape: {train_df.shape}")
print(f"Test shape : {test_df.shape}")


# -----------------------------
# Delivery weeks model for realistic pipeline evaluation
# -----------------------------
weeks_features = APP_INPUT_COLS
X_train_weeks = train_df[weeks_features]
y_train_weeks = train_df["WEEKS"]
X_test_weeks = test_df[weeks_features]
y_test_weeks = test_df["WEEKS"]

weeks_preprocessor = build_preprocessor(X_train_weeks)
weeks_model = Pipeline(
    steps=[
        ("preprocessor", weeks_preprocessor),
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

print("\nTraining delivery-weeks support model for pipeline evaluation...")
weeks_model.fit(X_train_weeks, y_train_weeks)
predicted_weeks_test = weeks_model.predict(X_test_weeks)
weeks_metrics = evaluate_regression(y_test_weeks, predicted_weeks_test)
print("Weeks support metrics:", weeks_metrics)


# -----------------------------
# Model 1: Direct birth-weight model from app inputs
# -----------------------------
direct_features = APP_INPUT_COLS
X_train_direct = train_df[direct_features]
y_train_direct = train_df["BWEIGHT"]
X_test_direct = test_df[direct_features]
y_test_direct = test_df["BWEIGHT"]

direct_preprocessor = build_preprocessor(X_train_direct)
direct_model = Pipeline(
    steps=[
        ("preprocessor", direct_preprocessor),
        (
            "regressor",
            build_xgb_regressor(
                n_estimators=450,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
            ),
        ),
    ]
)

print("\nTraining direct birth-weight model...")
direct_model.fit(X_train_direct, y_train_direct)
direct_predictions = direct_model.predict(X_test_direct)
direct_metrics = evaluate_regression(y_test_direct, direct_predictions)
print("Direct birth-weight metrics:", direct_metrics)

direct_model_path = MODEL_DIR / "xgboost_birth_weight_model.pkl"
joblib.dump(direct_model, direct_model_path)
print(f"Saved: {direct_model_path}")


# -----------------------------
# Model 2: Context-aware birth-weight model with final weeks
# -----------------------------
context_features = APP_INPUT_COLS + ["WEEKS"]
X_train_context = train_df[context_features]
y_train_context = train_df["BWEIGHT"]
X_test_context_actual = test_df[context_features]

context_preprocessor = build_preprocessor(X_train_context)
context_model = Pipeline(
    steps=[
        ("preprocessor", context_preprocessor),
        (
            "regressor",
            build_xgb_regressor(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=4,
                min_child_weight=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
            ),
        ),
    ]
)

print("\nTraining context-aware birth-weight model...")
context_model.fit(X_train_context, y_train_context)

context_predictions_actual = context_model.predict(X_test_context_actual)
context_metrics_actual = evaluate_regression(y_test_direct, context_predictions_actual)
print("Context-aware birth-weight metrics with actual weeks:", context_metrics_actual)

X_test_context_predicted = test_df[APP_INPUT_COLS].copy()
X_test_context_predicted["WEEKS"] = predicted_weeks_test
context_predictions_pipeline = context_model.predict(X_test_context_predicted)
context_metrics_pipeline = evaluate_regression(y_test_direct, context_predictions_pipeline)
print("Context-aware birth-weight metrics with predicted weeks:", context_metrics_pipeline)

context_model_path = MODEL_DIR / "xgboost_birth_weight_with_weeks_model.pkl"
joblib.dump(context_model, context_model_path)
print(f"Saved: {context_model_path}")


# -----------------------------
# Final ensemble used by the app
# -----------------------------
ensemble_predictions = (direct_predictions + context_predictions_pipeline) / 2
ensemble_metrics = evaluate_regression(y_test_direct, ensemble_predictions)
print("\nFinal ensemble birth-weight metrics:", ensemble_metrics)

all_metrics = {
    "weeks_support_model": weeks_metrics,
    "direct_birth_weight_model": direct_metrics,
    "context_birth_weight_model_actual_weeks": context_metrics_actual,
    "context_birth_weight_model_predicted_weeks": context_metrics_pipeline,
    "ensemble_birth_weight_model": ensemble_metrics,
    "recommended_runtime_model": "xgboost_ensemble",
}

metrics_path = MODEL_DIR / "metrics.json"
with open(metrics_path, "w") as f:
    json.dump(all_metrics, f, indent=4)

print(f"\nSaved metrics to: {metrics_path}")

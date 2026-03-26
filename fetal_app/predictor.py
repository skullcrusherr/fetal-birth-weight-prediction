from pathlib import Path
from datetime import timedelta
import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

birth_weight_models = {
    "xgboost": joblib.load(MODEL_DIR / "xgboost_birth_weight_model.pkl"),
    "cosine_knn": joblib.load(MODEL_DIR / "cosine_knn_birth_weight_model.pkl"),
}

weeks_model = joblib.load(MODEL_DIR / "xgboost_gestational_weeks_regressor.pkl")


def predict_birth_weight(
    input_data: dict,
    model_choice: str = "xgboost",
    predicted_final_weeks: float | None = None,
) -> float:
    model = birth_weight_models[model_choice]

    features = input_data.copy()

    # If we already predicted final gestational age, feed it into the birth-weight model
    if predicted_final_weeks is not None:
        features["WEEKS"] = predicted_final_weeks

    df = pd.DataFrame([features])
    prediction = model.predict(df)[0]
    return round(float(prediction), 2)


def predict_delivery_weeks(input_data: dict) -> float:
    cleaned_input = input_data.copy()
    cleaned_input.pop("WEEKS", None)
    cleaned_input.pop("PRETERM", None)
    cleaned_input.pop("BWEIGHT", None)

    df = pd.DataFrame([cleaned_input])
    prediction = weeks_model.predict(df)[0]
    return round(float(prediction), 2)


def estimate_delivery_date(current_date, current_gestational_week: float, predicted_final_weeks: float):
    remaining_weeks = max(0, predicted_final_weeks - current_gestational_week)
    predicted_date = current_date + timedelta(days=round(remaining_weeks * 7))
    earliest_date = predicted_date - timedelta(days=7)
    latest_date = predicted_date + timedelta(days=7)

    return {
        "remaining_weeks": round(remaining_weeks, 2),
        "predicted_date": predicted_date,
        "earliest_date": earliest_date,
        "latest_date": latest_date,
    }
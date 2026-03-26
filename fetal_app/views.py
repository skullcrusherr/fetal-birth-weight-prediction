from django.shortcuts import render
from .forms import PredictionForm
from .predictor import predict_birth_weight, predict_delivery_weeks, estimate_delivery_date, birth_weight_models
from .models import PredictionRecord
from django.shortcuts import render, get_object_or_404, redirect
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

MODEL_DISPLAY_NAMES = {
    "xgboost": "XGBoost Regressor",
    "cosine_knn": "Semantic KNN (Cosine Similarity)",
}


def classify_birth_weight(lb: float) -> str:
    if lb < 5.5:
        return "Low birth weight range"
    elif lb <= 8.8:
        return "Typical birth weight range"
    return "Higher birth weight range"


def classify_gestation(weeks: float) -> str:
    if weeks < 37:
        return "Preterm range"
    elif weeks <= 41:
        return "Term range"
    return "Post-term range"


@csrf_exempt
def home(request):
    result = None

    def resolve_input_value(feature_name, feature_dict):
        if feature_name in feature_dict:
            return feature_dict[feature_name]

        # Remove pipeline/category prefixes from feature output names
        raw_name = feature_name
        if raw_name.startswith("num__"):
            raw_name = raw_name[len("num__"):]
        elif raw_name.startswith("cat__"):
            raw_name = raw_name[len("cat__"):]
        elif raw_name.startswith("num_"):
            raw_name = raw_name[len("num_"):]
        elif raw_name.startswith("cat_"):
            raw_name = raw_name[len("cat_"):]

        # Keep uppercase/lowercase mapping fallback
        checks = [raw_name, raw_name.upper(), raw_name.lower()]
        for key in checks:
            if key in feature_dict:
                return feature_dict[key]

        return None

    if request.method == "POST":

        form = PredictionForm(request.POST)
        if form.is_valid():
            data = form.cleaned_data.copy()

            model_choice = data.pop("model_choice")
            model_choice_map = {
                "xgboost_ensemble": "xgboost",
                "xgboost_direct": "xgboost",
            }
            model_choice = model_choice_map.get(model_choice, model_choice)
            current_date = data.pop("current_date")
            current_gestational_week = data.pop("current_gestational_week")

            shared_input = data.copy()

            # 1) Predict final gestational age first
            predicted_final_weeks = predict_delivery_weeks(shared_input)

            # 2) Use predicted weeks as an input to birth-weight prediction
            predicted_birth_weight_lb = predict_birth_weight(
                shared_input,
                model_choice=model_choice,
                predicted_final_weeks=predicted_final_weeks,
            )

            # SHAP explanations
            try:
                import shap
                model = birth_weight_models[model_choice]

                features = shared_input.copy()
                if predicted_final_weeks is not None:
                    features["WEEKS"] = predicted_final_weeks
                df = pd.DataFrame([features])

                shap_explanations = None

                # If pipeline with preprocessor + regressor, use the regressor explainer
                if isinstance(model, Pipeline) and 'preprocessor' in model.named_steps and 'regressor' in model.named_steps:
                    preprocessor = model.named_steps['preprocessor']
                    regressor = model.named_steps['regressor']

                    X_prep = preprocessor.transform(df)

                    if isinstance(regressor, XGBRegressor):
                        explainer = shap.TreeExplainer(regressor)
                        shap_values = explainer(X_prep)
                        shap_array = shap_values.values[0]
                        feature_names = preprocessor.get_feature_names_out()
                        feature_importance = dict(zip(feature_names, shap_array))
                        top_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                        shap_explanations = [{"feature": k, "shap": float(v), "input": resolve_input_value(k, features)} for k, v in top_features]
                    else:
                        # Fallback for non-tree regressors (KNN etc.) using generic SHAP explainer on pipeline
                        explainer = shap.Explainer(model.predict, df)
                        shap_values = explainer(df)
                        shap_array = shap_values.values[0]
                        feature_importance = dict(zip(df.columns, shap_array))
                        top_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

                        shap_explanations = [{"feature": k, "shap": float(v), "input": resolve_input_value(k, features)} for k, v in top_features]

                else:
                    # Last fallback: model has no preprocessor/resistor pipeline structure
                    if callable(getattr(model, 'predict', None)):
                        explainer = shap.Explainer(model.predict, df)
                    else:
                        explainer = shap.Explainer(model, df)
                    shap_values = explainer(df)
                    shap_array = shap_values.values[0]
                    feature_importance = dict(zip(df.columns, shap_array))
                    top_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
                    shap_explanations = [{"feature": k, "shap": float(v), "input": features[k]} for k, v in top_features]

            except Exception as e:
                print(f"SHAP error: {e}")
                shap_explanations = None

            predicted_birth_weight_kg = round(predicted_birth_weight_lb * 0.453592, 2)
            predicted_birth_weight_g = round(predicted_birth_weight_lb * 453.592)

            delivery_info = estimate_delivery_date(
                current_date=current_date,
                current_gestational_week=current_gestational_week,
                predicted_final_weeks=predicted_final_weeks
            )

            birth_weight_interpretation = classify_birth_weight(predicted_birth_weight_lb)
            gestation_interpretation = classify_gestation(predicted_final_weeks)

            PredictionRecord.objects.create(
                model_used=MODEL_DISPLAY_NAMES.get(model_choice, model_choice),

                current_date=current_date,
                current_gestational_week=current_gestational_week,

                sex=int(data["SEX"]),
                marital=int(data["MARITAL"]),
                father_age=int(data["FAGE"]),
                mother_age=int(data["MAGE"]),
                father_education=float(data["FEDUC"]),
                mother_education=int(data["MEDUC"]),

                gained=float(data["GAINED"]),
                visits=int(data["VISITS"]),
                total_pregnancies=int(data["TOTALP"]),
                previous_infant_deaths=int(data["BDEAD"]),
                previous_term_births=int(data["TERMS"]),
                previous_pregnancy_losses=int(data["LOUTCOME"]),

                mother_race=int(data["RACEMOM"]),
                father_race=int(data["RACEDAD"]),
                mother_hispanic_origin=data["HISPMOM"],
                father_hispanic_origin=data["HISPDAD"],

                cigarettes_per_day=float(data["CIGNUM"]),
                drinks_per_week=int(data["DRINKNUM"]),

                anemia=int(data["ANEMIA"]),
                cardiac=int(data["CARDIAC"]),
                aclung=int(data["ACLUNG"]),
                diabetes=int(data["DIABETES"]),
                herpes=int(data["HERPES"]),
                hydram=float(data["HYDRAM"]),
                hemoglob=int(data["HEMOGLOB"]),
                hyperch=int(data["HYPERCH"]),
                hyperpr=int(data["HYPERPR"]),
                eclamp=int(data["ECLAMP"]),
                cervix=int(data["CERVIX"]),
                pinfant=int(data["PINFANT"]),
                renal=int(data["RENAL"]),
                rhsen=int(data["RHSEN"]),
                uterine=int(data["UTERINE"]),

                predicted_birth_weight_lb=predicted_birth_weight_lb,
                predicted_birth_weight_kg=predicted_birth_weight_kg,
                predicted_birth_weight_g=predicted_birth_weight_g,

                predicted_final_weeks=predicted_final_weeks,
                remaining_weeks=delivery_info["remaining_weeks"],

                estimated_delivery_date=delivery_info["predicted_date"],
                earliest_delivery_date=delivery_info["earliest_date"],
                latest_delivery_date=delivery_info["latest_date"],

                birth_weight_interpretation=birth_weight_interpretation,
                gestation_interpretation=gestation_interpretation,
                shap_values=shap_explanations,
            )

            result = {
                "selected_model": MODEL_DISPLAY_NAMES.get(model_choice, model_choice),
                "predicted_birth_weight_lb": predicted_birth_weight_lb,
                "predicted_birth_weight_kg": predicted_birth_weight_kg,
                "predicted_birth_weight_g": predicted_birth_weight_g,
                "birth_weight_interpretation": birth_weight_interpretation,
                "predicted_final_weeks": predicted_final_weeks,
                "gestation_interpretation": gestation_interpretation,
                "remaining_weeks": delivery_info["remaining_weeks"],
                "predicted_date": delivery_info["predicted_date"],
                "earliest_date": delivery_info["earliest_date"],
                "latest_date": delivery_info["latest_date"],
                "shap_values": shap_explanations,
            }
    else:
        form = PredictionForm()

    return render(request, "fetal_app/index.html", {"form": form, "result": result})


def history(request):
    records = PredictionRecord.objects.order_by("-created_at")[:50]
    return render(request, "fetal_app/history.html", {"records": records})

def record_detail(request, record_id):
    record = get_object_or_404(PredictionRecord, id=record_id)
    return render(request, "fetal_app/record_detail.html", {"record": record})


def delete_record(request, record_id):
    record = get_object_or_404(PredictionRecord, id=record_id)

    if request.method == "POST":
        record.delete()
        return redirect("history")

    return render(request, "fetal_app/delete_confirm.html", {"record": record})
    
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth import login
from django.shortcuts import redirect


def signup(request):
    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect("home")
    else:
        form = UserCreationForm()

    return render(request, "fetal_app/signup.html", {"form": form})
from django import forms


SEX_CHOICES = [
    (1, "Male"),
    (2, "Female"),
]

MARITAL_CHOICES = [
    (1, "Married"),
    (2, "Unmarried"),
]

YES_NO_CHOICES = [
    (0, "No"),
    (1, "Yes"),
]

HISP_CHOICES = [
    ("N", "Not Hispanic"),
    ("Y", "Hispanic"),
    ("U", "Unknown"),
]


def int_choice_field(choices, **kwargs):
    return forms.TypedChoiceField(choices=choices, coerce=int, **kwargs)


class PredictionForm(forms.Form):
    model_choice = forms.ChoiceField(
        choices=[
            ("xgboost_ensemble", "Tuned XGBoost Ensemble (Recommended)"),
            ("xgboost_direct", "Direct XGBoost"),
        ]
    )

    current_date = forms.DateField(widget=forms.DateInput(attrs={"type": "date"}))
    current_gestational_week = forms.FloatField(
        min_value=0,
        max_value=45,
        help_text="Enter the current pregnancy week, not the expected delivery week.",
    )

    SEX = int_choice_field(SEX_CHOICES)
    MARITAL = int_choice_field(MARITAL_CHOICES)
    FAGE = forms.IntegerField(min_value=10, max_value=80)
    GAINED = forms.FloatField(min_value=0, max_value=100)
    VISITS = forms.IntegerField(min_value=0, max_value=50)
    MAGE = forms.IntegerField(min_value=10, max_value=80)
    FEDUC = forms.FloatField(min_value=0, max_value=20)
    MEDUC = forms.IntegerField(min_value=0, max_value=20)
    TOTALP = forms.IntegerField(min_value=0, max_value=30)
    BDEAD = forms.IntegerField(min_value=0, max_value=20)
    TERMS = forms.IntegerField(min_value=0, max_value=20)
    LOUTCOME = forms.IntegerField(min_value=0, max_value=20)
    RACEMOM = forms.IntegerField(min_value=1, max_value=20)
    RACEDAD = forms.IntegerField(min_value=1, max_value=20)
    HISPMOM = forms.ChoiceField(choices=HISP_CHOICES)
    HISPDAD = forms.ChoiceField(choices=HISP_CHOICES)
    CIGNUM = forms.FloatField(min_value=0, max_value=100)
    DRINKNUM = forms.IntegerField(min_value=0, max_value=50)

    ANEMIA = int_choice_field(YES_NO_CHOICES)
    CARDIAC = int_choice_field(YES_NO_CHOICES)
    ACLUNG = int_choice_field(YES_NO_CHOICES)
    DIABETES = int_choice_field(YES_NO_CHOICES)
    HERPES = int_choice_field(YES_NO_CHOICES)
    HYDRAM = forms.FloatField(min_value=0, max_value=10)
    HEMOGLOB = int_choice_field(YES_NO_CHOICES)
    HYPERCH = int_choice_field(YES_NO_CHOICES)
    HYPERPR = int_choice_field(YES_NO_CHOICES)
    ECLAMP = int_choice_field(YES_NO_CHOICES)
    CERVIX = int_choice_field(YES_NO_CHOICES)
    PINFANT = int_choice_field(YES_NO_CHOICES)
    RENAL = int_choice_field(YES_NO_CHOICES)
    RHSEN = int_choice_field(YES_NO_CHOICES)
    UTERINE = int_choice_field(YES_NO_CHOICES)

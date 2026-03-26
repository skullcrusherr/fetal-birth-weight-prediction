from django.db import models


class PredictionRecord(models.Model):
    model_used = models.CharField(max_length=100)

    current_date = models.DateField()
    current_gestational_week = models.FloatField()

    sex = models.IntegerField()
    marital = models.IntegerField()
    father_age = models.IntegerField()
    mother_age = models.IntegerField()
    father_education = models.FloatField()
    mother_education = models.IntegerField()

    gained = models.FloatField()
    visits = models.IntegerField()
    total_pregnancies = models.IntegerField()
    previous_infant_deaths = models.IntegerField()
    previous_term_births = models.IntegerField()
    previous_pregnancy_losses = models.IntegerField()

    mother_race = models.IntegerField()
    father_race = models.IntegerField()
    mother_hispanic_origin = models.CharField(max_length=10)
    father_hispanic_origin = models.CharField(max_length=10)

    cigarettes_per_day = models.FloatField()
    drinks_per_week = models.IntegerField()

    anemia = models.IntegerField()
    cardiac = models.IntegerField()
    aclung = models.IntegerField()
    diabetes = models.IntegerField()
    herpes = models.IntegerField()
    hydram = models.FloatField()
    hemoglob = models.IntegerField()
    hyperch = models.IntegerField()
    hyperpr = models.IntegerField()
    eclamp = models.IntegerField()
    cervix = models.IntegerField()
    pinfant = models.IntegerField()
    renal = models.IntegerField()
    rhsen = models.IntegerField()
    uterine = models.IntegerField()

    predicted_birth_weight_lb = models.FloatField()
    predicted_birth_weight_kg = models.FloatField()
    predicted_birth_weight_g = models.FloatField()

    predicted_final_weeks = models.FloatField()
    remaining_weeks = models.FloatField()

    estimated_delivery_date = models.DateField()
    earliest_delivery_date = models.DateField()
    latest_delivery_date = models.DateField()

    birth_weight_interpretation = models.CharField(max_length=100)
    gestation_interpretation = models.CharField(max_length=100)
    shap_values = models.JSONField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.model_used} - {self.created_at:%Y-%m-%d %H:%M}"
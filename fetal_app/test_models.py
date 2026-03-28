from django.test import TestCase
from fetal_app.models import PredictionRecord
from datetime import date


class PredictionRecordTestCase(TestCase):
    def setUp(self):
        self.prediction_data = {
            'model_used': 'XGBoost Regressor',
            'current_date': date.today(),
            'current_gestational_week': 30.0,
            'sex': 1,
            'marital': 1,
            'father_age': 30,
            'mother_age': 28,
            'father_education': 12.0,
            'mother_education': 14,
            'gained': 20.0,
            'visits': 10,
            'total_pregnancies': 1,
            'previous_infant_deaths': 0,
            'previous_term_births': 0,
            'previous_pregnancy_losses': 0,
            'mother_race': 1,
            'father_race': 1,
            'mother_hispanic_origin': 'N',
            'father_hispanic_origin': 'N',
            'cigarettes_per_day': 0.0,
            'drinks_per_week': 0,
            'anemia': 0,
            'cardiac': 0,
            'aclung': 0,
            'diabetes': 0,
            'herpes': 0,
            'hydram': 0.0,
            'hemoglob': 0,
            'hyperch': 0,
            'hyperpr': 0,
            'eclamp': 0,
            'cervix': 0,
            'pinfant': 0,
            'renal': 0,
            'rhsen': 0,
            'uterine': 0,
            'predicted_birth_weight_lb': 7.5,
            'predicted_birth_weight_kg': 3.4,
            'predicted_birth_weight_g': 3400.0,
            'predicted_final_weeks': 40.0,
            'remaining_weeks': 10.0,
            'estimated_delivery_date': date.today(),
            'earliest_delivery_date': date.today(),
            'latest_delivery_date': date.today(),
            'birth_weight_interpretation': 'Typical birth weight range',
            'gestation_interpretation': 'Term range',
            'shap_values': None,
        }

    def test_create_prediction_record(self):
        record = PredictionRecord.objects.create(**self.prediction_data)
        self.assertEqual(record.model_used, 'XGBoost Regressor')
        self.assertEqual(record.predicted_birth_weight_lb, 7.5)
        self.assertIsInstance(record, PredictionRecord)

    def test_prediction_record_str(self):
        record = PredictionRecord.objects.create(**self.prediction_data)
        self.assertIn('XGBoost Regressor', str(record))

    def test_prediction_record_fields(self):
        record = PredictionRecord.objects.create(**self.prediction_data)
        self.assertEqual(record.sex, 1)
        self.assertEqual(record.mother_age, 28)
        self.assertEqual(record.predicted_birth_weight_kg, 3.4)

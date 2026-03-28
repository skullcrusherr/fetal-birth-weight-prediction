from django.test import TestCase
from fetal_app.predictor import predict_birth_weight, predict_delivery_weeks, estimate_delivery_date
from fetal_app.views import classify_birth_weight, classify_gestation
from datetime import date
from unittest.mock import patch, MagicMock


class PredictorTestCase(TestCase):
    def setUp(self):
        self.sample_input = {
            'SEX': 1,
            'MARITAL': 1,
            'FAGE': 30,
            'GAINED': 20.0,
            'VISITS': 10,
            'MAGE': 28,
            'FEDUC': 12.0,
            'MEDUC': 14,
            'TOTALP': 1,
            'BDEAD': 0,
            'TERMS': 0,
            'LOUTCOME': 0,
            'RACEMOM': 1,
            'RACEDAD': 1,
            'HISPMOM': 'N',
            'HISPDAD': 'N',
            'CIGNUM': 0.0,
            'DRINKNUM': 0,
            'ANEMIA': 0,
            'CARDIAC': 0,
            'ACLUNG': 0,
            'DIABETES': 0,
            'HERPES': 0,
            'HYDRAM': 0.0,
            'HEMOGLOB': 0,
            'HYPERCH': 0,
            'HYPERPR': 0,
            'ECLAMP': 0,
            'CERVIX': 0,
            'PINFANT': 0,
            'RENAL': 0,
            'RHSEN': 0,
            'UTERINE': 0,
        }

    @patch('fetal_app.predictor.birth_weight_models')
    def test_predict_birth_weight(self, mock_models):
        mock_model = MagicMock()
        mock_model.predict.return_value = [7.5]
        mock_models.__getitem__.return_value = mock_model

        result = predict_birth_weight(self.sample_input, model_choice='xgboost')
        self.assertEqual(result, 7.5)

    @patch('fetal_app.predictor.weeks_model')
    def test_predict_delivery_weeks(self, mock_weeks_model):
        mock_weeks_model.predict.return_value = [40.0]
        result = predict_delivery_weeks(self.sample_input)
        self.assertEqual(result, 40.0)

    def test_estimate_delivery_date(self):
        current_date = date(2023, 10, 1)
        current_week = 30.0
        predicted_weeks = 40.0
        result = estimate_delivery_date(current_date, current_week, predicted_weeks)
        self.assertEqual(result['remaining_weeks'], 10.0)
        self.assertIsInstance(result['predicted_date'], date)

    def test_classify_birth_weight(self):
        self.assertEqual(classify_birth_weight(5.0), "Low birth weight range")
        self.assertEqual(classify_birth_weight(7.0), "Typical birth weight range")
        self.assertEqual(classify_birth_weight(9.0), "Higher birth weight range")

    def test_classify_gestation(self):
        self.assertEqual(classify_gestation(36.0), "Preterm range")
        self.assertEqual(classify_gestation(39.0), "Term range")
        self.assertEqual(classify_gestation(42.0), "Post-term range")

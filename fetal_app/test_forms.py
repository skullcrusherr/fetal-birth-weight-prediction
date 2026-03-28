from django.test import TestCase
from fetal_app.forms import PredictionForm
from datetime import date


class PredictionFormTestCase(TestCase):
    def test_valid_form(self):
        data = {
            'model_choice': 'xgboost_ensemble',
            'current_date': '2023-10-01',
            'current_gestational_week': 30.0,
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
        form = PredictionForm(data=data)
        self.assertTrue(form.is_valid())

    def test_invalid_form_missing_required(self):
        data = {}  # Empty data
        form = PredictionForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn('model_choice', form.errors)
        self.assertIn('current_date', form.errors)

    def test_invalid_form_out_of_range(self):
        data = {
            'model_choice': 'xgboost_ensemble',
            'current_date': '2023-10-01',
            'current_gestational_week': 50.0,  # Out of range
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
        form = PredictionForm(data=data)
        self.assertFalse(form.is_valid())
        self.assertIn('current_gestational_week', form.errors)

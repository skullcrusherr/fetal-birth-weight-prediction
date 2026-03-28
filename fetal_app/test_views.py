from django.test import TestCase, Client
from django.urls import reverse
from fetal_app.models import PredictionRecord
from datetime import date


class ViewsTestCase(TestCase):
    def setUp(self):
        self.client = Client()
        self.sample_data = {
            'model_choice': 'xgboost_ensemble',
            'current_date': '2023-10-01',
            'current_gestational_week': '30',
            'SEX': '1',
            'MARITAL': '1',
            'FAGE': '30',
            'GAINED': '20',
            'VISITS': '10',
            'MAGE': '28',
            'FEDUC': '12',
            'MEDUC': '14',
            'TOTALP': '1',
            'BDEAD': '0',
            'TERMS': '0',
            'LOUTCOME': '0',
            'RACEMOM': '1',
            'RACEDAD': '1',
            'HISPMOM': 'N',
            'HISPDAD': 'N',
            'CIGNUM': '0',
            'DRINKNUM': '0',
            'ANEMIA': '0',
            'CARDIAC': '0',
            'ACLUNG': '0',
            'DIABETES': '0',
            'HERPES': '0',
            'HYDRAM': '0',
            'HEMOGLOB': '0',
            'HYPERCH': '0',
            'HYPERPR': '0',
            'ECLAMP': '0',
            'CERVIX': '0',
            'PINFANT': '0',
            'RENAL': '0',
            'RHSEN': '0',
            'UTERINE': '0',
        }

    def test_home_get(self):
        response = self.client.get(reverse('home'))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'fetal_app/index.html')

    def test_home_post_valid(self):
        with self.settings(DEBUG=True):  # To avoid SHAP errors in test
            response = self.client.post(reverse('home'), self.sample_data)
            self.assertEqual(response.status_code, 200)
            self.assertIn('result', response.context)
            # Check if a record was created
            self.assertTrue(PredictionRecord.objects.exists())

    def test_home_post_invalid(self):
        invalid_data = self.sample_data.copy()
        invalid_data['current_gestational_week'] = '50'  # Invalid
        response = self.client.post(reverse('home'), invalid_data)
        self.assertEqual(response.status_code, 200)
        self.assertIn('form', response.context)
        self.assertTrue(response.context['form'].errors)

    def test_history_view(self):
        # Create a record first
        PredictionRecord.objects.create(
            model_used='Test Model',
            current_date=date.today(),
            current_gestational_week=30.0,
            sex=1, marital=1, father_age=30, mother_age=28,
            father_education=12.0, mother_education=14,
            gained=20.0, visits=10, total_pregnancies=1,
            previous_infant_deaths=0, previous_term_births=0, previous_pregnancy_losses=0,
            mother_race=1, father_race=1, mother_hispanic_origin='N', father_hispanic_origin='N',
            cigarettes_per_day=0.0, drinks_per_week=0,
            anemia=0, cardiac=0, aclung=0, diabetes=0, herpes=0, hydram=0.0,
            hemoglob=0, hyperch=0, hyperpr=0, eclamp=0, cervix=0, pinfant=0,
            renal=0, rhsen=0, uterine=0,
            predicted_birth_weight_lb=7.5, predicted_birth_weight_kg=3.4, predicted_birth_weight_g=3400.0,
            predicted_final_weeks=40.0, remaining_weeks=10.0,
            estimated_delivery_date=date.today(), earliest_delivery_date=date.today(), latest_delivery_date=date.today(),
            birth_weight_interpretation='Typical', gestation_interpretation='Term', shap_values=None
        )
        response = self.client.get(reverse('history'))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'fetal_app/history.html')
        self.assertIn('records', response.context)

    def test_record_detail_view(self):
        record = PredictionRecord.objects.create(
            model_used='Test Model',
            current_date=date.today(),
            current_gestational_week=30.0,
            sex=1, marital=1, father_age=30, mother_age=28,
            father_education=12.0, mother_education=14,
            gained=20.0, visits=10, total_pregnancies=1,
            previous_infant_deaths=0, previous_term_births=0, previous_pregnancy_losses=0,
            mother_race=1, father_race=1, mother_hispanic_origin='N', father_hispanic_origin='N',
            cigarettes_per_day=0.0, drinks_per_week=0,
            anemia=0, cardiac=0, aclung=0, diabetes=0, herpes=0, hydram=0.0,
            hemoglob=0, hyperch=0, hyperpr=0, eclamp=0, cervix=0, pinfant=0,
            renal=0, rhsen=0, uterine=0,
            predicted_birth_weight_lb=7.5, predicted_birth_weight_kg=3.4, predicted_birth_weight_g=3400.0,
            predicted_final_weeks=40.0, remaining_weeks=10.0,
            estimated_delivery_date=date.today(), earliest_delivery_date=date.today(), latest_delivery_date=date.today(),
            birth_weight_interpretation='Typical', gestation_interpretation='Term', shap_values=None
        )
        response = self.client.get(reverse('record_detail', args=[record.id]))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'fetal_app/record_detail.html')
        self.assertEqual(response.context['record'], record)

    def test_delete_record_get(self):
        record = PredictionRecord.objects.create(
            model_used='Test Model',
            current_date=date.today(),
            current_gestational_week=30.0,
            sex=1, marital=1, father_age=30, mother_age=28,
            father_education=12.0, mother_education=14,
            gained=20.0, visits=10, total_pregnancies=1,
            previous_infant_deaths=0, previous_term_births=0, previous_pregnancy_losses=0,
            mother_race=1, father_race=1, mother_hispanic_origin='N', father_hispanic_origin='N',
            cigarettes_per_day=0.0, drinks_per_week=0,
            anemia=0, cardiac=0, aclung=0, diabetes=0, herpes=0, hydram=0.0,
            hemoglob=0, hyperch=0, hyperpr=0, eclamp=0, cervix=0, pinfant=0,
            renal=0, rhsen=0, uterine=0,
            predicted_birth_weight_lb=7.5, predicted_birth_weight_kg=3.4, predicted_birth_weight_g=3400.0,
            predicted_final_weeks=40.0, remaining_weeks=10.0,
            estimated_delivery_date=date.today(), earliest_delivery_date=date.today(), latest_delivery_date=date.today(),
            birth_weight_interpretation='Typical', gestation_interpretation='Term', shap_values=None
        )
        response = self.client.get(reverse('delete_record', args=[record.id]))
        self.assertEqual(response.status_code, 200)
        self.assertTemplateUsed(response, 'fetal_app/delete_confirm.html')

    def test_delete_record_post(self):
        record = PredictionRecord.objects.create(
            model_used='Test Model',
            current_date=date.today(),
            current_gestational_week=30.0,
            sex=1, marital=1, father_age=30, mother_age=28,
            father_education=12.0, mother_education=14,
            gained=20.0, visits=10, total_pregnancies=1,
            previous_infant_deaths=0, previous_term_births=0, previous_pregnancy_losses=0,
            mother_race=1, father_race=1, mother_hispanic_origin='N', father_hispanic_origin='N',
            cigarettes_per_day=0.0, drinks_per_week=0,
            anemia=0, cardiac=0, aclung=0, diabetes=0, herpes=0, hydram=0.0,
            hemoglob=0, hyperch=0, hyperpr=0, eclamp=0, cervix=0, pinfant=0,
            renal=0, rhsen=0, uterine=0,
            predicted_birth_weight_lb=7.5, predicted_birth_weight_kg=3.4, predicted_birth_weight_g=3400.0,
            predicted_final_weeks=40.0, remaining_weeks=10.0,
            estimated_delivery_date=date.today(), earliest_delivery_date=date.today(), latest_delivery_date=date.today(),
            birth_weight_interpretation='Typical', gestation_interpretation='Term', shap_values=None
        )
        response = self.client.post(reverse('delete_record', args=[record.id]))
        self.assertEqual(response.status_code, 302)  # Redirect
        self.assertFalse(PredictionRecord.objects.filter(id=record.id).exists())

import urllib.request
import urllib.parse
import re

url = 'http://127.0.0.1:8000/'
data = {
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
    'UTERINE': '0'
}

encoded_data = urllib.parse.urlencode(data).encode('utf-8')
req = urllib.request.Request(url, data=encoded_data, method='POST')
with urllib.request.urlopen(req) as response:
    html = response.read().decode('utf-8')
    
    # Extract predicted birth weight in lb
    match = re.search(r'<p>(\d+\.\d+) lb</p>', html)
    if match:
        prediction = match.group(1)
        print(f"Predicted Birth Weight: {prediction} lb")
    else:
        print("Prediction not found")
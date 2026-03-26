import joblib
from pathlib import Path
MODEL_DIR = Path('models')
for name in ['xgboost_birth_weight_model.pkl', 'cosine_knn_birth_weight_model.pkl']:
    obj=joblib.load(MODEL_DIR/name)
    print('\nModel', name, type(obj))
    if hasattr(obj,'steps'):
        print('Pipeline steps:', obj.steps)
    if hasattr(obj,'named_steps'):
        print('named', obj.named_steps.keys())
    if hasattr(obj,'get_params'):
        print('params keys', [k for k in obj.get_params().keys() if 'model' in k.lower() or 'xgboost' in k.lower()][:20])
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.base import BaseEstimator
        if isinstance(obj, Pipeline):
            print('Pipeline components', obj.named_steps)
            for step_name, step in obj.named_steps.items():
                print(' step', step_name, type(step))
    except Exception as e:
        print('exception', e)

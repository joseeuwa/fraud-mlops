import json
from fastapi.testclient import TestClient
from src.api import app
from src.common import ARTIFACTS,FEATURES

def example(name='legitimate'):
    return json.loads((ARTIFACTS/f'example_{name}.json').read_text())
def test_health():
    with TestClient(app) as client:
        r=client.get('/health');assert r.status_code==200 and r.json()['status']=='healthy'
def test_predictions_and_metrics():
    with TestClient(app) as client:
        for sample in ('fraud','legitimate'):
            r=client.post('/predict',json=example(sample));assert r.status_code==200
            d=r.json();assert 0<=d['fraud_score']<=1
            assert d['prediction']==int(d['fraud_score']>=d['threshold'])
            assert d['prediction']==int(sample=='fraud')
            assert d['model_version']==client.get('/health').json()['model_version']
        assert client.get('/metrics').json()['prediction_count']==2
def test_missing_and_extra_features():
    with TestClient(app) as client:
        bad=example();bad['features'].pop('V1')
        assert client.post('/predict',json=bad).status_code==422
        bad=example();bad['features']['unexpected']=1
        assert client.post('/predict',json=bad).status_code==422
def test_null_imputation():
    with TestClient(app) as client:
        payload=example();payload['features']['Amount']=None
        assert client.post('/predict',json=payload).status_code==200

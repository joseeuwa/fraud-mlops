"""FastAPI prediction service. Load only trusted, locally generated artifacts."""
import logging, os, threading, time
from contextlib import asynccontextmanager
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model
from src.common import FEATURES, ARTIFACTS
logging.basicConfig(level=logging.INFO)
log=logging.getLogger("fraud-api")
FeatureInput=create_model('TransactionFeatures',__config__=ConfigDict(extra='forbid',allow_inf_nan=False),
    **{name:(float|None,Field(...,description='Required field; null is median-imputed')) for name in FEATURES})
class PredictionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    features:FeatureInput
class PredictionResponse(BaseModel):
    fraud_score:float
    prediction:int
    label:str
    threshold:float
    model_version:str

@asynccontextmanager
async def lifespan(app):
    path=os.getenv('MODEL_PATH',str(ARTIFACTS/'model.joblib'))
    app.state.bundle=joblib.load(path)
    app.state.lock=threading.Lock()
    app.state.stats={'predictions':0,'flagged':0,'errors':0,'latency_ms_total':0.0}
    yield
app=FastAPI(title='Credit Card Fraud Detection',version='1.0.0',lifespan=lifespan)
@app.get('/')
def home(): return {'service':'Credit Card Fraud Detection','docs':'/docs','health':'/health'}
@app.get('/health')
def health(): return {'status':'healthy','model_version':app.state.bundle['version']}
@app.post('/predict',response_model=PredictionResponse)
def predict(req:PredictionRequest):
    start=time.perf_counter()
    b=app.state.bundle
    try:
        X=pd.DataFrame([req.features.model_dump()],columns=FEATURES)
        score=float(b['model'].predict_proba(b['preprocessor'].transform(X))[:,1][0])
        predicted=int(score>=b['threshold'])
    except Exception:
        with app.state.lock: app.state.stats['errors']+=1
        log.exception('Prediction failed')
        raise HTTPException(status_code=500,detail='Prediction failed')
    elapsed=(time.perf_counter()-start)*1000
    with app.state.lock:
        s=app.state.stats
        s['predictions']+=1; s['flagged']+=predicted;s['latency_ms_total']+=elapsed
    log.info('version=%s prediction=%d latency_ms=%.2f',b['version'],predicted,elapsed)
    return dict(fraud_score=score,prediction=predicted,label='potential fraud' if predicted else 'legitimate',
        threshold=b['threshold'],model_version=b['version'])
@app.get('/metrics')
def metrics():
    with app.state.lock: s=app.state.stats.copy()
    n=s['predictions']
    return {'model_version':app.state.bundle['version'],'prediction_count':n,'flagged_count':s['flagged'],
        'prediction_errors':s['errors'],'flagged_rate':s['flagged']/n if n else 0.0,
        'average_latency_ms':s['latency_ms_total']/n if n else 0.0}
